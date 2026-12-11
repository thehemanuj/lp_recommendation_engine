"""
Recommendation API + playground.

GET  /                        -> playground UI
GET  /how-it-works            -> ranking maths / process page
GET  /api/payload-schema      -> POST /train and POST /recommend body formats
GET  /api/playground/users    -> hardcoded showcase users (page 1)
GET  /api/playground/users/<id> -> user detail + tops (page 2 seed)
POST /train                   -> train CF from corpus, store instances/<instance>.json
POST /recommend               -> load instance weights, rank query user
GET  /health
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from cf_ranker import load_cf_model, rank_assigned_with_cf
from corpus_payload import (
    PAYLOAD_SCHEMA,
    attach_names_from_map,
    parse_today,
    parse_trained_at,
    training_name_map,
    validate_recommend_body,
    validate_train_body,
)
from instance_store import (
    instance_model_exists,
    load_instance_model,
    sanitize_instance,
    train_instance_model,
)
from lp_recommendation import (
    attach_reasons,
    load_rules_json,
    recommend_assigned_pool,
    recommend_from_items,
)

APP_DIR = Path(__file__).resolve().parent
RULES_PATH = APP_DIR / "association_rules.json"
CF_MODEL_PATH = APP_DIR / "similarity_model.json"
DEMO_USERS_PATH = APP_DIR / "demo_users.json"
STATIC_DIR = APP_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

RULES: list[dict] = []
DESIGNATIONS: set[str] = set()
TRANSACTIONS: list[list[str]] = []
FIELD_MAP: dict = {}
MODEL_META: dict = {
    "data_quality": "low",
    "transaction_count": 0,
    "rule_count": 0,
    "popularity_overall": {},
    "popularity_by_role": {},
}
CF_MODEL: dict | None = None
DEMO_DATA: dict = {"users": [], "top_overall": [], "top_by_role": {}}
USERS_BY_ID: dict[int, dict] = {}


def load_demo_data() -> None:
    global DEMO_DATA, USERS_BY_ID
    if not DEMO_USERS_PATH.exists():
        DEMO_DATA = {"users": [], "top_overall": [], "top_by_role": {}}
        USERS_BY_ID = {}
        print(f"Warning: {DEMO_USERS_PATH} not found")
        return
    DEMO_DATA = json.loads(DEMO_USERS_PATH.read_text(encoding="utf-8"))
    USERS_BY_ID = {int(u["user_id"]): u for u in DEMO_DATA.get("users", [])}
    print(f"Loaded {len(USERS_BY_ID)} playground showcase users")


def bootstrap_model() -> None:
    """Load local JSON artifacts only — no database fetches."""
    global RULES, DESIGNATIONS, TRANSACTIONS, FIELD_MAP, MODEL_META, CF_MODEL

    load_demo_data()
    FIELD_MAP = {
        "field_name": "lxp_value",
        "field_label": "LXP field (is_lxp=1)",
    }

    if RULES_PATH.exists():
        print(f"Loading model from {RULES_PATH}")
        RULES, DESIGNATIONS, MODEL_META = load_rules_json(RULES_PATH)
    else:
        print(f"No rules file at {RULES_PATH} — Apriori fallback unavailable")

    if CF_MODEL_PATH.exists():
        print(f"Loading CF similarity model from {CF_MODEL_PATH}")
        CF_MODEL = load_cf_model(CF_MODEL_PATH)
    else:
        print(f"No CF model at {CF_MODEL_PATH} — playground CF fallback unavailable")

    print(
        f"Model ready: {len(RULES)} rules, "
        f"{len(DESIGNATIONS)} designations, "
        f"quality={MODEL_META.get('data_quality')}, "
        f"cf_users={(CF_MODEL or {}).get('user_count')}, "
        f"cf_trainings={(CF_MODEL or {}).get('training_count')}"
    )


def _names_from_recs_and_ids(
    recs: list[dict],
    extra_ids: list[int] | None = None,
) -> dict[int, str]:
    """Use names already present on recommendation / assigned rows (no DB)."""
    name_by_id: dict[int, str] = {}
    for rec in recs:
        tid = int(rec["training_id"])
        name = rec.get("training_name")
        if name:
            name_by_id[tid] = str(name)
    for tid in extra_ids or []:
        name_by_id.setdefault(int(tid), f"Training {int(tid)}")
    return name_by_id


def build_recommendations(
    role: str | None,
    completed_training_ids: list[int],
    assigned_trainings: list[dict] | None = None,
    in_progress_training_ids: list[int] | None = None,
) -> dict:
    """
    Build recommendations from preloaded local models (playground path).

    Prefer assigned-pool hybrid when assigned_trainings is provided.
    """
    if assigned_trainings is not None:
        result = recommend_assigned_pool(
            role=role,
            assigned_trainings=assigned_trainings,
            rules=RULES,
            designations=DESIGNATIONS,
            transactions=TRANSACTIONS,
            popularity_overall=MODEL_META.get("popularity_overall") or {},
            popularity_by_role=MODEL_META.get("popularity_by_role") or {},
            data_quality=MODEL_META.get("data_quality"),
            completed_training_ids=completed_training_ids,
            in_progress_training_ids=in_progress_training_ids,
            cf_model=CF_MODEL,
        )
    else:
        items: list = []
        if role:
            items.append(role)
        items.extend(completed_training_ids)
        result = recommend_from_items(
            items=items,
            rules=RULES,
            designations=DESIGNATIONS,
            transactions=TRANSACTIONS,
            popularity_overall=MODEL_META.get("popularity_overall") or {},
            popularity_by_role=MODEL_META.get("popularity_by_role") or {},
            data_quality=MODEL_META.get("data_quality"),
            cf_model=CF_MODEL,
        )

    if result.get("error"):
        return result

    all_recs = list(result.get("recommendations") or []) + list(
        result.get("continue") or []
    )
    name_by_id = _names_from_recs_and_ids(
        all_recs + list(assigned_trainings or []),
        extra_ids=completed_training_ids,
    )
    for rec in all_recs:
        if not rec.get("training_name") and rec["training_id"] in name_by_id:
            rec["training_name"] = name_by_id[rec["training_id"]]

    designation = result.get("designation") or role
    result["recommendations"] = attach_reasons(
        result.get("recommendations") or [],
        designation=designation,
        name_by_id=name_by_id,
    )
    result["continue"] = attach_reasons(
        result.get("continue") or [],
        designation=designation,
        name_by_id=name_by_id,
    )
    return result


def train_from_payload(body: dict) -> dict:
    """Train CF from corpus and overwrite instances/<instance>.json."""
    instance = sanitize_instance(body.get("instance"))
    trained_at = parse_trained_at(body.get("date"))
    corpus = body.get("corpus") or {}
    train_cfg = body.get("train") or {}
    model, model_path = train_instance_model(
        instance,
        corpus,
        trained_at=trained_at,
        train_cfg=train_cfg,
    )
    return {
        "instance": instance,
        "date": trained_at,
        "status": "trained",
        "model_path": str(model_path),
        "model": {
            "user_count": model.get("user_count"),
            "training_count": model.get("training_count"),
            "role_count": model.get("role_count"),
            "type_profile_count": model.get("type_profile_count"),
            "score_weights": model.get("score_weights"),
            "similarity_blend": model.get("similarity_blend"),
        },
    }


def recommend_from_payload(body: dict) -> dict:
    """Load instances/<instance>.json and rank the query learner."""
    instance = sanitize_instance(body.get("instance"))
    if not instance_model_exists(instance):
        raise FileNotFoundError(
            f"No trained model for instance={instance!r}; call POST /train first"
        )

    model = load_instance_model(instance)
    query = body.get("query") or {}
    top_n = int(body["top_n"]) if body.get("top_n") is not None else 10
    assigned = list(query.get("assigned_trainings") or [])
    today = parse_today(body.get("today"))

    result = rank_assigned_with_cf(
        model=model,
        role=(query.get("lxp_value") or None),
        assigned_trainings=assigned,
        top_n=top_n,
        today=today,
    )

    name_by_id = training_name_map(assigned=assigned)
    result["recommendations"] = attach_names_from_map(
        result.get("recommendations") or [], name_by_id
    )
    result["continue"] = attach_names_from_map(
        result.get("continue") or [], name_by_id
    )
    if query.get("user_id") is not None:
        result["user_id"] = query.get("user_id")
    result["lxp_value"] = query.get("lxp_value")
    result["instance"] = instance
    result["date"] = model.get("date")
    result["model_path"] = model.get("instance_path")
    result["model"] = {
        "user_count": model.get("user_count"),
        "training_count": model.get("training_count"),
        "role_count": model.get("role_count"),
        "type_profile_count": model.get("type_profile_count"),
        "score_weights": model.get("score_weights"),
    }
    return result


@app.get("/")
def playground_index():
    return send_from_directory(STATIC_DIR, "playground.html")


@app.get("/how-it-works")
def how_it_works():
    return send_from_directory(STATIC_DIR, "how-it-works.html")


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "rule_count": len(RULES),
            "designation_count": len(DESIGNATIONS),
            "designation_field": FIELD_MAP.get("field_name"),
            "designation_label": FIELD_MAP.get("field_label"),
            "playground_users": len(USERS_BY_ID),
            "data_quality": MODEL_META.get("data_quality"),
            "transaction_count": MODEL_META.get("transaction_count")
            or len(TRANSACTIONS),
            "cf_model_loaded": CF_MODEL is not None,
            "cf_user_count": (CF_MODEL or {}).get("user_count"),
            "cf_training_count": (CF_MODEL or {}).get("training_count"),
            "cf_type_profile_count": len((CF_MODEL or {}).get("type_profiles") or {}),
            "score_weights": (CF_MODEL or {}).get("score_weights"),
            "similarity_blend": (CF_MODEL or {}).get("similarity_blend"),
            "ranker": "item_item_cf" if CF_MODEL else "apriori_fallback",
            "data_source": "request_payload",
        }
    )


@app.get("/api/payload-schema")
def payload_schema():
    """Document JSON formats for POST /train and POST /recommend."""
    return jsonify(PAYLOAD_SCHEMA)


@app.get("/api/playground/users")
def playground_users():
    """Page 1: hardcoded showcase users grouped by role."""
    grouped: dict[str, list] = {}
    for user in DEMO_DATA.get("users", []):
        grouped.setdefault(user["role"], []).append(
            {
                "user_id": user["user_id"],
                "role": user["role"],
                "bucket": user["bucket"],
                "bucket_label": user["bucket_label"],
                "completed_count": user["completed_count"],
                "assigned_count": user["assigned_count"],
            }
        )
    roles = [
        {"role": role, "users": users}
        for role, users in grouped.items()
    ]
    return jsonify({"roles": roles})


@app.get("/api/playground/designations")
def playground_designations():
    return jsonify({"designations": sorted(DESIGNATIONS)})


@app.get("/api/playground/users/<int:user_id>")
def playground_user_detail(user_id: int):
    """Page 2 seed data for a showcase user."""
    user = USERS_BY_ID.get(user_id)
    if not user:
        return jsonify({"error": f"Showcase user {user_id} not found"}), 404

    role = user["role"]
    completed_ids = list(user.get("completed_training_ids") or [])
    assigned = user.get("assigned_trainings") or []
    recs = build_recommendations(
        role,
        completed_ids,
        assigned_trainings=assigned,
    )

    return jsonify(
        {
            "user": {
                "user_id": user["user_id"],
                "role": role,
                "bucket": user["bucket"],
                "bucket_label": user["bucket_label"],
                "completed_count": user["completed_count"],
                "assigned_count": user["assigned_count"],
            },
            "assigned_trainings": assigned,
            "completed_training_ids": completed_ids,
            "recommendations": recs.get("recommendations") or [],
            "continue": recs.get("continue") or [],
            "case": recs.get("case"),
            "status": recs.get("status"),
            "reasons_mode": recs.get("reasons_mode"),
            "top_for_role": (DEMO_DATA.get("top_by_role") or {}).get(role, [])[:10],
            "top_overall": (DEMO_DATA.get("top_overall") or [])[:10],
        }
    )


@app.post("/train")
def train_endpoint():
    """
    Train CF from corpus and store weights at instances/<instance>.json.

    See GET /api/payload-schema → train for the full format.
    """
    body = request.get_json(silent=True) or {}
    error = validate_train_body(body)
    if error:
        return jsonify({"error": error, "schema": "/api/payload-schema"}), 400

    try:
        result = train_from_payload(body)
    except Exception as exc:  # noqa: BLE001 — return caller-facing error
        return jsonify({"error": f"Failed to train: {exc}"}), 400
    return jsonify(result)


@app.post("/recommend")
def recommend_endpoint():
    """
    Load instance weights and rank the query learner's assigned trainings.

    Requires a prior successful POST /train for the same instance.
    See GET /api/payload-schema → recommend for the full format.
    """
    body = request.get_json(silent=True) or {}
    error = validate_recommend_body(body)
    if error:
        return jsonify({"error": error, "schema": "/api/payload-schema"}), 400

    try:
        result = recommend_from_payload(body)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc), "hint": "POST /train first"}), 404
    except Exception as exc:  # noqa: BLE001 — return caller-facing error
        return jsonify({"error": f"Failed to rank: {exc}"}), 400

    if result.get("error"):
        return jsonify(result), 400
    return jsonify(result)


@app.post("/api/playground/session-user")
def playground_session_user():
    """
    Playground helper for session-only users.
    Body: { "user_id": "user2026112901", "role": "SALES EXECUTIVE",
            "completed_training_ids": [43, 49] }
    """
    body = request.get_json(silent=True) or {}
    user_id = str(body.get("user_id") or "").strip()
    role = str(body.get("role") or "").strip()
    completed = body.get("completed_training_ids") or []

    if not user_id or not role or not isinstance(completed, list):
        return jsonify(
            {"error": "Body must include user_id, role and completed_training_ids"}
        ), 400

    if DESIGNATIONS and role not in DESIGNATIONS:
        return jsonify({"error": f"Unknown designation: {role}"}), 400

    try:
        completed_ids = [int(x) for x in completed]
    except (TypeError, ValueError):
        return jsonify({"error": "completed_training_ids must be integers"}), 400

    seen = set()
    ordered = []
    for tid in completed_ids:
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)

    extra_assigned = body.get("assigned_trainings") or []
    assigned = [
        {
            "training_id": tid,
            "status": 2,
            "status_label": "completed",
            "simulated": True,
        }
        for tid in ordered
    ]
    for row in extra_assigned:
        try:
            tid = int(row.get("training_id"))
        except (TypeError, ValueError, AttributeError):
            continue
        if tid in seen:
            continue
        assigned.append(row)

    result = build_recommendations(
        role,
        ordered,
        assigned_trainings=assigned,
    )
    if result.get("error"):
        return jsonify(result), 400

    name_by_id = _names_from_recs_and_ids(
        (result.get("recommendations") or []) + (result.get("continue") or []),
        ordered,
    )
    for row in assigned:
        if row["training_id"] in name_by_id:
            row["training_name"] = name_by_id[row["training_id"]]
        else:
            row.setdefault("training_name", f"Training {row['training_id']}")
        row.setdefault(
            "status_label",
            "completed" if row.get("status") == 2 else "not_started",
        )

    return jsonify(
        {
            "user": {
                "user_id": user_id,
                "role": role,
                "bucket": "session_user",
                "bucket_label": "Session user",
                "completed_count": len(ordered),
                "assigned_count": len(assigned),
            },
            "completed_training_ids": ordered,
            "assigned_trainings": assigned,
            "recommendations": result.get("recommendations") or [],
            "continue": result.get("continue") or [],
            "case": result.get("case"),
            "status": result.get("status"),
            "reasons_mode": result.get("reasons_mode"),
            "top_for_role": (DEMO_DATA.get("top_by_role") or {}).get(role, [])[:10],
            "top_overall": (DEMO_DATA.get("top_overall") or [])[:10],
        }
    )


@app.post("/api/playground/recommend")
def playground_recommend():
    """
    Playground helper: simulate completions without writing to DB.
    Body: { "user_id": 22, "completed_training_ids": [43, 49, 148] }
    """
    body = request.get_json(silent=True) or {}
    user_id = body.get("user_id")
    completed = body.get("completed_training_ids")
    if user_id is None or not isinstance(completed, list):
        return jsonify(
            {"error": "Body must include user_id and completed_training_ids"}
        ), 400

    user = USERS_BY_ID.get(int(user_id))
    if not user:
        return jsonify({"error": f"Showcase user {user_id} not found"}), 404

    try:
        completed_ids = [int(x) for x in completed]
    except (TypeError, ValueError):
        return jsonify({"error": "completed_training_ids must be integers"}), 400

    seen = set()
    ordered = []
    for tid in completed_ids:
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)

    assigned = []
    for row in user.get("assigned_trainings") or []:
        item = dict(row)
        if item["training_id"] in seen:
            item["status"] = 2
            item["status_label"] = "completed"
            item["simulated"] = item["training_id"] not in set(
                user.get("completed_training_ids") or []
            )
        assigned.append(item)

    result = build_recommendations(
        user["role"],
        ordered,
        assigned_trainings=assigned,
    )
    if result.get("error"):
        return jsonify(result), 400

    name_by_id = _names_from_recs_and_ids(
        (result.get("recommendations") or []) + (result.get("continue") or []),
        ordered,
    )

    assigned_ids = {a["training_id"] for a in assigned}
    for tid in ordered:
        if tid not in assigned_ids:
            assigned.append(
                {
                    "training_id": tid,
                    "training_name": name_by_id.get(tid, f"Training {tid}"),
                    "status": 2,
                    "status_label": "completed",
                    "simulated": True,
                }
            )

    for item in assigned:
        if item["training_id"] in name_by_id:
            item["training_name"] = name_by_id[item["training_id"]]

    return jsonify(
        {
            "user_id": int(user_id),
            "role": user["role"],
            "completed_training_ids": ordered,
            "recommendations": result.get("recommendations") or [],
            "continue": result.get("continue") or [],
            "case": result.get("case"),
            "status": result.get("status"),
            "reasons_mode": result.get("reasons_mode"),
            "assigned_trainings": assigned,
            "top_for_role": (DEMO_DATA.get("top_by_role") or {}).get(user["role"], [])[:10],
            "top_overall": (DEMO_DATA.get("top_overall") or [])[:10],
        }
    )


bootstrap_model()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
