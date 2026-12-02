"""
Recommendation API + playground (offline / static data only).

Loads demo_users.json, association_rules.json, similarity_model.json.
No live database fetches at runtime.

GET  /                     -> playground UI
GET  /how-it-works         -> explanation of CF ranking + maths
GET  /api/playground/users -> hardcoded showcase users (page 1)
GET  /api/playground/users/<id> -> user detail + tops (page 2 seed)
POST /recommend            -> recommendations (supports simulated completed ids)
GET  /health
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from cf_ranker import load_cf_model
from lp_recommendation import (
    attach_reasons,
    load_rules_json,
    recommend_assigned_pool,
    recommend_from_items,
)

# DB training helpers kept available for offline scripts, not used at API boot:
# from cf_ranker import train_cf_model, write_cf_model
# from lp_recommendation import (
#     Data, attach_training_names, build_popularity_stats, build_transactions,
#     fetch_user_training_rows, train_rules, write_rules_json,
# )

APP_DIR = Path(__file__).resolve().parent
RULES_PATH = APP_DIR / "association_rules.json"
CF_MODEL_PATH = APP_DIR / "similarity_model.json"
DEMO_USERS_PATH = APP_DIR / "demo_users.json"
STATIC_DIR = APP_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

RULES: list[dict] = []
DESIGNATIONS: set[str] = set()
TRANSACTIONS: list[list[str]] = []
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
TRAINING_NAME_BY_ID: dict[int, str] = {}


def load_demo_data() -> None:
    global DEMO_DATA, USERS_BY_ID, TRAINING_NAME_BY_ID
    if not DEMO_USERS_PATH.exists():
        DEMO_DATA = {"users": [], "top_overall": [], "top_by_role": {}}
        USERS_BY_ID = {}
        TRAINING_NAME_BY_ID = {}
        print(f"Warning: {DEMO_USERS_PATH} not found")
        return
    DEMO_DATA = json.loads(DEMO_USERS_PATH.read_text(encoding="utf-8"))
    USERS_BY_ID = {int(u["user_id"]): u for u in DEMO_DATA.get("users", [])}
    TRAINING_NAME_BY_ID = {}
    for user in DEMO_DATA.get("users", []):
        for item in user.get("assigned_trainings") or []:
            training_id = item.get("training_id")
            training_name = item.get("training_name")
            if training_id is not None and training_name:
                TRAINING_NAME_BY_ID[int(training_id)] = training_name
    for item in DEMO_DATA.get("top_overall") or []:
        training_id = item.get("training_id")
        training_name = item.get("training_name")
        if training_id is not None and training_name:
            TRAINING_NAME_BY_ID[int(training_id)] = training_name
    for items in (DEMO_DATA.get("top_by_role") or {}).values():
        for item in items or []:
            training_id = item.get("training_id")
            training_name = item.get("training_name")
            if training_id is not None and training_name:
                TRAINING_NAME_BY_ID[int(training_id)] = training_name
    print(f"Loaded {len(USERS_BY_ID)} playground showcase users")


def bootstrap_model() -> None:
    """Load static JSON artifacts only — no database."""
    global RULES, DESIGNATIONS, TRANSACTIONS, MODEL_META, CF_MODEL

    load_demo_data()

    if not RULES_PATH.exists():
        raise FileNotFoundError(
            f"Pretrained rules file not found: {RULES_PATH}. "
            "Train offline first, then copy association_rules.json here."
        )

    print(f"Loading pretrained rules from {RULES_PATH}")
    RULES, DESIGNATIONS, MODEL_META = load_rules_json(RULES_PATH)
    TRANSACTIONS = []

    # Include showcase roles even if absent from rules artifact
    for user in DEMO_DATA.get("users", []):
        role = user.get("role")
        if role:
            DESIGNATIONS.add(str(role))

    if CF_MODEL_PATH.exists():
        print(f"Loading CF similarity model from {CF_MODEL_PATH}")
        CF_MODEL = load_cf_model(CF_MODEL_PATH)
    else:
        CF_MODEL = None
        print(
            f"Warning: {CF_MODEL_PATH} not found — "
            "assigned-pool ranking will use Apriori/popularity fallback"
        )

    print(
        f"Model ready (offline): {len(RULES)} rules, "
        f"{len(DESIGNATIONS)} designations, "
        f"quality={MODEL_META.get('data_quality')}, "
        f"cf_loaded={CF_MODEL is not None}, "
        f"cf_users={(CF_MODEL or {}).get('user_count')}, "
        f"cf_trainings={(CF_MODEL or {}).get('training_count')}"
    )


def _name_map_for_recs(recs: list[dict], extra_ids: list[int] | None = None) -> dict[int, str]:
    ids = {int(r["training_id"]) for r in recs}
    for rec in recs:
        for a in rec.get("antecedents") or []:
            if str(a).isdigit():
                ids.add(int(a))
    for tid in extra_ids or []:
        ids.add(int(tid))
    return {tid: TRAINING_NAME_BY_ID[tid] for tid in ids if tid in TRAINING_NAME_BY_ID}


def build_recommendations(
    role: str | None,
    completed_training_ids: list[int],
    assigned_trainings: list[dict] | None = None,
    in_progress_training_ids: list[int] | None = None,
) -> dict:
    """
    Build recommendations from static models + playground data.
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
    name_by_id = _name_map_for_recs(
        all_recs,
        extra_ids=completed_training_ids,
    )
    for rec in all_recs:
        if rec["training_id"] in name_by_id and not rec.get("training_name"):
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
            "designation_field": None,
            "designation_label": "Designation",
            "playground_users": len(USERS_BY_ID),
            "data_quality": MODEL_META.get("data_quality"),
            "transaction_count": MODEL_META.get("transaction_count")
            or len(TRANSACTIONS),
            "cf_model_loaded": CF_MODEL is not None,
            "cf_user_count": (CF_MODEL or {}).get("user_count"),
            "cf_training_count": (CF_MODEL or {}).get("training_count"),
            "ranker": "item_item_cf" if CF_MODEL else "apriori_fallback",
            "data_source": "static_json",
        }
    )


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


@app.post("/recommend")
def recommend_endpoint():
    """
    Body examples:
      { "items": ["SALES EXECUTIVE", 43, 49] }
      {
        "role": "SALES EXECUTIVE",
        "completed_training_ids": [43, 49],
        "assigned_trainings": [
          {"training_id": 43, "status": 2},
          {"training_id": 50, "status": 0},
          {"training_id": 61, "status": 1}
        ]
      }
    """
    body = request.get_json(silent=True) or {}

    # Offline playground: either rules or CF model is enough to serve.
    if len(RULES) == 0 and CF_MODEL is None:
        return jsonify(
            {
                "error": "Model not loaded",
                "hint": "Ensure association_rules.json and/or "
                "similarity_model.json exist next to api.py",
            }
        ), 503

    assigned = body.get("assigned_trainings")
    in_progress = body.get("in_progress_training_ids")

    if "completed_training_ids" in body or "role" in body or assigned is not None:
        role = body.get("role")
        completed = body.get("completed_training_ids") or []
        try:
            completed = [int(x) for x in completed]
        except (TypeError, ValueError):
            return jsonify({"error": "completed_training_ids must be integers"}), 400
        if in_progress is not None:
            try:
                in_progress = [int(x) for x in in_progress]
            except (TypeError, ValueError):
                return jsonify(
                    {"error": "in_progress_training_ids must be integers"}
                ), 400
        result = build_recommendations(
            role,
            completed,
            assigned_trainings=assigned,
            in_progress_training_ids=in_progress,
        )
        if result.get("error"):
            return jsonify(result), 400
        return jsonify(result)

    items = body.get("items")
    if not isinstance(items, list):
        return jsonify(
            {
                "error": "Body must include 'items' array or "
                "role + completed_training_ids "
                "(optionally assigned_trainings)"
            }
        ), 400

    from lp_recommendation import parse_input_items

    role, completed = parse_input_items(items, DESIGNATIONS)
    result = build_recommendations(
        role,
        completed,
        assigned_trainings=assigned,
    )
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

    if role not in DESIGNATIONS:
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

    # Session users start with completed ids as their assigned pool;
    # optional extra assigned ids can be passed for open suggestions.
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

    name_by_id = _name_map_for_recs(
        (result.get("recommendations") or []) + (result.get("continue") or []),
        ordered,
    )
    for row in assigned:
        if row["training_id"] in name_by_id:
            row["training_name"] = name_by_id[row["training_id"]]
        else:
            row.setdefault("training_name", f"Training {row['training_id']}")
        row.setdefault("status_label", "completed" if row.get("status") == 2 else "not_started")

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

    # Dedupe, preserve order
    seen = set()
    ordered = []
    for tid in completed_ids:
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)

    # Mark assigned list against simulated completions for UI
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

    name_by_id = _name_map_for_recs(
        (result.get("recommendations") or []) + (result.get("continue") or []),
        ordered,
    )

    # Include simulated completions that were never assigned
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
