"""
Recommendation API + playground.

GET  /                     -> playground UI
GET  /api/playground/users -> hardcoded showcase users (page 1)
GET  /api/playground/users/<id> -> user detail + tops (page 2 seed)
POST /recommend            -> recommendations (supports simulated completed ids)
GET  /health
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from lp_recommendation import (
    Data,
    attach_reasons,
    attach_training_names,
    build_transactions,
    fetch_user_training_rows,
    load_rules_json,
    recommend_from_items,
    train_rules,
    write_rules_json,
)

APP_DIR = Path(__file__).resolve().parent
RULES_PATH = APP_DIR / "association_rules.json"
DEMO_USERS_PATH = APP_DIR / "demo_users.json"
STATIC_DIR = APP_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

RULES: list[dict] = []
DESIGNATIONS: set[str] = set()
TRANSACTIONS: list[list[str]] = []
FIELD_MAP: dict = {}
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
    """Load association_rules.json if present; otherwise train from DB and save."""
    global RULES, DESIGNATIONS, TRANSACTIONS, FIELD_MAP

    load_demo_data()

    data = Data()
    try:
        rows, FIELD_MAP = fetch_user_training_rows(data)
        TRANSACTIONS, db_designations = build_transactions(rows)
        print(
            f"Designation field: {FIELD_MAP['field_name']} "
            f"({FIELD_MAP['field_label']}) -> "
            f"user_custom_fields.{FIELD_MAP['field_column']} / "
            f"{FIELD_MAP['reference_table']}.{FIELD_MAP['reference_field']}"
        )

        if RULES_PATH.exists():
            print(f"Loading rules from {RULES_PATH}")
            RULES, json_designations = load_rules_json(RULES_PATH)
            DESIGNATIONS = db_designations | json_designations
        else:
            print("No rules file found — training Apriori model from DB")
            rules_df = train_rules(TRANSACTIONS, min_support=0.05, min_confidence=0.2)
            write_rules_json(rules_df, RULES_PATH)
            RULES, json_designations = load_rules_json(RULES_PATH)
            DESIGNATIONS = db_designations | json_designations

        print(
            f"Model ready: {len(RULES)} rules, "
            f"{len(DESIGNATIONS)} designations, "
            f"{len(TRANSACTIONS)} transactions"
        )
    finally:
        data.close()


def _name_map_for_recs(recs: list[dict], extra_ids: list[int] | None = None) -> dict[int, str]:
    ids = {int(r["training_id"]) for r in recs}
    for rec in recs:
        for a in rec.get("antecedents") or []:
            if str(a).isdigit():
                ids.add(int(a))
    for tid in extra_ids or []:
        ids.add(int(tid))
    if not ids:
        return {}
    data = Data()
    try:
        placeholders = ", ".join(["%s"] * len(ids))
        rows = data.fetch_data(
            f"SELECT id, name FROM training WHERE id IN ({placeholders})",
            tuple(ids),
        )
        return {int(tid): name for tid, name in rows}
    except Exception:
        return {}
    finally:
        data.close()


def build_recommendations(
    role: str | None,
    completed_training_ids: list[int],
) -> dict:
    items: list = []
    if role:
        items.append(role)
    items.extend(completed_training_ids)

    result = recommend_from_items(
        items=items,
        rules=RULES,
        designations=DESIGNATIONS,
        transactions=TRANSACTIONS,
    )
    if result.get("error"):
        return result

    name_by_id = _name_map_for_recs(
        result["recommendations"],
        extra_ids=completed_training_ids,
    )
    for rec in result["recommendations"]:
        if rec["training_id"] in name_by_id:
            rec["training_name"] = name_by_id[rec["training_id"]]

    # fill any missing names via DB helper
    data = Data()
    try:
        result["recommendations"] = attach_training_names(
            data, result["recommendations"]
        )
        for rec in result["recommendations"]:
            if rec.get("training_name"):
                name_by_id[rec["training_id"]] = rec["training_name"]
    except Exception:
        pass
    finally:
        data.close()

    result["recommendations"] = attach_reasons(
        result["recommendations"],
        designation=result.get("designation") or role,
        name_by_id=name_by_id,
    )
    return result


@app.get("/")
def playground_index():
    return send_from_directory(STATIC_DIR, "playground.html")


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
    recs = build_recommendations(role, completed_ids)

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
            "assigned_trainings": user.get("assigned_trainings") or [],
            "completed_training_ids": completed_ids,
            "recommendations": recs.get("recommendations") or [],
            "top_for_role": (DEMO_DATA.get("top_by_role") or {}).get(role, [])[:10],
            "top_overall": (DEMO_DATA.get("top_overall") or [])[:10],
        }
    )


@app.post("/recommend")
def recommend_endpoint():
    """
    Body:
      { "items": ["SALES EXECUTIVE", 43, 49] }
      or { "role": "SALES EXECUTIVE", "completed_training_ids": [43, 49] }
    """
    body = request.get_json(silent=True) or {}

    if len(RULES) == 0:
        return jsonify({"error": "Model not loaded"}), 503

    if "completed_training_ids" in body or "role" in body:
        role = body.get("role")
        completed = body.get("completed_training_ids") or []
        try:
            completed = [int(x) for x in completed]
        except (TypeError, ValueError):
            return jsonify({"error": "completed_training_ids must be integers"}), 400
        result = build_recommendations(role, completed)
        if result.get("error"):
            return jsonify(result), 400
        return jsonify(result)

    items = body.get("items")
    if not isinstance(items, list):
        return jsonify(
            {
                "error": "Body must include 'items' array or "
                "role + completed_training_ids"
            }
        ), 400

    # Parse items then enrich with reasons/names
    from lp_recommendation import parse_input_items

    role, completed = parse_input_items(items, DESIGNATIONS)
    result = build_recommendations(role, completed)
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

    result = build_recommendations(role, ordered)
    if result.get("error"):
        return jsonify(result), 400

    name_by_id = _name_map_for_recs(result.get("recommendations") or [], ordered)
    assigned = []
    for tid in ordered:
        assigned.append(
            {
                "training_id": tid,
                "training_name": name_by_id.get(tid, f"Training {tid}"),
                "status": 2,
                "status_label": "completed",
                "simulated": True,
            }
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

    result = build_recommendations(user["role"], ordered)
    if result.get("error"):
        return jsonify(result), 400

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

    name_by_id = _name_map_for_recs(result.get("recommendations") or [], ordered)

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
            "assigned_trainings": assigned,
            "top_for_role": (DEMO_DATA.get("top_by_role") or {}).get(user["role"], [])[:10],
            "top_overall": (DEMO_DATA.get("top_overall") or [])[:10],
        }
    )


if __name__ == "__main__":
    bootstrap_model()
    app.run(host="0.0.0.0", port=5001, debug=False)
