"""
Shared helpers for API / scenario payloads that replace DB fetches.

Two endpoints
-------------
POST /train
  {
    "instance": "...",
    "date": "19/02/2004 15:07:00",   # dd/mm/yyyy HH:mm:ss — when training ran
    "train": {...},
    "corpus": { trainings, users }
  }
  -> trains CF and writes instances/<instance>.json (includes date)

POST /recommend
  { "instance": "...", "today": "...", "top_n": 10, "query": {...} }
  -> loads instances/<instance>.json and ranks assigned trainings
     (response includes date = last train time)
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

# Train payload / stored model: dd/mm/yyyy HH:mm:ss (PHP: d/m/Y H:i:s)
TRAINED_AT_FORMAT = "%d/%m/%Y %H:%M:%S"


_STATUS_CODES = {
    "0": "not_started",
    "1": "in_progress",
    "2": "completed",
}

_OBJECT_TYPES = {
    "0": "classroom",
    "1": "course",
    "3": "assessment",
    "4": "video",
}

_CORPUS_FIELDS = {
    "trainings": {
        "type": "array",
        "required": True,
        "item": {
            "training_id": {"type": "integer", "required": True},
            "name": {"type": "string", "required": False},
            "object_types": {
                "type": "array[integer]",
                "required": False,
                "description": "One entry per object instance (duplicates allowed).",
            },
            "object_type_counts": {
                "type": "object",
                "required": False,
                "description": 'Map of type id -> count, e.g. {"1": 3, "4": 1}.',
            },
        },
    },
    "users": {
        "type": "array",
        "required": True,
        "item": {
            "user_id": {"type": "integer|string", "required": True},
            "lxp_value": {
                "type": "string",
                "required": False,
                "description": "Value of user_custom_data_map.is_lxp = 1 field.",
            },
            "completed_training_ids": {
                "type": "array[integer]",
                "required": False,
                "default": [],
            },
        },
    },
}

_QUERY_FIELDS = {
    "user_id": {"type": "integer|string", "required": False},
    "lxp_value": {
        "type": "string",
        "required": False,
        "description": "Query learner's is_lxp field value (role rates).",
    },
    "assigned_trainings": {
        "type": "array",
        "required": True,
        "item": {
            "training_id": {"type": "integer", "required": True},
            "training_name": {"type": "string", "required": False},
            "status": {
                "type": "integer",
                "required": False,
                "description": "0 not started, 1 in progress, 2 completed.",
            },
            "status_label": {
                "type": "string",
                "required": False,
                "description": "Alternative to status: not_started | in_progress | completed.",
            },
            "end_date": {
                "type": "string",
                "format": "YYYY-MM-DD",
                "required": False,
                "description": "Due date; overdue items are excluded from ranking.",
            },
        },
    },
}

_INSTANCE_FIELD = {
    "type": "string",
    "required": True,
    "description": (
        "Tenant/site id. Maps to instances/<instance>.json "
        "(CF neighbors, completion rates, type profiles, score_weights)."
    ),
    "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
    "example": "evolve-demo",
}

_TRAIN_CFG_FIELD = {
    "type": "object",
    "required": False,
    "fields": {
        "min_shared": {
            "type": "integer",
            "default": 5,
            "description": "Min co-completers before CF neighbors unlock.",
        },
        "top_k": {
            "type": "integer",
            "default": 50,
            "description": "Max CF neighbors kept per training.",
        },
    },
}

_EXAMPLE_CORPUS = {
    "trainings": [
        {"training_id": 101, "name": "LP A", "object_types": [1]},
        {"training_id": 102, "name": "LP B", "object_types": [1]},
        {"training_id": 103, "name": "LP C", "object_types": [1]},
    ],
    "users": [
        {"user_id": 1, "lxp_value": "Sales", "completed_training_ids": [101, 102]},
        {"user_id": 2, "lxp_value": "Sales", "completed_training_ids": [101, 102]},
        {"user_id": 3, "lxp_value": "Sales", "completed_training_ids": [101, 102]},
        {"user_id": 4, "lxp_value": "Sales", "completed_training_ids": [101, 102]},
        {"user_id": 5, "lxp_value": "Sales", "completed_training_ids": [101, 102]},
    ],
}

_EXAMPLE_QUERY = {
    "user_id": 900,
    "lxp_value": "Sales",
    "assigned_trainings": [
        {
            "training_id": 101,
            "training_name": "LP A",
            "status": 2,
            "status_label": "completed",
        },
        {
            "training_id": 103,
            "training_name": "LP C",
            "status": 0,
            "status_label": "not_started",
            "end_date": "2026-05-08",
        },
    ],
}

TRAIN_SCHEMA: dict[str, Any] = {
    "endpoint": "POST /train",
    "content_type": "application/json",
    "status_codes": _STATUS_CODES,
    "object_types": _OBJECT_TYPES,
    "required": ["instance", "date", "corpus"],
    "notes": [
        "Trains item-item CF from corpus and overwrites instances/<instance>.json.",
        "date (dd/mm/yyyy HH:mm:ss) is stored with the model and returned by /recommend.",
        "Packetized uploads can be added later; send full corpus for now.",
        "Call POST /recommend after training to rank a learner.",
    ],
    "fields": {
        "instance": _INSTANCE_FIELD,
        "date": {
            "type": "string",
            "required": True,
            "format": "dd/mm/yyyy HH:mm:ss",
            "description": "Training timestamp from the caller; stored on the instance model.",
            "example": "19/02/2004 15:07:00",
        },
        "train": _TRAIN_CFG_FIELD,
        "corpus": {
            "type": "object",
            "required": True,
            "description": "Historical completions used to train CF weights.",
            "fields": _CORPUS_FIELDS,
        },
    },
    "example": {
        "instance": "evolve-demo",
        "date": "19/02/2004 15:07:00",
        "train": {"min_shared": 5, "top_k": 50},
        "corpus": _EXAMPLE_CORPUS,
    },
}

RECOMMEND_SCHEMA: dict[str, Any] = {
    "endpoint": "POST /recommend",
    "content_type": "application/json",
    "status_codes": _STATUS_CODES,
    "object_types": _OBJECT_TYPES,
    "required": ["instance", "query"],
    "notes": [
        "Loads CF weights from instances/<instance>.json (created by POST /train).",
        "Response includes date = last successful /train timestamp (dd/mm/yyyy HH:mm:ss).",
        "Returns 404 if the instance model has not been trained yet.",
    ],
    "fields": {
        "instance": _INSTANCE_FIELD,
        "today": {
            "type": "string",
            "format": "YYYY-MM-DD",
            "required": False,
            "description": "Reference date for due-soon / overdue. Defaults to server today.",
        },
        "top_n": {
            "type": "integer",
            "required": False,
            "default": 10,
            "description": "Max recommendations to return.",
        },
        "query": {
            "type": "object",
            "required": True,
            "description": "The learner to rank assigned learning paths for.",
            "fields": _QUERY_FIELDS,
        },
    },
    "example": {
        "instance": "evolve-demo",
        "today": "2026-05-01",
        "top_n": 10,
        "query": _EXAMPLE_QUERY,
    },
}

# Combined docs for GET /api/payload-schema
PAYLOAD_SCHEMA: dict[str, Any] = {
    "train": TRAIN_SCHEMA,
    "recommend": RECOMMEND_SCHEMA,
}


def parse_today(value: str | None) -> date:
    if not value:
        return date.today()
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def parse_trained_at(value: Any) -> str:
    """
    Validate and normalize train `date` as dd/mm/yyyy HH:mm:ss.

    Returns the canonical string stored on the instance model.
    """
    text = str(value or "").strip()
    if not text:
        raise ValueError("date is required (format dd/mm/yyyy HH:mm:ss)")
    parsed = datetime.strptime(text, TRAINED_AT_FORMAT)
    return parsed.strftime(TRAINED_AT_FORMAT)


def corpus_to_rows(corpus: dict[str, Any]) -> tuple[list[tuple], list[tuple]]:
    """
    Build (user_id, lxp_value, training_id) completion rows and
    (training_id, type) object-type rows from a request/fixture corpus.
    """
    rows: list[tuple] = []
    for user in corpus.get("users") or []:
        uid = user["user_id"]
        lxp = (user.get("lxp_value") or "").strip() or None
        for tid in user.get("completed_training_ids") or []:
            rows.append((uid, lxp, int(tid)))

    object_type_rows: list[tuple] = []
    for training in corpus.get("trainings") or []:
        tid = int(training["training_id"])
        for type_id in training.get("object_types") or []:
            object_type_rows.append((tid, int(type_id)))
        for type_key, count in (training.get("object_type_counts") or {}).items():
            for _ in range(int(count)):
                object_type_rows.append((tid, int(type_key)))

    return rows, object_type_rows


def training_name_map(
    corpus: dict[str, Any] | None = None,
    assigned: list[dict] | None = None,
) -> dict[int, str]:
    """Collect display names from corpus trainings + assigned rows."""
    names: dict[int, str] = {}
    for training in (corpus or {}).get("trainings") or []:
        try:
            tid = int(training["training_id"])
        except (KeyError, TypeError, ValueError):
            continue
        name = training.get("name") or training.get("training_name")
        if name:
            names[tid] = str(name)
    for row in assigned or []:
        try:
            tid = int(row.get("training_id"))
        except (TypeError, ValueError, AttributeError):
            continue
        name = row.get("training_name") or row.get("name")
        if name and tid not in names:
            names[tid] = str(name)
    return names


def attach_names_from_map(recs: list[dict], name_by_id: dict[int, str]) -> list[dict]:
    for rec in recs:
        tid = int(rec["training_id"])
        if tid in name_by_id and not rec.get("training_name"):
            rec["training_name"] = name_by_id[tid]
    return recs


def _validate_instance(body: dict[str, Any]) -> str | None:
    instance = body.get("instance")
    if instance is None or str(instance).strip() == "":
        return "Missing required field: instance"
    try:
        from instance_store import sanitize_instance

        sanitize_instance(instance)
    except ValueError as exc:
        return str(exc)
    return None


def _validate_corpus(corpus: Any) -> str | None:
    if not isinstance(corpus, dict):
        return "corpus must be an object with trainings and users"
    if not isinstance(corpus.get("trainings"), list):
        return "corpus.trainings must be an array"
    if not isinstance(corpus.get("users"), list):
        return "corpus.users must be an array"

    for i, user in enumerate(corpus.get("users") or []):
        if not isinstance(user, dict) or "user_id" not in user:
            return f"corpus.users[{i}] must include user_id"
        for tid in user.get("completed_training_ids") or []:
            try:
                int(tid)
            except (TypeError, ValueError):
                return f"corpus.users[{i}].completed_training_ids must be integers"

    for i, training in enumerate(corpus.get("trainings") or []):
        if not isinstance(training, dict) or "training_id" not in training:
            return f"corpus.trainings[{i}] must include training_id"
        try:
            int(training["training_id"])
        except (TypeError, ValueError):
            return f"corpus.trainings[{i}].training_id must be an integer"
    return None


def _validate_query(query: Any) -> str | None:
    if not isinstance(query, dict):
        return "query must be an object"
    if "assigned_trainings" not in query:
        return "query.assigned_trainings is required (use [] when none)"
    if not isinstance(query.get("assigned_trainings"), list):
        return "query.assigned_trainings must be an array"

    for i, row in enumerate(query.get("assigned_trainings") or []):
        if not isinstance(row, dict) or "training_id" not in row:
            return f"query.assigned_trainings[{i}] must include training_id"
        try:
            int(row["training_id"])
        except (TypeError, ValueError):
            return f"query.assigned_trainings[{i}].training_id must be an integer"
    return None


def validate_train_body(body: dict[str, Any]) -> str | None:
    """Validate POST /train body. Returns error string or None."""
    if not isinstance(body, dict) or not body:
        return "Body must be a JSON object with instance, date and corpus"

    err = _validate_instance(body)
    if err:
        return err

    if "date" not in body or body.get("date") is None or str(body.get("date")).strip() == "":
        return "Missing required field: date (format dd/mm/yyyy HH:mm:ss)"
    try:
        parse_trained_at(body.get("date"))
    except (TypeError, ValueError):
        return "date must be dd/mm/yyyy HH:mm:ss (e.g. 19/02/2004 15:07:00)"

    if "corpus" not in body:
        return "Missing required field: corpus"
    err = _validate_corpus(body.get("corpus"))
    if err:
        return err

    train = body.get("train")
    if train is not None and not isinstance(train, dict):
        return "train must be an object when provided"
    return None


def validate_recommend_body(body: dict[str, Any]) -> str | None:
    """Validate POST /recommend body. Returns error string or None."""
    if not isinstance(body, dict) or not body:
        return "Body must be a JSON object with instance and query"

    err = _validate_instance(body)
    if err:
        return err

    if "query" not in body:
        return "Missing required field: query"
    err = _validate_query(body.get("query"))
    if err:
        return err

    if body.get("today") is not None:
        try:
            parse_today(body.get("today"))
        except (TypeError, ValueError):
            return "today must be YYYY-MM-DD"

    if body.get("top_n") is not None:
        try:
            int(body["top_n"])
        except (TypeError, ValueError):
            return "top_n must be an integer"
    return None
