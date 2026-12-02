"""
Item-item collaborative filtering ranker for assigned trainings.

Offline
-------
Build a sparse user x training completion matrix (optionally per role),
compute cosine similarities from co-completion, keep top-K neighbors
with a minimum shared-user gate.

Online
------
Candidates = assigned in-progress + not-started, excluding overdue.
Score:
  score = w_due * due_soon + w_sim * similarity + w_role * role_completion

similarity aggregates with top-k mean over the user's completed
(and lightly weighted in-progress) trainings to limit outlier effects.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from typing import Any


DEFAULT_WEIGHTS = {
    "due_soon": 0.50,
    "similarity": 0.30,
    "role_completion": 0.20,
}

# In-progress history counts less than completed when scoring similarity.
IN_PROGRESS_SIM_WEIGHT = 0.5


def _parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def end_date_of(row: dict) -> date | None:
    for key in ("end_date", "due_date", "deadline", "endDate"):
        if key in row and row[key] is not None:
            parsed = _parse_date(row[key])
            if parsed is not None:
                return parsed
    return None


def is_overdue(row: dict, today: date | None = None) -> bool:
    today = today or date.today()
    end = end_date_of(row)
    return end is not None and end < today


def due_soon_score(row: dict, today: date | None = None) -> float:
    """
    Nearer upcoming deadline -> higher score in (0, 1].
    No deadline -> 0. Overdue should be filtered before scoring.
    """
    today = today or date.today()
    end = end_date_of(row)
    if end is None:
        return 0.0
    days = (end - today).days
    if days < 0:
        return 0.0
    return 1.0 / (1.0 + float(days))


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_completion_index(
    rows: list[tuple],
) -> tuple[
    dict[Any, set[int]],
    dict[Any, str],
    dict[int, set[Any]],
    dict[str, set[Any]],
]:
    """
    From DB rows (user_id, designation, training_id) with completed trainings.

    Returns
    -------
    user_trainings, user_role, training_users, role_users
    """
    user_trainings: dict[Any, set[int]] = defaultdict(set)
    user_role: dict[Any, str] = {}
    training_users: dict[int, set[Any]] = defaultdict(set)
    role_users: dict[str, set[Any]] = defaultdict(set)

    for user_id, designation, training_id in rows:
        if designation:
            role = str(designation).strip()
            if role:
                user_role[user_id] = role
                role_users[role].add(user_id)
        tid = _as_int(training_id)
        if tid is None:
            continue
        user_trainings[user_id].add(tid)
        training_users[tid].add(user_id)

    return user_trainings, user_role, training_users, role_users


def _pairwise_cosine_from_users(
    user_trainings: dict[Any, set[int]],
    training_users: dict[int, set[Any]],
    *,
    min_shared: int,
    top_k: int,
) -> dict[int, list[dict]]:
    """Binary cosine via co-completion counts; keep top_k neighbors per item."""
    co_counts: dict[tuple[int, int], int] = defaultdict(int)
    for items in user_trainings.values():
        if len(items) < 2:
            continue
        for a, b in combinations(sorted(items), 2):
            co_counts[(a, b)] += 1

    # Collect candidate neighbor scores per training
    neighbor_scores: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
    for (a, b), shared in co_counts.items():
        if shared < min_shared:
            continue
        na = len(training_users.get(a) or ())
        nb = len(training_users.get(b) or ())
        if na <= 0 or nb <= 0:
            continue
        sim = shared / math.sqrt(na * nb)
        neighbor_scores[a].append((sim, shared, b))
        neighbor_scores[b].append((sim, shared, a))

    neighbors: dict[int, list[dict]] = {}
    for tid, scored in neighbor_scores.items():
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        neighbors[tid] = [
            {
                "training_id": other,
                "similarity": round(sim, 6),
                "shared": shared,
            }
            for sim, shared, other in scored[:top_k]
        ]
    return neighbors


def build_role_completion_rates(
    user_trainings: dict[Any, set[int]],
    user_role: dict[Any, str],
    role_users: dict[str, set[Any]],
) -> tuple[dict[str, dict[int, dict]], dict[int, dict]]:
    """Smoothed-style rates: completed_count / users_in_scope."""
    role_completion: dict[str, dict[int, dict]] = {}
    for role, users in role_users.items():
        n_users = len(users)
        if n_users <= 0:
            continue
        counts: dict[int, int] = defaultdict(int)
        for uid in users:
            for tid in user_trainings.get(uid) or ():
                counts[tid] += 1
        role_completion[role] = {
            tid: {
                "completed": count,
                "users_in_role": n_users,
                "rate": round(count / n_users, 6),
            }
            for tid, count in counts.items()
        }

    all_users = set(user_trainings.keys())
    n_all = len(all_users) or 1
    global_counts: dict[int, int] = defaultdict(int)
    for items in user_trainings.values():
        for tid in items:
            global_counts[tid] += 1
    global_completion = {
        tid: {
            "completed": count,
            "users": n_all,
            "rate": round(count / n_all, 6),
        }
        for tid, count in global_counts.items()
    }
    return role_completion, global_completion


def train_cf_model(
    rows: list[tuple],
    *,
    min_shared: int = 5,
    top_k: int = 50,
    build_per_role: bool = True,
) -> dict[str, Any]:
    """
    Train CF artifact from completed (user_id, designation, training_id) rows.
    """
    user_trainings, user_role, training_users, role_users = build_completion_index(rows)
    global_neighbors = _pairwise_cosine_from_users(
        user_trainings,
        training_users,
        min_shared=min_shared,
        top_k=top_k,
    )

    neighbors_by_role: dict[str, dict[int, list[dict]]] = {}
    if build_per_role:
        for role, users in role_users.items():
            role_user_trainings = {
                uid: user_trainings[uid]
                for uid in users
                if uid in user_trainings and user_trainings[uid]
            }
            if len(role_user_trainings) < 3:
                continue
            role_training_users: dict[int, set[Any]] = defaultdict(set)
            for uid, items in role_user_trainings.items():
                for tid in items:
                    role_training_users[tid].add(uid)
            neighbors_by_role[role] = _pairwise_cosine_from_users(
                role_user_trainings,
                role_training_users,
                min_shared=max(2, min(min_shared, 3)),
                top_k=top_k,
            )

    role_completion, global_completion = build_role_completion_rates(
        user_trainings, user_role, role_users
    )

    return {
        "model_type": "item_item_cf",
        "min_shared": min_shared,
        "top_k": top_k,
        "user_count": len(user_trainings),
        "training_count": len(training_users),
        "role_count": len(role_users),
        "neighbors": global_neighbors,
        "neighbors_by_role": neighbors_by_role,
        "role_completion": role_completion,
        "global_completion": global_completion,
    }


def write_cf_model(model: dict[str, Any], path: str | Path) -> Path:
    """Serialize with string keys for JSON stability."""
    payload = {
        **model,
        "neighbors": {
            str(k): v for k, v in (model.get("neighbors") or {}).items()
        },
        "neighbors_by_role": {
            role: {str(k): v for k, v in neigh.items()}
            for role, neigh in (model.get("neighbors_by_role") or {}).items()
        },
        "role_completion": {
            role: {str(k): v for k, v in rates.items()}
            for role, rates in (model.get("role_completion") or {}).items()
        },
        "global_completion": {
            str(k): v for k, v in (model.get("global_completion") or {}).items()
        },
    }
    out = Path(path)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out.resolve()


def load_cf_model(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    # Normalize keys back to int where needed for faster lookup wrappers
    neighbors = {
        int(k): list(v) for k, v in (payload.get("neighbors") or {}).items()
    }
    neighbors_by_role: dict[str, dict[int, list[dict]]] = {}
    for role, neigh in (payload.get("neighbors_by_role") or {}).items():
        neighbors_by_role[str(role)] = {int(k): list(v) for k, v in neigh.items()}
    role_completion: dict[str, dict[int, dict]] = {}
    for role, rates in (payload.get("role_completion") or {}).items():
        role_completion[str(role)] = {int(k): dict(v) for k, v in rates.items()}
    global_completion = {
        int(k): dict(v) for k, v in (payload.get("global_completion") or {}).items()
    }
    return {
        **payload,
        "neighbors": neighbors,
        "neighbors_by_role": neighbors_by_role,
        "role_completion": role_completion,
        "global_completion": global_completion,
    }


def _neighbor_map(
    model: dict[str, Any],
    role: str | None,
) -> dict[int, dict[int, float]]:
    """training_id -> {other_id: similarity}, preferring per-role neighbors."""
    raw: dict[int, list[dict]] = {}
    if role:
        raw = (model.get("neighbors_by_role") or {}).get(role) or {}
    if not raw:
        raw = model.get("neighbors") or {}

    out: dict[int, dict[int, float]] = {}
    for tid, rows in raw.items():
        out[int(tid)] = {
            int(row["training_id"]): float(row["similarity"])
            for row in rows
        }
    # Make symmetric lookups cheap when only one side stored in top-K
    # (already stored both directions during training).
    return out


def similarity_to_history(
    candidate_id: int,
    history: list[tuple[int, float]],
    neighbor_maps: dict[int, dict[int, float]],
    *,
    top_k_mean: int = 2,
) -> tuple[float, list[dict]]:
    """
    Aggregate similarity of candidate to user's history.

    history: list of (training_id, weight) where weight is 1.0 completed,
    0.5 in-progress.

    Uses top-k mean of weighted pairwise sims to reduce outlier/max issues.
    """
    weighted: list[tuple[float, int, float]] = []
    for hid, weight in history:
        if hid == candidate_id:
            continue
        # Prefer sim from candidate's neighbor list, else reverse
        sim = neighbor_maps.get(candidate_id, {}).get(hid)
        if sim is None:
            sim = neighbor_maps.get(hid, {}).get(candidate_id)
        if sim is None:
            continue
        weighted.append((float(sim) * float(weight), hid, float(sim)))

    if not weighted:
        return 0.0, []

    weighted.sort(key=lambda row: -row[0])
    selected = weighted[: max(1, top_k_mean)]
    score = sum(row[0] for row in selected) / len(selected)
    detail = [
        {"training_id": hid, "similarity": round(raw, 6), "weight": weight}
        for _, hid, raw in selected
        for weight in [next(w for t, w in history if t == hid)]
    ]
    # Rebuild detail cleanly
    hist_weight = {hid: w for hid, w in history}
    detail = [
        {
            "training_id": hid,
            "similarity": round(raw, 6),
            "weight": hist_weight.get(hid, 1.0),
        }
        for _, hid, raw in selected
    ]
    return round(score, 6), detail


def role_completion_score(
    model: dict[str, Any],
    training_id: int,
    role: str | None,
) -> float:
    if role:
        row = ((model.get("role_completion") or {}).get(role) or {}).get(training_id)
        if row:
            return float(row.get("rate") or 0.0)
    row = (model.get("global_completion") or {}).get(training_id)
    return float((row or {}).get("rate") or 0.0)


def explain_cf_scores(
    *,
    due: float,
    sim: float,
    role_rate: float,
    overdue_excluded: bool = False,
) -> str:
    if overdue_excluded:
        return "Excluded because the assignment is overdue."
    bits = []
    if due > 0:
        bits.append(f"due-soon signal {due:.2f}")
    if sim > 0:
        bits.append(f"similar to your completed trainings ({sim:.2f})")
    if role_rate > 0:
        bits.append(f"role completion rate {role_rate:.2f}")
    if not bits:
        return "Assigned open training with limited behavioral signal."
    return "Ranked by " + ", ".join(bits) + "."


def rank_assigned_with_cf(
    *,
    model: dict[str, Any],
    role: str | None,
    assigned_trainings: list[dict],
    weights: dict[str, float] | None = None,
    top_n: int | None = 5,
    top_k_mean: int = 2,
    today: date | None = None,
) -> dict[str, Any]:
    """
    Rank assigned open trainings with CF model.

    Excludes completed and overdue. Returns continue + recommendations.
    """
    today = today or date.today()
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    role = role.strip() if role else None

    completed: list[dict] = []
    in_progress: list[dict] = []
    not_started: list[dict] = []
    overdue_excluded: list[int] = []

    for row in assigned_trainings:
        tid = _as_int(row.get("training_id"))
        if tid is None:
            continue
        status = int(row.get("status", 0))
        if status == 2:
            completed.append(row)
            continue
        if is_overdue(row, today=today):
            overdue_excluded.append(tid)
            continue
        if status == 1:
            in_progress.append(row)
        else:
            not_started.append(row)

    completed_ids = [int(r["training_id"]) for r in completed]
    open_rows = in_progress + not_started

    base = {
        "designation": role,
        "completed_training_ids": completed_ids,
        "in_progress_training_ids": [int(r["training_id"]) for r in in_progress],
        "not_started_training_ids": [int(r["training_id"]) for r in not_started],
        "overdue_excluded_training_ids": overdue_excluded,
        "assigned_count": len(assigned_trainings),
        "model_type": "item_item_cf",
        "continue": [],
        "recommendations": [],
        "status": "ok",
        "case": None,
        "reasons_mode": "cf_hybrid",
    }

    if not assigned_trainings:
        base.update({"status": "no_assignments", "case": "no_assignments", "reasons_mode": "none"})
        return base

    if not open_rows:
        case = "all_assigned_completed" if not overdue_excluded else "no_open_non_overdue"
        base.update({"status": case, "case": case, "reasons_mode": "none"})
        return base

    history: list[tuple[int, float]] = [
        (int(r["training_id"]), 1.0) for r in completed
    ]
    history += [
        (int(r["training_id"]), IN_PROGRESS_SIM_WEIGHT) for r in in_progress
    ]

    neighbor_maps = _neighbor_map(model, role)
    scored: list[dict] = []
    for row in open_rows:
        tid = int(row["training_id"])
        due = due_soon_score(row, today=today)
        sim, sim_detail = similarity_to_history(
            tid,
            history,
            neighbor_maps,
            top_k_mean=top_k_mean,
        )
        role_rate = role_completion_score(model, tid, role)
        # Blended score kept for debugging / UI; ordering is tiered:
        # due-soon first, then similarity, then role completion.
        total = (
            weights["due_soon"] * due
            + weights["similarity"] * sim
            + weights["role_completion"] * role_rate
        )
        status = int(row.get("status", 0))
        source = "continue" if status == 1 else "cf_rank"
        scored.append(
            {
                "training_id": tid,
                "training_name": row.get("training_name"),
                "status": status,
                "status_label": row.get("status_label"),
                "end_date": str(end_date_of(row)) if end_date_of(row) else None,
                "due_soon_score": round(due, 6),
                "similarity_score": sim,
                "similarity_detail": sim_detail,
                "role_completion_score": round(role_rate, 6),
                "score": round(total, 6),
                "source": source,
                "rule": "cf_due_sim_role",
                "confidence": round(sim, 6) if sim else None,
                "lift": None,
                "support": None,
                "antecedents": [str(h) for h, _ in history if h != tid][:5],
                "reason": explain_cf_scores(due=due, sim=sim, role_rate=role_rate),
            }
        )

    scored.sort(
        key=lambda r: (
            0 if float(r["due_soon_score"]) > 0 else 1,  # deadline items first
            -float(r["due_soon_score"]),
            -float(r["similarity_score"]),
            -float(r["role_completion_score"]),
            -float(r["score"]),
            int(r["training_id"]),
        )
    )
    if top_n is not None:
        scored = scored[:top_n]

    continue_recs = [r for r in scored if r.get("source") == "continue"]
    # Keep continue list as in-progress items in ranked order among recommendations too
    base["continue"] = continue_recs

    if not completed_ids and not in_progress:
        case = "new_user"
    elif in_progress and not not_started:
        case = "only_in_progress"
    elif completed_ids:
        case = "mid_journey"
    else:
        case = "open_assigned"

    base.update(
        {
            "case": case,
            "recommendations": scored,
            "weights": weights,
        }
    )
    return base
