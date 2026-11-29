"""
Recommendation helpers for the pretrained showcase model.

This module intentionally stays offline: it only loads precomputed
association rules from JSON and ranks recommendations from those rules.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

def training_item(training_id: Any) -> str:
    """Stable Apriori item key for a training id."""
    return str(int(training_id))


def _iter_rule_rows(rules: list[dict] | None):
    """Yield preloaded rule dicts."""
    for row in rules or []:
        yield row


def recommend(
    rules: list[dict],
    designation: str | None = None,
    completed_training_ids: list[str] | list[int] | None = None,
    designations: set[str] | None = None,
    top_n: int | None = None,
) -> list[dict]:
    """
    Match rules whose antecedent ⊆ {designation} ∪ completed training IDs.

    Cold start: designation only.
    History-only: training IDs only.
    Combined: both.
    """
    completed = {training_item(t) for t in (completed_training_ids or [])}
    designation = designation.strip() if designation else None
    user_items = set(completed)
    if designation:
        user_items.add(designation)

    if not user_items:
        return []

    role_labels = set(designations or set())
    if designation:
        role_labels.add(designation)

    candidates: dict[str, dict] = {}

    for row in _iter_rule_rows(rules):
        antecedent = set(row["antecedents"])
        consequents = set(row["consequents"])

        if not antecedent.issubset(user_items):
            continue

        for item in consequents:
            if item in role_labels or item in completed:
                continue
            # Consequents must be training IDs (numeric), not designations.
            if not str(item).isdigit():
                continue

            score = (float(row["confidence"]), float(row["lift"]), len(antecedent))
            prev = candidates.get(item)
            if prev is None or score > prev["score"]:
                ant_sorted = sorted(antecedent)
                candidates[item] = {
                    "training_id": int(item),
                    "confidence": round(float(row["confidence"]), 4),
                    "lift": round(float(row["lift"]), 4),
                    "support": round(float(row["support"]), 4),
                    "antecedents": ant_sorted,
                    "rule": f"{ant_sorted} -> {sorted(consequents)}",
                    "score": score,
                }

    ranked = sorted(candidates.values(), key=lambda x: x["score"], reverse=True)
    for item in ranked:
        item.pop("score", None)
    return ranked if top_n is None else ranked[:top_n]


def fallback_popular_for_designation(
    transactions: list[list[str]],
    designation: str | None,
    completed_training_ids: list[str] | list[int] | None = None,
    designations: set[str] | None = None,
    top_n: int | None = None,
) -> list[dict]:
    """Popularity backup when Apriori yields no matching rules."""
    completed = {training_item(t) for t in (completed_training_ids or [])}
    role_labels = set(designations or set())
    if designation:
        role_labels.add(designation)
    counts: Counter = Counter()

    for basket in transactions:
        if designation and designation not in basket:
            continue
        for item in basket:
            if item in role_labels or item in completed:
                continue
            if not str(item).isdigit():
                continue
            counts[item] += 1

    ranked = [
        {
            "training_id": int(training_id),
            "confidence": None,
            "lift": None,
            "support": None,
            "antecedents": [designation] if designation else [],
            "rule": "popular_in_designation" if designation else "popular_overall",
        }
        for training_id, _ in counts.most_common(top_n)
    ]
    return ranked if top_n is None else ranked[:top_n]


def explain_recommendation(
    rec: dict,
    designation: str | None = None,
    name_by_id: dict[int, str] | None = None,
) -> str:
    """Human-readable reason for why a training was recommended."""
    name_by_id = name_by_id or {}
    rule = rec.get("rule") or ""
    confidence = rec.get("confidence")
    lift = rec.get("lift")
    antecedents = [str(a) for a in (rec.get("antecedents") or [])]

    if rule in ("popular_in_designation", "popular_overall"):
        if designation:
            return f"Popular among {designation} learners (no strong association rule matched)."
        return "Popular overall (no strong association rule matched)."

    role_parts = [a for a in antecedents if not a.isdigit()]
    training_parts = [a for a in antecedents if a.isdigit()]
    role = designation or (role_parts[0] if role_parts else None)

    def label(tid: str) -> str:
        name = name_by_id.get(int(tid))
        return f"{name} ({tid})" if name else f"training {tid}"

    conf_txt = f"{confidence * 100:.0f}%" if confidence is not None else None
    bits = []
    if role and training_parts:
        joined = ", ".join(label(t) for t in training_parts)
        bits.append(
            f"Learners in {role} who completed {joined} often take this next"
        )
    elif role and not training_parts:
        bits.append(f"Common next step for {role}")
    elif training_parts:
        joined = ", ".join(label(t) for t in training_parts)
        bits.append(f"Learners who completed {joined} often take this next")
    else:
        bits.append("Suggested by association rules")

    if conf_txt:
        bits.append(f"({conf_txt} confidence")
        if lift is not None:
            bits[-1] += f", lift {lift:.1f}x"
        bits[-1] += ")"

    return " ".join(bits)


def attach_reasons(
    recommendations: list[dict],
    designation: str | None = None,
    name_by_id: dict[int, str] | None = None,
) -> list[dict]:
    for rec in recommendations:
        rec["reason"] = explain_recommendation(
            rec, designation=designation, name_by_id=name_by_id
        )
    return recommendations


def parse_input_items(
    items: list[Any],
    designations: set[str] | None = None,
) -> tuple[str | None, list[int]]:
    """
    Split a request array into designation and/or completed training IDs.

    Examples
    --------
    ["QA"]              -> designation=QA, trainings=[]
    [12, 13]            -> designation=None, trainings=[12, 13]
    ["QA", 12, 13]      -> designation=QA, trainings=[12, 13]
    """
    known_roles = designations or set()
    designation: str | None = None
    training_ids: list[int] = []

    for raw in items:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue

        if text in known_roles:
            designation = text
            continue

        try:
            training_ids.append(int(text))
        except ValueError:
            # Non-numeric string not in known set — treat as designation.
            designation = text

    return designation, training_ids


def load_rules_json(
    path: str | Path = "association_rules.json",
) -> tuple[list[dict], set[str]]:
    """
    Load rules written by write_rules_json().
    Returns (rules_list, designations_inferred_from_non_numeric_items).
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rules_list: list[dict] = []
    designations: set[str] = set()

    for row in payload.get("rules", []):
        antecedents = frozenset(str(x) for x in row["antecedents"])
        consequents = frozenset(str(x) for x in row["consequents"])
        for item in antecedents | consequents:
            if not item.isdigit():
                designations.add(item)
        rules_list.append(
            {
                "antecedents": antecedents,
                "consequents": consequents,
                "support": float(row["support"]),
                "confidence": float(row["confidence"]),
                "lift": float(row["lift"]),
            }
        )

    return rules_list, designations


def suggest_trainings(
    rules: list[dict],
    transactions: list[list[str]] | None,
    designation: str | None = None,
    completed_training_ids: list[str] | list[int] | None = None,
    designations: set[str] | None = None,
    top_n: int | None = None,
) -> list[dict]:
    results = recommend(
        rules,
        designation=designation,
        completed_training_ids=completed_training_ids,
        designations=designations,
        top_n=top_n,
    )
    if results:
        return results
    if not transactions:
        return []
    return fallback_popular_for_designation(
        transactions,
        designation=designation,
        completed_training_ids=completed_training_ids,
        designations=designations,
        top_n=top_n,
    )


def recommend_from_items(
    items: list[Any],
    rules: list[dict],
    designations: set[str] | None = None,
    transactions: list[list[str]] | None = None,
    top_n: int | None = None,
) -> dict:
    """Parse input array and return ranked training recommendations."""
    if not items:
        return {
            "designation": None,
            "completed_training_ids": [],
            "recommendations": [],
            "error": "items array is empty",
        }

    designation, training_ids = parse_input_items(items, designations)
    recommendations = suggest_trainings(
        rules,
        transactions=transactions,
        designation=designation,
        completed_training_ids=training_ids,
        designations=designations,
        top_n=top_n,
    )
    return {
        "designation": designation,
        "completed_training_ids": training_ids,
        "recommendations": recommendations,
    }
