"""
Training recommendations via Apriori association rules.

Each user's basket = [designation] + completed training IDs.
Designation comes from user_custom_fields + ucfref_* (via user_custom_data_map).
Training names are often "deactivated", so baskets use training_id only.
New users with no completions still get suggestions from {designation} → training_id.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import mysql.connector
import pandas as pd
from dotenv import load_dotenv
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import os

load_dotenv("/Users/sbmac/Desktop/Ayush/atum-erbium/src/.env")

# user_training_records.status: 0=not started, 1=in progress, 2=completed
STATUS_COMPLETED = 2

# Set this to user_custom_data_map.field_name for the designation custom field.
# Example for evolve-demo: "fn68abf9d5bcf71"
# That maps to user_custom_fields.field{N} and table ucfref_{field_name}.
DESIGNATION_CUSTOM_FIELD_NAME = "Employee Role"

FETCH_CUSTOM_FIELD_MAP_SQL = """
SELECT
    field_number,
    field_name,
    field_label,
    field_reference_table,
    reference_field
FROM user_custom_data_map
WHERE field_active = 1
  AND field_label = %s
LIMIT 1
"""

FETCH_TRAINING_NAMES_SQL = """
SELECT id, name
FROM training
WHERE id IN ({placeholders})
"""

_SAFE_IDENT = re.compile(r"^[A-Za-z0-9_]+$")


class Data:
    def __init__(self) -> None:
        self.connection = mysql.connector.connect(
            host=os.getenv("DB_HOST"),
            port=int(os.getenv("DB_PORT", 3306)),
            user=os.getenv("DB_USERNAME"),
            password=os.getenv("DB_PASSWORD"),
            database="tvs_db",
        )

    def fetch_data(self, query: str, params: tuple | None = None) -> list[tuple]:
        cursor = self.connection.cursor()
        try:
            cursor.execute(query, params or ())
            return cursor.fetchall()
        finally:
            cursor.close()

    def close(self) -> None:
        if self.connection.is_connected():
            self.connection.close()


def _safe_ident(value: str, label: str) -> str:
    if not value or not _SAFE_IDENT.match(value):
        raise ValueError(f"Unsafe or empty SQL identifier for {label}: {value!r}")
    return value


def resolve_designation_field_map(
    data: Data,
    field_name: str | None = None,
) -> dict[str, Any]:
    """
    Resolve designation column + ref table from user_custom_data_map.

    Uses DESIGNATION_CUSTOM_FIELD_NAME (user_custom_data_map.field_name).
    """
    name = (field_name if field_name is not None else DESIGNATION_CUSTOM_FIELD_NAME).strip()
    if not name:
        raise ValueError(
            "Set DESIGNATION_CUSTOM_FIELD_NAME to user_custom_data_map.field_name "
            '(e.g. "fn68abf9d5bcf71") before fetching training data.'
        )

    rows = data.fetch_data(FETCH_CUSTOM_FIELD_MAP_SQL, (name,))
    if not rows:
        raise ValueError(
            f"No active user_custom_data_map row found for field_name={name!r}"
        )

    field_number, field_name_db, field_label, ref_table, ref_field = rows[0]
    field_number = int(field_number)
    if field_number < 1 or field_number > 60:
        raise ValueError(f"Unexpected field_number={field_number}")

    field_column = f"field{field_number}"
    # Prefer explicit reference table; otherwise ucfref_{field_name}
    if ref_table:
        reference_table = str(ref_table).strip()
    else:
        reference_table = f"ucfref_{field_name_db}"

    reference_field = (ref_field or "name").strip()

    return {
        "field_number": field_number,
        "field_name": str(field_name_db),
        "field_label": field_label,
        "field_column": _safe_ident(field_column, "field_column"),
        "reference_table": _safe_ident(reference_table, "reference_table"),
        "reference_field": _safe_ident(reference_field, "reference_field"),
    }


def build_user_trainings_sql(field_map: dict[str, Any]) -> str:
    """
    Build the training-history query using the resolved custom-field map.

    user_custom_fields.<field_column> holds the designation id.
    <reference_table>.<reference_field> holds the designation name.
    """
    field_column = field_map["field_column"]
    reference_table = field_map["reference_table"]
    reference_field = field_map["reference_field"]

    return f"""
SELECT
    ucf.user_id,
    ref.`{reference_field}` AS designation,
    utr.training_id
FROM user_custom_fields ucf
INNER JOIN `{reference_table}` ref
    ON ref.id = CAST(ucf.`{field_column}` AS UNSIGNED)
   AND ref.active = 1
LEFT JOIN user_training_records utr
    ON utr.user_id = ucf.user_id
   AND utr.status = %s
   AND utr.active = 1
WHERE ucf.`{field_column}` IS NOT NULL
  AND ucf.`{field_column}` != ''
  AND ucf.`{field_column}` != 'NULL'
"""


def fetch_user_training_rows(
    data: Data,
    field_name: str | None = None,
    status: int = STATUS_COMPLETED,
) -> tuple[list[tuple], dict[str, Any]]:
    """
    Fetch (user_id, designation, training_id) rows for Apriori.

    Returns (rows, field_map).
    """
    field_map = resolve_designation_field_map(data, field_name=field_name)
    sql = build_user_trainings_sql(field_map)
    rows = data.fetch_data(sql, (status,))
    return rows, field_map

def training_item(training_id: Any) -> str:
    """Stable Apriori item key for a training id."""
    return str(int(training_id))


def build_transactions(rows: list[tuple]) -> tuple[list[list[str]], set[str]]:
    """
    Group DB rows into Apriori baskets.

    Returns
    -------
    transactions : list of baskets, each [designation, training_id, ...]
    designations : set of role labels (never recommend these as trainings)
    """
    by_user: dict[Any, dict] = defaultdict(
        lambda: {"designation": None, "trainings": set()}
    )
    designations: set[str] = set()

    for user_id, designation, training_id in rows:
        if not designation:
            continue
        designation = str(designation).strip()
        by_user[user_id]["designation"] = designation
        designations.add(designation)
        if training_id is not None:
            by_user[user_id]["trainings"].add(training_item(training_id))

    transactions = []
    for payload in by_user.values():
        designation = payload["designation"]
        if not designation:
            continue
        basket = [designation] + sorted(payload["trainings"], key=lambda x: int(x))
        transactions.append(basket)

    return transactions, designations


def train_rules(
    transactions: list[list[str]],
    min_support: float = 0.05,
    min_confidence: float = 0.3,
) -> pd.DataFrame:
    if not transactions:
        return pd.DataFrame()

    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions)
    df = pd.DataFrame(encoded, columns=encoder.columns_)

    n = len(transactions)
    effective_support = min(min_support, max(2 / n, 0.01)) if n else min_support

    frequent = apriori(df, min_support=effective_support, use_colnames=True)
    if frequent.empty:
        return pd.DataFrame()

    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return rules

    return rules.sort_values(["confidence", "lift"], ascending=False).reset_index(drop=True)


def _frozenset_to_list(value: Any) -> list[str]:
    if isinstance(value, (set, frozenset)):
        return sorted(str(item) for item in value)
    return [str(value)]


def rules_to_jsonable(rules: pd.DataFrame) -> list[dict]:
    """Convert mlxtend association rules DataFrame into JSON-serializable dicts."""
    if rules is None or rules.empty:
        return []

    export = rules.copy()
    export["antecedents"] = export["antecedents"].map(_frozenset_to_list)
    export["consequents"] = export["consequents"].map(_frozenset_to_list)
    export = export.rename(
        columns={
            "antecedent support": "antecedent_support",
            "consequent support": "consequent_support",
        }
    )
    keep = [
        "antecedents",
        "consequents",
        "antecedent_support",
        "consequent_support",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    export = export[[c for c in keep if c in export.columns]]
    # JSON null for inf/nan (e.g. conviction when confidence == 1)
    export = export.replace([float("inf"), float("-inf")], pd.NA)
    return json.loads(export.to_json(orient="records", date_format="iso"))


def write_rules_json(
    rules: pd.DataFrame,
    output_path: str | Path = "association_rules.json",
) -> Path:
    """Write all association rules to a JSON file. Returns the path written."""
    path = Path(output_path)
    payload = {
        "rule_count": 0 if rules is None else int(len(rules)),
        "rules": rules_to_jsonable(rules),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path.resolve()


def _iter_rule_rows(rules: pd.DataFrame | list[dict]):
    """Yield rule dicts from a DataFrame or a preloaded list."""
    if isinstance(rules, list):
        for row in rules:
            yield row
        return
    if rules is None or (hasattr(rules, "empty") and rules.empty):
        return
    for _, row in rules.iterrows():
        yield row


def recommend(
    rules: pd.DataFrame | list[dict],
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
    rules: pd.DataFrame | list[dict],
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
    rules: pd.DataFrame | list[dict],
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


def attach_training_names(data: Data, suggestions: list[dict]) -> list[dict]:
    """Optional display labels; Apriori itself uses IDs only."""
    ids = [s["training_id"] for s in suggestions]
    if not ids:
        return suggestions

    placeholders = ", ".join(["%s"] * len(ids))
    rows = data.fetch_data(
        FETCH_TRAINING_NAMES_SQL.format(placeholders=placeholders),
        tuple(ids),
    )
    name_by_id = {int(tid): name for tid, name in rows}
    for item in suggestions:
        item["training_name"] = name_by_id.get(item["training_id"])
    return suggestions


def main() -> None:
    data = Data()
    try:
        if not data.connection.is_connected():
            print("Database connection failed")
            return

        print("Database connected successfully")
        rows, field_map = fetch_user_training_rows(data)
        print(
            f"Designation field: {field_map['field_name']} "
            f"({field_map['field_label']}) -> "
            f"user_custom_fields.{field_map['field_column']} / "
            f"{field_map['reference_table']}.{field_map['reference_field']}"
        )
        print(f"Fetched {len(rows)} user-training rows (status={STATUS_COMPLETED})")

        transactions, designations = build_transactions(rows)
        print(
            f"Built {len(transactions)} transactions across "
            f"{len(designations)} designations"
        )

        if not transactions:
            print("No training data available")
            return

        rules = train_rules(transactions, min_support=0.05, min_confidence=0.2)
        print(f"Mined {len(rules)} association rules")

        rules_path = write_rules_json(
            rules,
            Path(__file__).resolve().parent / "association_rules.json",
        )
        print(f"Wrote association rules JSON to {rules_path}")

        sample_designation = next(iter(designations))
        print(f"\n--- Cold start for '{sample_designation}' (no trainings) ---")
        cold = suggest_trainings(
            rules,
            transactions,
            designation=sample_designation,
            completed_training_ids=[],
            designations=designations,
            top_n=5,
        )
        cold = attach_training_names(data, cold)
        for item in cold:
            print(item)

        sample_trainings: list[str] = []
        for basket in transactions:
            if sample_designation in basket and len(basket) > 2:
                sample_trainings = [t for t in basket if t != sample_designation][:2]
                break

        print(
            f"\n--- Recommendations for '{sample_designation}' "
            f"with training_ids {sample_trainings} ---"
        )
        warm = suggest_trainings(
            rules,
            transactions,
            designation=sample_designation,
            completed_training_ids=sample_trainings,
            designations=designations,
            top_n=5,
        )
        warm = attach_training_names(data, warm)
        for item in warm:
            print(item)
    finally:
        data.close()


if __name__ == "__main__":
    main()
