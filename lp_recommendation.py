"""
Training recommendations via Apriori association rules + assigned-pool hybrid.

Hybrid design
-------------
1. Candidate pool = this user's assigned trainings that are not completed.
2. ML/association rules rank when history matches.
3. Case ladder + popularity/curriculum fallbacks when data is thin or novel.

Each training basket used for Apriori = [designation] + completed training IDs.
Designation comes from user_custom_fields + ucfref_* (via user_custom_data_map).
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    import mysql.connector
    import pandas as pd
    from dotenv import load_dotenv
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    _TRAINING_DEPS_AVAILABLE = True
except ImportError:
    # Playground/offline deploy only needs JSON inference helpers.
    mysql = None  # type: ignore
    pd = None  # type: ignore
    apriori = None  # type: ignore
    association_rules = None  # type: ignore
    TransactionEncoder = None  # type: ignore

    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

    _TRAINING_DEPS_AVAILABLE = False

_APP_DIR = Path(__file__).resolve().parent
load_dotenv(_APP_DIR / ".env")
# Optional local training env; ignored on server if path missing.
load_dotenv("/Users/sbmac/Desktop/Ayush/atum-erbium/src/.env")

# user_training_records.status: 0=not started, 1=in progress, 2=completed
STATUS_NOT_STARTED = 0
STATUS_IN_PROGRESS = 1
STATUS_COMPLETED = 2

STATUS_LABELS = {
    STATUS_NOT_STARTED: "not_started",
    STATUS_IN_PROGRESS: "in_progress",
    STATUS_COMPLETED: "completed",
}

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
        if not _TRAINING_DEPS_AVAILABLE or mysql is None:
            raise ImportError(
                "DB/training dependencies are not installed. "
                "Playground runtime does not need Data(); use static JSON models."
            )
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
) -> Any:
    if not _TRAINING_DEPS_AVAILABLE or pd is None or TransactionEncoder is None:
        raise ImportError(
            "Training dependencies missing. Install pandas/mlxtend to train rules."
        )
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


def build_popularity_stats(
    transactions: list[list[str]],
    designations: set[str] | None = None,
) -> tuple[dict[int, int], dict[str, dict[int, int]]]:
    """Count completed-training popularity overall and per designation."""
    role_labels = set(designations or set())
    overall: Counter = Counter()
    by_role: dict[str, Counter] = defaultdict(Counter)

    for basket in transactions:
        roles_in_basket = [item for item in basket if item in role_labels or not str(item).isdigit()]
        training_ids = [int(item) for item in basket if str(item).isdigit()]
        for tid in training_ids:
            overall[tid] += 1
        for role in roles_in_basket:
            if not str(role).isdigit():
                for tid in training_ids:
                    by_role[str(role)][tid] += 1

    return (
        dict(overall),
        {role: dict(counts) for role, counts in by_role.items()},
    )


def assess_data_quality(
    transaction_count: int,
    rule_count: int,
) -> str:
    """coarse data-quality label stored with the model artifact."""
    if transaction_count < 50 or rule_count < 10:
        return "low"
    if transaction_count < 200 or rule_count < 50:
        return "medium"
    return "high"


def is_herd_path(
    transactions: list[list[str]],
    designation: str | None,
    min_users: int = 10,
    dominance: float = 0.6,
) -> bool:
    """True when most users in a role share nearly the same completed set."""
    baskets: list[frozenset[str]] = []
    for basket in transactions:
        if designation and designation not in basket:
            continue
        trainings = frozenset(item for item in basket if str(item).isdigit())
        if trainings:
            baskets.append(trainings)
    if len(baskets) < min_users:
        return False
    top_count = Counter(baskets).most_common(1)[0][1]
    return (top_count / len(baskets)) >= dominance


def write_rules_json(
    rules: pd.DataFrame,
    output_path: str | Path = "association_rules.json",
    *,
    transactions: list[list[str]] | None = None,
    designations: set[str] | None = None,
) -> Path:
    """Write rules + popularity fallbacks to a JSON model artifact."""
    path = Path(output_path)
    txns = transactions or []
    roles = designations or set()
    popularity_overall, popularity_by_role = build_popularity_stats(txns, roles)
    rule_rows = rules_to_jsonable(rules)
    payload = {
        "rule_count": len(rule_rows),
        "transaction_count": len(txns),
        "designation_count": len(roles),
        "data_quality": assess_data_quality(len(txns), len(rule_rows)),
        "popularity_overall": {str(k): int(v) for k, v in popularity_overall.items()},
        "popularity_by_role": {
            role: {str(k): int(v) for k, v in counts.items()}
            for role, counts in popularity_by_role.items()
        },
        "rules": rule_rows,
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
    candidate_ids: set[int] | None = None,
) -> list[dict]:
    """
    Match rules whose antecedent ⊆ {designation} ∪ completed training IDs.

    Cold start: designation only.
    History-only: training IDs only.
    Combined: both.
    If candidate_ids is set, only those training IDs may be suggested.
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
    allowed = {training_item(t) for t in candidate_ids} if candidate_ids is not None else None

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
            if allowed is not None and item not in allowed:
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
                    "source": "personalized",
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
    candidate_ids: set[int] | None = None,
) -> list[dict]:
    """Popularity backup when Apriori yields no matching rules."""
    completed = {training_item(t) for t in (completed_training_ids or [])}
    role_labels = set(designations or set())
    if designation:
        role_labels.add(designation)
    allowed = {training_item(t) for t in candidate_ids} if candidate_ids is not None else None
    counts: Counter = Counter()

    for basket in transactions:
        if designation and designation not in basket:
            continue
        for item in basket:
            if item in role_labels or item in completed:
                continue
            if not str(item).isdigit():
                continue
            if allowed is not None and item not in allowed:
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
            "source": "role_popular" if designation else "global_popular",
        }
        for training_id, _ in counts.most_common()
    ]
    if top_n is not None:
        ranked = ranked[:top_n]
    return ranked


def popularity_rank_from_stats(
    candidate_ids: list[int],
    *,
    designation: str | None,
    popularity_overall: dict[int, int] | None = None,
    popularity_by_role: dict[str, dict[int, int]] | None = None,
) -> list[dict]:
    """Rank candidates using stored popularity tables (assignment order as tiebreak)."""
    overall = popularity_overall or {}
    by_role = (popularity_by_role or {}).get(designation or "", {}) if designation else {}
    scored: list[tuple[tuple, dict]] = []
    for index, tid in enumerate(candidate_ids):
        role_count = int(by_role.get(tid, 0))
        overall_count = int(overall.get(tid, 0))
        if role_count > 0:
            source = "role_popular"
            rule = "popular_in_designation"
            # higher count first, then earlier assignment order
            sort_key = (0, -role_count, index)
        elif overall_count > 0:
            source = "global_popular"
            rule = "popular_overall"
            sort_key = (1, -overall_count, index)
        else:
            source = "curriculum"
            rule = "assigned_order"
            sort_key = (2, index, 0)
        scored.append(
            (
                sort_key,
                {
                    "training_id": tid,
                    "confidence": None,
                    "lift": None,
                    "support": None,
                    "antecedents": [designation] if designation else [],
                    "rule": rule,
                    "source": source,
                    "popularity_count": role_count or overall_count or 0,
                },
            )
        )
    scored.sort(key=lambda row: row[0])
    return [row[1] for row in scored]


def normalize_assigned_trainings(
    assigned_trainings: list[dict] | None,
    *,
    completed_training_ids: list[int] | None = None,
    in_progress_training_ids: list[int] | None = None,
) -> list[dict]:
    """
    Normalize assigned rows to {training_id, status, status_label}.

    completed_training_ids / in_progress_training_ids overlay statuses when
    simulating playground completions.
    """
    completed_set = {int(x) for x in (completed_training_ids or [])}
    in_progress_set = {int(x) for x in (in_progress_training_ids or [])}
    normalized: list[dict] = []
    seen: set[int] = set()

    for row in assigned_trainings or []:
        try:
            tid = int(row.get("training_id"))
        except (TypeError, ValueError, AttributeError):
            continue
        if tid in seen:
            continue
        seen.add(tid)

        if tid in completed_set:
            status = STATUS_COMPLETED
        elif tid in in_progress_set:
            status = STATUS_IN_PROGRESS
        else:
            raw_status = row.get("status")
            label = str(row.get("status_label") or "").strip().lower()
            if raw_status is not None:
                try:
                    status = int(raw_status)
                except (TypeError, ValueError):
                    status = STATUS_NOT_STARTED
            elif label in ("completed", "complete"):
                status = STATUS_COMPLETED
            elif label in ("in_progress", "in progress", "progress"):
                status = STATUS_IN_PROGRESS
            else:
                status = STATUS_NOT_STARTED

        item = dict(row)
        item["training_id"] = tid
        item["status"] = status
        item["status_label"] = STATUS_LABELS.get(status, "not_started")
        normalized.append(item)

    # Simulated completes that were never in assigned list
    for tid in completed_training_ids or []:
        tid = int(tid)
        if tid in seen:
            continue
        seen.add(tid)
        normalized.append(
            {
                "training_id": tid,
                "status": STATUS_COMPLETED,
                "status_label": "completed",
                "simulated": True,
            }
        )

    return normalized


def split_assigned_pool(
    assigned: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split assigned rows into completed / in_progress / not_started (order preserved)."""
    completed: list[dict] = []
    in_progress: list[dict] = []
    not_started: list[dict] = []
    for row in assigned:
        status = int(row.get("status", STATUS_NOT_STARTED))
        if status == STATUS_COMPLETED:
            completed.append(row)
        elif status == STATUS_IN_PROGRESS:
            in_progress.append(row)
        else:
            not_started.append(row)
    return completed, in_progress, not_started


def explain_recommendation(
    rec: dict,
    designation: str | None = None,
    name_by_id: dict[int, str] | None = None,
) -> str:
    """Human-readable reason for why a training was recommended."""
    name_by_id = name_by_id or {}
    rule = rec.get("rule") or ""
    source = rec.get("source") or ""
    confidence = rec.get("confidence")
    lift = rec.get("lift")
    antecedents = [str(a) for a in (rec.get("antecedents") or [])]

    if source == "continue" or rule == "continue_in_progress":
        return "Continue this in-progress training from your assigned list."

    if rule == "assigned_order" or source == "curriculum":
        return "Next item from your assigned list (limited history match)."

    if rule in ("popular_in_designation", "popular_overall") or source in (
        "role_popular",
        "global_popular",
    ):
        if designation and rule == "popular_in_designation":
            return f"Popular among {designation} learners in your assigned list."
        if designation:
            return f"Popular among {designation} learners (no strong association rule matched)."
        return "Popular overall among your assigned trainings."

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
        # Preserve CF / custom reasons already attached upstream.
        if rec.get("reason"):
            continue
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
) -> tuple[list[dict], set[str], dict[str, Any]]:
    """
    Load rules written by write_rules_json().

    Returns
    -------
    rules_list, designations, model_meta
      model_meta includes data_quality, popularity_overall, popularity_by_role, counts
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

    popularity_overall = {
        int(k): int(v) for k, v in (payload.get("popularity_overall") or {}).items()
    }
    popularity_by_role: dict[str, dict[int, int]] = {}
    for role, counts in (payload.get("popularity_by_role") or {}).items():
        popularity_by_role[str(role)] = {int(k): int(v) for k, v in counts.items()}
        designations.add(str(role))

    model_meta = {
        "rule_count": int(payload.get("rule_count") or len(rules_list)),
        "transaction_count": int(payload.get("transaction_count") or 0),
        "designation_count": int(
            payload.get("designation_count") or len(designations)
        ),
        "data_quality": payload.get("data_quality")
        or assess_data_quality(
            int(payload.get("transaction_count") or 0),
            len(rules_list),
        ),
        "popularity_overall": popularity_overall,
        "popularity_by_role": popularity_by_role,
    }
    return rules_list, designations, model_meta


def suggest_trainings(
    rules: pd.DataFrame | list[dict],
    transactions: list[list[str]] | None,
    designation: str | None = None,
    completed_training_ids: list[str] | list[int] | None = None,
    designations: set[str] | None = None,
    top_n: int | None = None,
    candidate_ids: set[int] | None = None,
    popularity_overall: dict[int, int] | None = None,
    popularity_by_role: dict[str, dict[int, int]] | None = None,
) -> list[dict]:
    results = recommend(
        rules,
        designation=designation,
        completed_training_ids=completed_training_ids,
        designations=designations,
        top_n=top_n,
        candidate_ids=candidate_ids,
    )
    if results:
        return results

    # Prefer stored popularity tables when available.
    if popularity_overall is not None or popularity_by_role is not None:
        if candidate_ids is not None:
            ordered = list(candidate_ids)
        else:
            role_counts = (popularity_by_role or {}).get(designation or "", {})
            if role_counts:
                ordered = [
                    tid for tid, _ in sorted(role_counts.items(), key=lambda kv: -kv[1])
                ]
            else:
                ordered = [
                    tid
                    for tid, _ in sorted(
                        (popularity_overall or {}).items(), key=lambda kv: -kv[1]
                    )
                ]
            completed = {int(t) for t in (completed_training_ids or [])}
            ordered = [tid for tid in ordered if tid not in completed]
        if ordered:
            ranked = popularity_rank_from_stats(
                ordered,
                designation=designation,
                popularity_overall=popularity_overall,
                popularity_by_role=popularity_by_role,
            )
            return ranked if top_n is None else ranked[:top_n]

    if not transactions:
        if candidate_ids is None:
            return []
        ranked = [
            {
                "training_id": tid,
                "confidence": None,
                "lift": None,
                "support": None,
                "antecedents": [designation] if designation else [],
                "rule": "assigned_order",
                "source": "curriculum",
            }
            for tid in sorted(candidate_ids)
        ]
        return ranked if top_n is None else ranked[:top_n]

    return fallback_popular_for_designation(
        transactions,
        designation=designation,
        completed_training_ids=completed_training_ids,
        designations=designations,
        top_n=top_n,
        candidate_ids=candidate_ids,
    )


def recommend_assigned_pool(
    *,
    role: str | None,
    assigned_trainings: list[dict] | None,
    rules: pd.DataFrame | list[dict] | None = None,
    designations: set[str] | None = None,
    transactions: list[list[str]] | None = None,
    popularity_overall: dict[int, int] | None = None,
    popularity_by_role: dict[str, dict[int, int]] | None = None,
    data_quality: str | None = None,
    completed_training_ids: list[int] | None = None,
    in_progress_training_ids: list[int] | None = None,
    top_n: int | None = None,
    cf_model: dict | None = None,
) -> dict:
    """
    Hybrid recommender: suggest from the user's assigned open pool.

    Prefer item-item CF ranking when cf_model is provided:
    due-soon + top-k similarity + role completion (overdue excluded).

    Otherwise fall back to Apriori rules + popularity ladder.

    Cases covered
    -------------
    no_assignments, all_assigned_completed, only_in_progress, new_user,
    sparse_data, herd_path, novel_path, mid_journey, open_assigned
    """
    role = role.strip() if role else None
    assigned = normalize_assigned_trainings(
        assigned_trainings,
        completed_training_ids=completed_training_ids,
        in_progress_training_ids=in_progress_training_ids,
    )

    if cf_model:
        from cf_ranker import rank_assigned_with_cf

        return rank_assigned_with_cf(
            model=cf_model,
            role=role,
            assigned_trainings=assigned,
            top_n=top_n,
        )

    completed_rows, in_progress_rows, not_started_rows = split_assigned_pool(assigned)
    completed_ids = [int(r["training_id"]) for r in completed_rows]
    in_progress_ids = [int(r["training_id"]) for r in in_progress_rows]
    not_started_ids = [int(r["training_id"]) for r in not_started_rows]

    rules = rules or []
    quality = data_quality or assess_data_quality(
        len(transactions or []),
        len(rules) if isinstance(rules, list) else 0,
    )
    herd = bool(role and transactions and is_herd_path(transactions, role))

    base = {
        "designation": role,
        "completed_training_ids": completed_ids,
        "in_progress_training_ids": in_progress_ids,
        "not_started_training_ids": not_started_ids,
        "assigned_count": len(assigned),
        "data_quality": quality,
        "continue": [],
        "recommendations": [],
        "reasons_mode": "none",
        "case": None,
        "status": "ok",
    }

    if not assigned:
        base.update(
            {
                "status": "no_assignments",
                "case": "no_assignments",
                "reasons_mode": "none",
            }
        )
        return base

    # Continue cards for in-progress assigned items
    continue_recs = [
        {
            "training_id": tid,
            "confidence": None,
            "lift": None,
            "support": None,
            "antecedents": [role] if role else [],
            "rule": "continue_in_progress",
            "source": "continue",
            "training_name": next(
                (
                    r.get("training_name")
                    for r in in_progress_rows
                    if int(r["training_id"]) == tid
                ),
                None,
            ),
        }
        for tid in in_progress_ids
    ]
    base["continue"] = continue_recs

    open_ids = in_progress_ids + not_started_ids
    if not open_ids:
        base.update(
            {
                "status": "all_assigned_completed",
                "case": "all_assigned_completed",
                "reasons_mode": "none",
            }
        )
        return base

    if not not_started_ids and in_progress_ids:
        # Only continue items remain
        out = list(continue_recs)
        if top_n is not None:
            out = out[:top_n]
        base.update(
            {
                "status": "only_in_progress",
                "case": "only_in_progress",
                "reasons_mode": "curriculum",
                "recommendations": out,
            }
        )
        return base

    # Rank not-started assigned items
    candidate_set = set(not_started_ids)
    personalized = recommend(
        rules,
        designation=role,
        completed_training_ids=completed_ids,
        designations=designations,
        candidate_ids=candidate_set,
    )

    # Partial match: role-only rules if full context missed
    if not personalized and role and completed_ids:
        personalized = recommend(
            rules,
            designation=role,
            completed_training_ids=[],
            designations=designations,
            candidate_ids=candidate_set,
        )
        for rec in personalized:
            rec["source"] = "partial_personalized"

    popular = popularity_rank_from_stats(
        not_started_ids,
        designation=role,
        popularity_overall=popularity_overall,
        popularity_by_role=popularity_by_role,
    )
    if not popular and transactions:
        popular = fallback_popular_for_designation(
            transactions,
            designation=role,
            completed_training_ids=completed_ids,
            designations=designations,
            candidate_ids=candidate_set,
        )

    # Merge: personalized hits first (order by score already), then remaining by popularity/order
    picked: dict[int, dict] = {}
    for rec in personalized:
        picked[int(rec["training_id"])] = rec
    for rec in popular:
        tid = int(rec["training_id"])
        if tid not in picked:
            picked[tid] = rec
    for tid in not_started_ids:
        if tid not in picked:
            picked[tid] = {
                "training_id": tid,
                "confidence": None,
                "lift": None,
                "support": None,
                "antecedents": [role] if role else [],
                "rule": "assigned_order",
                "source": "curriculum",
            }

    # Final order: personalized/partial first, then role/global popular, then curriculum;
    # within each bucket keep relative strength / assignment order.
    source_rank = {
        "personalized": 0,
        "partial_personalized": 1,
        "role_popular": 2,
        "global_popular": 3,
        "curriculum": 4,
    }
    assign_index = {tid: i for i, tid in enumerate(not_started_ids)}

    def sort_key(rec: dict) -> tuple:
        tid = int(rec["training_id"])
        src = rec.get("source") or "curriculum"
        conf = float(rec["confidence"]) if rec.get("confidence") is not None else -1.0
        pop = int(rec.get("popularity_count") or 0)
        return (
            source_rank.get(src, 9),
            -conf,
            -pop,
            assign_index.get(tid, 10_000),
        )

    next_new = sorted(picked.values(), key=sort_key)

    # Build output: continue first, then next-new
    combined = list(continue_recs) + next_new
    # Dedupe by training_id (continue wins)
    deduped: list[dict] = []
    seen_ids: set[int] = set()
    for rec in combined:
        tid = int(rec["training_id"])
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        deduped.append(rec)
    if top_n is not None:
        deduped = deduped[:top_n]

    # Case / reasons_mode
    if quality == "low":
        case = "sparse_data"
        reasons_mode = "role_popular" if role else "curriculum"
    elif not completed_ids:
        case = "new_user"
        reasons_mode = (
            "personalized"
            if any(r.get("source") == "personalized" for r in next_new)
            else ("role_popular" if role else "curriculum")
        )
    elif personalized and herd:
        case = "herd_path"
        reasons_mode = "personalized"
    elif personalized:
        case = "mid_journey"
        reasons_mode = "personalized"
    else:
        case = "novel_path"
        reasons_mode = "role_popular" if role else "curriculum"

    # If top next-new came from popularity/curriculum, reflect that
    if next_new:
        top_source = next_new[0].get("source")
        if top_source in ("role_popular", "global_popular"):
            reasons_mode = "role_popular"
        elif top_source == "curriculum":
            reasons_mode = "curriculum"
        elif top_source in ("personalized", "partial_personalized"):
            reasons_mode = "personalized"

    base.update(
        {
            "status": "ok",
            "case": case,
            "reasons_mode": reasons_mode,
            "recommendations": deduped,
        }
    )
    return base


def recommend_from_items(
    items: list[Any],
    rules: pd.DataFrame | list[dict],
    designations: set[str] | None = None,
    transactions: list[list[str]] | None = None,
    top_n: int | None = None,
    assigned_trainings: list[dict] | None = None,
    popularity_overall: dict[int, int] | None = None,
    popularity_by_role: dict[str, dict[int, int]] | None = None,
    data_quality: str | None = None,
    cf_model: dict | None = None,
) -> dict:
    """Parse input array and return ranked training recommendations."""
    if not items and not assigned_trainings:
        return {
            "designation": None,
            "completed_training_ids": [],
            "recommendations": [],
            "continue": [],
            "status": "error",
            "case": "error",
            "error": "items array is empty",
        }

    designation, training_ids = parse_input_items(items or [], designations)

    if assigned_trainings is not None:
        return recommend_assigned_pool(
            role=designation,
            assigned_trainings=assigned_trainings,
            rules=rules,
            designations=designations,
            transactions=transactions,
            popularity_overall=popularity_overall,
            popularity_by_role=popularity_by_role,
            data_quality=data_quality,
            completed_training_ids=training_ids or None,
            top_n=top_n,
            cf_model=cf_model,
        )

    recommendations = suggest_trainings(
        rules,
        transactions=transactions,
        designation=designation,
        completed_training_ids=training_ids,
        designations=designations,
        top_n=top_n,
        popularity_overall=popularity_overall,
        popularity_by_role=popularity_by_role,
    )
    return {
        "designation": designation,
        "completed_training_ids": training_ids,
        "recommendations": recommendations,
        "continue": [],
        "status": "ok",
        "case": "catalog_wide",
        "reasons_mode": "personalized" if recommendations else "none",
        "data_quality": data_quality,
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
            transactions=transactions,
            designations=designations,
        )
        print(f"Wrote model artifact (rules + popularity) to {rules_path}")

        from cf_ranker import train_cf_model, write_cf_model, rank_assigned_with_cf

        cf_model = train_cf_model(rows, min_shared=5, top_k=50)
        cf_path = write_cf_model(
            cf_model,
            Path(__file__).resolve().parent / "similarity_model.json",
        )
        print(
            f"Wrote CF similarity model to {cf_path} "
            f"(users={cf_model['user_count']}, trainings={cf_model['training_count']}, "
            f"roles={cf_model['role_count']})"
        )

        rules_list, _, model_meta = load_rules_json(rules_path)
        print(
            f"Model meta: quality={model_meta['data_quality']}, "
            f"transactions={model_meta['transaction_count']}, "
            f"rules={model_meta['rule_count']}"
        )

        # Prefer a designation that actually has completed-training popularity
        # (set iteration order is arbitrary and may pick a sparse role).
        role_pop_table = model_meta.get("popularity_by_role") or {}
        if role_pop_table:
            sample_designation = max(
                role_pop_table.items(),
                key=lambda kv: sum(kv[1].values()),
            )[0]
        else:
            sample_designation = next(iter(designations))

        print(f"\n--- Cold start for '{sample_designation}' (no trainings) ---")
        cold = suggest_trainings(
            rules_list,
            transactions,
            designation=sample_designation,
            completed_training_ids=[],
            designations=designations,
            top_n=5,
            popularity_overall=model_meta["popularity_overall"],
            popularity_by_role=model_meta["popularity_by_role"],
        )
        cold = attach_training_names(data, cold)
        if not cold:
            print("(no cold-start suggestions)")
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
            rules_list,
            transactions,
            designation=sample_designation,
            completed_training_ids=sample_trainings,
            designations=designations,
            top_n=5,
            popularity_overall=model_meta["popularity_overall"],
            popularity_by_role=model_meta["popularity_by_role"],
        )
        warm = attach_training_names(data, warm)
        if not warm:
            print("(no warm suggestions)")
        for item in warm:
            print(item)

        # Demo assigned-pool hybrid path
        demo_assigned = [
            {"training_id": int(t), "status": STATUS_COMPLETED}
            for t in sample_trainings
        ]
        # Add a few open trainings from popularity if possible
        role_pop = role_pop_table.get(sample_designation, {})
        for tid, _ in sorted(role_pop.items(), key=lambda kv: -kv[1])[:5]:
            if tid not in {int(x) for x in sample_trainings}:
                demo_assigned.append(
                    {"training_id": int(tid), "status": STATUS_NOT_STARTED}
                )
        # Ensure at least one in-progress example when we have open items
        if len(demo_assigned) > len(sample_trainings) + 1:
            demo_assigned[-1]["status"] = STATUS_IN_PROGRESS

        print(f"\n--- Assigned-pool hybrid (Apriori fallback) for '{sample_designation}' ---")
        print(f"demo assigned pool size={len(demo_assigned)}")
        hybrid = recommend_assigned_pool(
            role=sample_designation,
            assigned_trainings=demo_assigned,
            rules=rules_list,
            designations=designations,
            transactions=transactions,
            popularity_overall=model_meta["popularity_overall"],
            popularity_by_role=model_meta["popularity_by_role"],
            data_quality=model_meta["data_quality"],
            top_n=5,
        )
        print(
            f"case={hybrid['case']} status={hybrid['status']} "
            f"reasons_mode={hybrid['reasons_mode']}"
        )
        hybrid["recommendations"] = attach_training_names(
            data, hybrid.get("recommendations") or []
        )
        for item in hybrid["recommendations"]:
            print(item)

        # CF ranker demo with synthetic deadlines
        from datetime import date, timedelta

        cf_demo = []
        for i, row in enumerate(demo_assigned):
            item = dict(row)
            if int(item.get("status", 0)) != STATUS_COMPLETED:
                item["end_date"] = str(date.today() + timedelta(days=3 + i * 5))
            cf_demo.append(item)
        print(f"\n--- Assigned-pool CF ranker for '{sample_designation}' ---")
        cf_result = rank_assigned_with_cf(
            model=cf_model,
            role=sample_designation,
            assigned_trainings=cf_demo,
            top_n=5,
        )
        print(
            f"case={cf_result['case']} status={cf_result['status']} "
            f"reasons_mode={cf_result['reasons_mode']}"
        )
        cf_result["recommendations"] = attach_training_names(
            data, cf_result.get("recommendations") or []
        )
        for item in cf_result["recommendations"]:
            print(
                {
                    "training_id": item.get("training_id"),
                    "training_name": item.get("training_name"),
                    "score": item.get("score"),
                    "due_soon_score": item.get("due_soon_score"),
                    "similarity_score": item.get("similarity_score"),
                    "role_completion_score": item.get("role_completion_score"),
                    "reason": item.get("reason"),
                }
            )
    finally:
        data.close()


if __name__ == "__main__":
    main()
