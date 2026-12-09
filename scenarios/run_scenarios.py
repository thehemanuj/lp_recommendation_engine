#!/usr/bin/env python3
"""
Train CF from scenario JSON fixtures and assert inference — no database.

Usage
-----
  python scenarios/run_scenarios.py
  python scenarios/run_scenarios.py --fixture sparse_users_more_lps
  python scenarios/run_scenarios.py --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow importing project modules when run as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cf_ranker import rank_assigned_with_cf, train_cf_model  # noqa: E402
from corpus_payload import corpus_to_rows, parse_today  # noqa: E402

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def run_fixture(path: Path, *, verbose: bool = False) -> list[str]:
    """Train + infer + assert one fixture. Returns list of failure messages."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenario_id = payload.get("id") or path.stem
    failures: list[str] = []

    def fail(msg: str) -> None:
        failures.append(f"[{scenario_id}] {msg}")

    corpus = payload.get("corpus") or {}
    query = payload.get("query") or {}
    expect = payload.get("expect") or {}
    train_cfg = payload.get("train") or {}

    rows, object_type_rows = corpus_to_rows(corpus)
    model = train_cf_model(
        rows,
        min_shared=int(train_cfg.get("min_shared", 5)),
        top_k=int(train_cfg.get("top_k", 50)),
        object_type_rows=object_type_rows or None,
    )

    today = parse_today(payload.get("today"))
    top_n = expect.get("top_n")
    if top_n is None:
        top_n = 10

    result = rank_assigned_with_cf(
        model=model,
        role=(query.get("lxp_value") or None),
        assigned_trainings=list(query.get("assigned_trainings") or []),
        top_n=top_n,
        today=today,
    )

    if verbose:
        print(f"\n=== {scenario_id} ===")
        print(f"users={model['user_count']} trainings={model['training_count']} "
              f"roles={model['role_count']} type_profiles={model.get('type_profile_count')}")
        print(f"case={result.get('case')} status={result.get('status')}")
        for rec in result.get("recommendations") or []:
            print(
                {
                    "training_id": rec.get("training_id"),
                    "score": rec.get("score"),
                    "sim": rec.get("similarity_score"),
                    "role": rec.get("role_completion_score"),
                    "due": rec.get("due_soon_score"),
                    "reason": rec.get("reason"),
                }
            )

    if "case" in expect and result.get("case") != expect["case"]:
        fail(f"case: got {result.get('case')!r}, want {expect['case']!r}")

    if "status" in expect and result.get("status") != expect["status"]:
        fail(f"status: got {result.get('status')!r}, want {expect['status']!r}")

    recs = result.get("recommendations") or []
    got_order = [int(r["training_id"]) for r in recs]
    if "recommendation_order" in expect:
        want_order = [int(x) for x in (expect.get("recommendation_order") or [])]
        exact = bool(expect.get("exact_order", len(want_order) == 0))
        if exact:
            if got_order != want_order:
                fail(f"recommendation_order: got {got_order}, want exact {want_order}")
        elif got_order[: len(want_order)] != want_order:
            fail(f"recommendation_order: got {got_order}, want prefix {want_order}")

    if "overdue_excluded" in expect:
        want_excluded = [int(x) for x in (expect.get("overdue_excluded") or [])]
        got_excluded = [
            int(x) for x in (result.get("overdue_excluded_training_ids") or [])
        ]
        if sorted(got_excluded) != sorted(want_excluded):
            fail(f"overdue_excluded: got {got_excluded}, want {want_excluded}")

    by_id = {int(r["training_id"]): r for r in recs}
    for check in expect.get("checks") or []:
        tid = int(check["training_id"])
        rec = by_id.get(tid)
        if rec is None:
            fail(f"check: training_id {tid} missing from recommendations")
            continue

        if "min_score" in check and float(rec.get("score") or 0) < float(check["min_score"]):
            fail(
                f"check {tid}: score {rec.get('score')} < min_score {check['min_score']}"
            )

        if "max_score" in check and float(rec.get("score") or 0) > float(check["max_score"]):
            fail(
                f"check {tid}: score {rec.get('score')} > max_score {check['max_score']}"
            )

        if "above" in check:
            other_id = int(check["above"])
            other = by_id.get(other_id)
            if other is None:
                fail(f"check {tid}: above target {other_id} missing")
            elif float(rec.get("score") or 0) <= float(other.get("score") or 0):
                fail(
                    f"check {tid}: score {rec.get('score')} not above "
                    f"{other_id} score {other.get('score')}"
                )
            elif got_order.index(tid) > got_order.index(other_id):
                fail(f"check {tid}: appears after {other_id} in order {got_order}")

        reason = str(rec.get("reason") or "")
        for needle in check.get("reason_contains") or []:
            if needle.lower() not in reason.lower():
                fail(f"check {tid}: reason {reason!r} missing {needle!r}")

        for needle in check.get("reason_excludes") or []:
            if needle.lower() in reason.lower():
                fail(f"check {tid}: reason {reason!r} should not contain {needle!r}")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline LP recommendation scenarios")
    parser.add_argument(
        "--fixture",
        help="Run a single fixture by id/stem (e.g. sparse_users_more_lps)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if not FIXTURES_DIR.is_dir():
        print(f"No fixtures directory at {FIXTURES_DIR}", file=sys.stderr)
        return 2

    paths = sorted(FIXTURES_DIR.glob("*.json"))
    if args.fixture:
        match = [
            p
            for p in paths
            if p.stem == args.fixture
            or json.loads(p.read_text(encoding="utf-8")).get("id") == args.fixture
        ]
        if not match:
            print(f"Fixture not found: {args.fixture}", file=sys.stderr)
            return 2
        paths = match

    all_failures: list[str] = []
    passed = 0
    for path in paths:
        failures = run_fixture(path, verbose=args.verbose)
        if failures:
            all_failures.extend(failures)
            print(f"FAIL  {path.stem}")
            for msg in failures:
                print(f"  - {msg}")
        else:
            passed += 1
            print(f"PASS  {path.stem}")

    print(f"\n{passed}/{len(paths)} scenarios passed")
    return 1 if all_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
