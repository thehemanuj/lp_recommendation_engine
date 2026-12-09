# Offline recommendation scenarios

Synthetic fixtures that **train** the item–item CF model and **assert** inference
without any database call. Live API splits the same shape across two endpoints:

- `POST /train` — fixture `corpus` (+ `instance`, optional `train` knobs)
- `POST /recommend` — fixture `query` (+ `instance`, optional `today` / `top_n`)

Weights are stored at `instances/<instance>.json`. See `GET /api/payload-schema`.

## LXP field note

In evolve-demo, `user_custom_data_map` has a row with `is_lxp = 1`. That field
is the learner attribute used in baskets / role rates — it is **not always**
“designation”. Fixtures store it as `lxp_value` (string). The runner maps it to
the existing `role` / designation argument of the CF ranker.

## Layout

```
scenarios/
  README.md
  run_scenarios.py          # train + infer + assert
  fixtures/
    *.json                  # one scenario per file
```

## Fixture shape

```json
{
  "id": "unique_id",
  "description": "what this proves",
  "lxp_field": {
    "label": "Employee Role",
    "note": "Resolved via user_custom_data_map.is_lxp = 1 in production"
  },
  "today": "2026-05-01",
  "train": { "min_shared": 5, "top_k": 50 },
  "corpus": {
    "trainings": [
      { "training_id": 101, "name": "LP A", "object_types": [1] }
    ],
    "users": [
      {
        "user_id": 1,
        "lxp_value": "Sales",
        "completed_training_ids": [101, 102]
      }
    ]
  },
  "query": {
    "user_id": 900,
    "lxp_value": "Sales",
    "assigned_trainings": [
      {
        "training_id": 101,
        "training_name": "LP A",
        "status": 2,
        "status_label": "completed"
      },
      {
        "training_id": 103,
        "training_name": "LP C",
        "status": 0,
        "status_label": "not_started",
        "end_date": "2026-05-08"
      }
    ]
  },
  "expect": {
    "case": "mid_journey",
    "status": "ok",
    "recommendation_order": [103, 104],
    "overdue_excluded": [],
    "top_n": 5,
    "checks": [
      {
        "training_id": 103,
        "above": 104,
        "min_score": 0.1,
        "reason_contains": ["similar"]
      }
    ]
  }
}
```

Status codes match the app: `0` not started, `1` in progress, `2` completed.
Object types: `0` classroom, `1` course, `3` assessment, `4` video.

## Run

```bash
python3 scenarios/run_scenarios.py
python3 scenarios/run_scenarios.py --fixture sparse_users_more_lps
python3 scenarios/run_scenarios.py -v
```

## Fixture catalog

| id | Intent |
|---|---|
| `sparse_users_more_lps` | Fewer users than LPs; no co-completion neighbors |
| `single_lxp_value` | One LXP field value only |
| `disjoint_learning_paths` | Non-overlapping completion clusters |
| `min_shared_unlocks_similarity` | Exactly 5 shared users unlocks CF neighbors |
| `new_user_role_rate` | Cold start ordered by role rate |
| `due_soon_tiebreak` | Equal rates → nearer deadline wins |
| `due_cannot_beat_similarity` | Due weight (0.05) cannot beat strong similarity |
| `object_type_wins` | Course vs assessment when CF neighbors empty |
| `continue_not_pinned_first` | In-progress not forced above stronger not-started |
| `only_in_progress` | Continue-only pool |
| `no_assignments` | Empty assigned list |
| `all_assigned_completed` | Nothing left to recommend |
| `overdue_excluded` | Overdue dropped; open remains |
| `all_open_overdue` | `no_open_non_overdue` |
| `unknown_lxp_value` | Query LXP missing → global rate fallback |
| `blank_lxp_in_corpus` | Blank corpus LXP feeds global only |
| `flat_zero_signals` | Empty corpus → score 0, id order |
| `duplicate_assigned_ids` | Side case: current ranker does not dedupe |
