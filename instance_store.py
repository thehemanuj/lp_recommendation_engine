"""
Per-instance CF model persistence.

Each `instance` key maps to:
  instances/<safe_instance_id>.json

POST /train  -> train_instance_model() writes the file
POST /recommend -> load_instance_model() reads it
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from cf_ranker import load_cf_model, train_cf_model, write_cf_model
from corpus_payload import corpus_to_rows

_APP_DIR = Path(__file__).resolve().parent
INSTANCES_DIR = _APP_DIR / "instances"

# Allow letters, digits, underscore, hyphen, dot — block path traversal.
_SAFE_INSTANCE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def sanitize_instance(instance: Any) -> str:
    text = str(instance or "").strip()
    if not text or not _SAFE_INSTANCE.match(text):
        raise ValueError(
            "instance must be 1–128 chars: letters, digits, . _ - "
            "(no path separators)"
        )
    return text


def instance_model_path(instance: str, *, base_dir: Path | None = None) -> Path:
    safe = sanitize_instance(instance)
    root = base_dir or INSTANCES_DIR
    return root / f"{safe}.json"


def instance_model_exists(instance: str, *, base_dir: Path | None = None) -> bool:
    return instance_model_path(instance, base_dir=base_dir).is_file()


def load_instance_model(instance: str, *, base_dir: Path | None = None) -> dict[str, Any]:
    path = instance_model_path(instance, base_dir=base_dir)
    if not path.is_file():
        raise FileNotFoundError(f"No model file for instance={instance!r} at {path}")
    model = load_cf_model(path)
    model["instance"] = sanitize_instance(instance)
    model["instance_path"] = str(path.resolve())
    return model


def save_instance_model(
    instance: str,
    model: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> Path:
    root = base_dir or INSTANCES_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = instance_model_path(instance, base_dir=root)
    payload = {**model, "instance": sanitize_instance(instance)}
    write_cf_model(payload, path)
    return path.resolve()


def train_instance_model(
    instance: str,
    corpus: dict[str, Any],
    *,
    trained_at: str,
    train_cfg: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """
    Train CF from corpus and overwrite instances/<instance>.json.

    `trained_at` is stored as `date` (dd/mm/yyyy HH:mm:ss) on the model file.

    Returns (model, saved_path).
    """
    safe = sanitize_instance(instance)
    train_cfg = train_cfg or {}
    rows, object_type_rows = corpus_to_rows(corpus)
    model = train_cf_model(
        rows,
        min_shared=int(train_cfg.get("min_shared", 5)),
        top_k=int(train_cfg.get("top_k", 50)),
        object_type_rows=object_type_rows or None,
    )
    model["date"] = trained_at
    saved = save_instance_model(safe, model, base_dir=base_dir)
    model["instance"] = safe
    model["instance_path"] = str(saved)
    return model, saved
