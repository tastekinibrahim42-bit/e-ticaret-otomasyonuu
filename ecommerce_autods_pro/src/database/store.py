"""Dosya tabanlı veri katmanı: Parquet/JSON okuma-yazma ve meta veri kaydı."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import settings

META_PATH = settings.PROCESSED_DIR / "meta.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_table(df: pd.DataFrame, name: str, directory: Path | None = None) -> Path:
    directory = directory or settings.PROCESSED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)  # yarım yazılmış dosya eski veriyi bozmasın
    return path


def read_table(name: str, directory: Path | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    directory = directory or settings.PROCESSED_DIR
    return pd.read_parquet(directory / f"{name}.parquet", columns=columns)


def table_exists(name: str, directory: Path | None = None) -> bool:
    return ((directory or settings.PROCESSED_DIR) / f"{name}.parquet").exists()


def write_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def update_meta(**fields) -> dict:
    meta = read_json(META_PATH, default={}) or {}
    meta.update(fields)
    write_json(meta, META_PATH)
    return meta


def read_meta() -> dict:
    return read_json(META_PATH, default={}) or {}
