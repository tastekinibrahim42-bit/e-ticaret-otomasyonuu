"""Dönüşüm kaydı: veri üzerinde yapılan her adım burada tutulur."""
from __future__ import annotations

from datetime import datetime, timezone


class TransformationLog:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, kaynak: str, adim: str, aciklama: str, once: int | None = None,
            sonra: int | None = None, etkilenen: int | None = None) -> None:
        if etkilenen is None and once is not None and sonra is not None:
            etkilenen = once - sonra
        self.steps.append({
            "sira": len(self.steps) + 1, "kaynak": kaynak, "adim": adim,
            "aciklama": aciklama, "kayit_once": once, "kayit_sonra": sonra,
            "etkilenen_kayit": etkilenen,
            "zaman": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

    def to_list(self) -> list[dict]:
        return list(self.steps)
