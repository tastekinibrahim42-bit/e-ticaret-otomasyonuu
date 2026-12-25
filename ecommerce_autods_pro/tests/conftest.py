"""Ortak test ayarları ve sonuç özeti (reports/test_sonuclari.json)."""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_START = time.time()


def pytest_configure(config):
    config.addinivalue_line("markers", "network: ağ erişimi gerektirir")


def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    count = lambda key: len([r for r in reporter.stats.get(key, []) if getattr(r, "when", "call") == "call"])  # noqa: E731
    passed, failed, skipped = count("passed"), count("failed") + len(reporter.stats.get("error", [])), len(reporter.stats.get("skipped", []))
    summary = {"zaman": datetime.now(timezone.utc).isoformat(timespec="seconds"), "toplam": passed + failed,
               "basarili": passed, "basarisiz": failed, "atlanan": skipped, "sure_sn": round(time.time() - _START, 1)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "test_sonuclari.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture(scope="session")
def products():
    path = ROOT / "data" / "processed" / "urunler.parquet"
    if not path.exists():
        pytest.skip("İşlenmiş veri yok; önce boru hattını çalıştırın.")
    return pd.read_parquet(path)


@pytest.fixture()
def toy_sales():
    """Küçük, elle doğrulanabilir işlem tablosu."""
    rows = []
    base = pd.Timestamp("2011-01-01")
    for cust in range(1, 41):
        n_orders = 1 + cust % 5
        for order in range(n_orders):
            day = base + pd.Timedelta(days=(cust * 7 + order * 30) % 300)
            for item in range(1 + (cust + order) % 3):
                rows.append({"fatura_no": f"F{cust}_{order}", "stok_kodu": f"{10000 + (cust + item) % 6}",
                             "urun_adi": f"URUN {(cust + item) % 6}", "adet": 1 + item, "tarih": day,
                             "birim_fiyat": 2.0 + item, "musteri_id": cust, "ulke": "United Kingdom"})
    df = pd.DataFrame(rows)
    df["tutar"] = df["adet"] * df["birim_fiyat"]
    df["musteri_id"] = df["musteri_id"].astype("Int64")
    return df
