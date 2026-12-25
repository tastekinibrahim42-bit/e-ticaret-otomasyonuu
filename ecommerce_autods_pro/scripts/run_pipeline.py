"""Boru hattını komut satırından çalıştırır.

    python scripts/run_pipeline.py              # mevcut ham veriyle temizle + analiz + model
    python scripts/run_pipeline.py --collect    # önce açık kaynakları indir/güncelle
    python scripts/run_pipeline.py --probe      # pazaryeri robots.txt erişimini de kaydet
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from src import pipeline  # noqa: E402
from src.database import store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="TicaretPulse veri boru hattı")
    parser.add_argument("--collect", action="store_true", help="Açık veri kaynaklarını indir veya güncelle")
    parser.add_argument("--probe", action="store_true", help="Pazaryeri erişim durumunu kaydet")
    parser.add_argument("--reports", action="store_true", help="Markdown raporlarını da üret")
    args = parser.parse_args()
    settings.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(settings.LOGS_DIR / "pipeline.log", encoding="utf-8")])
    history_path = settings.LOGS_DIR / "guncelleme_gecmisi.json"
    history = store.read_json(history_path, default=[]) or []
    try:
        summary = pipeline.run(collect=args.collect, probe=args.probe)
        if args.reports:
            from src.research import reports
            summary["raporlar"] = reports.write_all()
        history.append({"zaman": store.now_iso(), "durum": "basarili", "sure_sn": summary["meta"]["boru_hatti_suresi_sn"],
                        "gercek_urun": summary["meta"]["gercek_urun"], "gercek_islem": summary["meta"]["gercek_islem"]})
        store.write_json(history[-200:], history_path)
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:  # hata kaydedilir, eski çıktılar yerinde kalır
        logging.exception("Boru hattı başarısız")
        history.append({"zaman": store.now_iso(), "durum": "basarisiz", "hata": str(exc)[:300]})
        store.write_json(history[-200:], history_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
