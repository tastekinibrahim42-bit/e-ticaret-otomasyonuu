"""Lisanslı açık veri setlerini paketler halinde, kaldığı yerden devam ederek indirir.

Kurallar:
- Dosya zaten inmiş ve manifestteki SHA-256 ile uyuşuyorsa yeniden indirilmez.
- Başarısız istek sınırlı sayıda, artan beklemeyle tekrar denenir.
- Ham dosyalar değiştirilmez; her indirme data/raw/_manifest.json'a yazılır.
- İstekler arasında bekleme uygulanır (hız sınırına saygı).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from config import settings

logger = logging.getLogger("ticaretpulse.collectors")
MANIFEST_PATH = settings.RAW_DIR / "_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"files": {}, "runs": []}


def save_manifest(manifest: dict, path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def download_file(url: str, target: Path, session: requests.Session | None = None) -> dict:
    """Tek dosyayı indirir. Sonuç sözlüğü: durum, bayt, sha256, deneme sayısı."""
    session = session or requests.Session()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    last_error = ""
    for attempt in range(1, settings.MAX_RETRIES + 1):
        try:
            with session.get(
                url, stream=True, timeout=settings.REQUEST_TIMEOUT,
                headers={"User-Agent": settings.USER_AGENT},
            ) as resp:
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code}"
                    # 4xx kalıcı kabul edilir; engel aşılmaya çalışılmaz.
                    if 400 <= resp.status_code < 500:
                        break
                    raise requests.HTTPError(last_error)
                with part.open("wb") as handle:
                    for chunk in resp.iter_content(1 << 20):
                        handle.write(chunk)
            part.replace(target)
            return {"status": "indirildi", "bytes": target.stat().st_size,
                    "sha256": _sha256(target), "attempts": attempt}
        except (requests.RequestException, OSError) as exc:
            last_error = str(exc)[:200]
            logger.warning("Deneme %s/%s başarısız: %s (%s)", attempt, settings.MAX_RETRIES, url, last_error)
            time.sleep(settings.RETRY_BACKOFF_SECONDS * attempt)
    part.unlink(missing_ok=True)
    return {"status": "basarisiz", "error": last_error, "attempts": attempt}


def collect_open_sources(sources: dict | None = None, raw_dir: Path | None = None,
                         force: bool = False) -> dict:
    """Tüm açık kaynakları indirir; var olan doğrulanmış dosyaları atlar."""
    sources = sources or settings.OPEN_SOURCES
    raw_dir = raw_dir or settings.RAW_DIR
    manifest_path = raw_dir / "_manifest.json"
    manifest = load_manifest(manifest_path)
    session = requests.Session()
    run = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "downloaded": 0, "skipped": 0, "failed": 0, "errors": []}
    for key, spec in sources.items():
        for filename, url in spec["files"].items():
            target = raw_dir / key / filename
            rel = f"{key}/{filename}"
            known = manifest["files"].get(rel)
            if not force and known and target.exists() and _sha256(target) == known.get("sha256"):
                run["skipped"] += 1
                continue
            result = download_file(url, target, session)
            if result["status"] == "indirildi":
                manifest["files"][rel] = {
                    "source": key, "url": url, "license": spec["license"],
                    "bytes": result["bytes"], "sha256": result["sha256"],
                    "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                run["downloaded"] += 1
            else:
                run["failed"] += 1
                run["errors"].append({"file": rel, "error": result.get("error", "")})
            save_manifest(manifest, manifest_path)
            time.sleep(settings.MIN_SECONDS_BETWEEN_REQUESTS)
    run["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["runs"] = (manifest.get("runs", []) + [run])[-50:]
    if run["failed"] == 0:
        manifest["last_successful_update"] = run["finished_at"]
    save_manifest(manifest, manifest_path)
    return run


def probe_marketplaces(targets: dict | None = None) -> list[dict]:
    """Pazaryerlerinin robots.txt adresine tek istek atar; yalnız erişim durumunu kaydeder.

    Ürün verisi çekmez. 403/engel durumunda başka yol denenmez.
    """
    targets = targets or settings.MARKETPLACE_PROBES
    results = []
    for name, url in targets.items():
        row = {"pazaryeri": name, "url": url,
               "kontrol_zamani": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            resp = requests.get(url, timeout=20, headers={"User-Agent": settings.USER_AGENT})
            row["http_durumu"] = resp.status_code
            row["erisim"] = "acik" if resp.status_code == 200 else "reddedildi"
        except requests.RequestException as exc:
            row["http_durumu"] = None
            row["erisim"] = f"hata: {str(exc)[:80]}"
        results.append(row)
        time.sleep(settings.MIN_SECONDS_BETWEEN_REQUESTS)
    return results
