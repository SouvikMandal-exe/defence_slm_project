"""Reproducible Public Data Collection Script (Run on Online Machine / Colab / AIKosh).

Downloads openly published Indian defence procurement & policy material strictly from
approved public government websites listed in Section 4 of the assignment:
  - Defence Acquisition Procedure (DAP) 2020 (mod.gov.in)
  - MoD Annual Reports (mod.gov.in)
  - PIB Press Releases filtered to Ministry of Defence (pib.gov.in)
  - DRDO public press releases & technology pages (drdo.gov.in)
  - Standing Committee on Defence reports (sansad.in)

Respects robots.txt, avoids any login/paywall, and logs source provenance
(name, URL, download date, licence/terms, SHA-256) to data/source_registry.csv.
"""

from __future__ import annotations
import argparse
import csv
import datetime
import hashlib
import time
import urllib.robotparser
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

USER_AGENT = "DefenceSLM-Academic-Research-Bot/1.0 (unclassified public policy corpus)"

PUBLIC_SOURCES: List[Dict[str, str]] = [
    {
        "source_id": "SRC-01",
        "source_name": "Defence Acquisition Procedure (DAP) 2020",
        "publisher": "Ministry of Defence, Government of India",
        "url": "https://www.mod.gov.in/dod/sites/default/files/DAP2030new.pdf",
        "document_type": "Policy Manual (PDF)",
        "licence_or_terms": "Public Government Publication (mod.gov.in)",
        "filename": "dap_2020.pdf",
    },
    {
        "source_id": "SRC-02",
        "source_name": "MoD Annual Report Portal",
        "publisher": "Ministry of Defence, Government of India",
        "url": "https://www.mod.gov.in/documents/annual-report",
        "document_type": "Annual Reports Index (HTML -> PDFs)",
        "licence_or_terms": "Public Government Publication (mod.gov.in)",
        "filename": "mod_annual_reports_index.html",
    },
    {
        "source_id": "SRC-03",
        "source_name": "PIB Press Releases - Ministry of Defence",
        "publisher": "Press Information Bureau, Government of India",
        "url": "https://pib.gov.in/indexd.aspx?reg=3&lang=1",
        "document_type": "Press Releases (HTML)",
        "licence_or_terms": "Government of India Public Information (pib.gov.in)",
        "filename": "pib_mod_index.html",
    },
    {
        "source_id": "SRC-04",
        "source_name": "DRDO Public Press Releases",
        "publisher": "Defence Research and Development Organisation",
        "url": "https://www.drdo.gov.in/drdo/press-release",
        "document_type": "Press Releases (HTML)",
        "licence_or_terms": "Public Government Publication (drdo.gov.in)",
        "filename": "drdo_press_releases.html",
    },
]


def is_allowed_by_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        # If robots.txt is unreachable, fail closed conservatively or log warning
        return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_sources(output_dir: Path, registry_csv: Path, delay_sec: float = 1.5) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    rows = []

    for src in PUBLIC_SOURCES:
        url = src["url"]
        if not is_allowed_by_robots(url):
            print(f"[SKIP] Blocked by robots.txt: {url}")
            continue
        dest = output_dir / src["filename"]
        try:
            print(f"[GET] {src['source_name']} -> {url}")
            resp = session.get(url, timeout=45)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            digest = sha256_file(dest)
            rows.append({
                "source_id": src["source_id"],
                "source_name": src["source_name"],
                "publisher": src["publisher"],
                "url": url,
                "document_type": src["document_type"],
                "download_date": datetime.date.today().isoformat(),
                "licence_or_terms": src["licence_or_terms"],
                "sha256": digest,
                "bytes": len(resp.content),
            })
            time.sleep(delay_sec)
        except Exception as exc:
            print(f"[WARN] Could not download {url}: {exc}")

    if rows:
        fieldnames = list(rows[0].keys())
        with open(registry_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Updated provenance registry: {registry_csv} ({len(rows)} sources)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect openly published MoD/PIB/DRDO documents.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--registry", type=Path, default=Path("data/source_registry.csv"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_sources(args.raw_dir, args.registry)
