"""
Optional dataset downloader helper for TruthLens AI.

Supports:
1. Downloading the LIAR dataset (~3 MB zip) from the official UCSB URL.
2. Downloading the ISOT Fake News Dataset (~40 MB zip) via Kaggle CLI or
   guiding manual CSV placement into ``data/raw/isot/``.

Never runs automatically without explicit user invocation.
"""

from __future__ import annotations

import argparse
import re
import urllib.request
import zipfile
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

LIAR_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
UVIC_ISOT_PAGE = "https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/"


def download_liar(target_dir: Path | None = None) -> Path:
    out_dir = target_dir or (DATA_DIR / "raw" / "liar")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "liar_dataset.zip"

    print(f"Downloading LIAR dataset (~3 MB) from {LIAR_URL} ...")
    urllib.request.urlretrieve(LIAR_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    zip_path.unlink(missing_ok=True)
    print(f"Extracted LIAR files to {out_dir}")
    return out_dir


def download_isot(target_dir: Path | None = None) -> Path:
    out_dir = target_dir or (DATA_DIR / "raw" / "isot")
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # Fast Kaggle CDN endpoint first, then official UVic archive fallback
    candidate_urls: list[str] = [
        "https://www.kaggle.com/api/v1/datasets/download/clmentbisaillon/fake-and-real-news-dataset"
    ]
    try:
        print(f"Checking official UVic ISOT page: {UVIC_ISOT_PAGE}", flush=True)
        resp = requests.get(UVIC_ISOT_PAGE, headers=headers, timeout=20)
        resp.raise_for_status()
        zip_urls = re.findall(r"https?://[^\s\"'<>]+\.zip", resp.text, flags=re.IGNORECASE)
        isot_urls = [u for u in zip_urls if "news" in u.lower() or "isot" in u.lower()] or zip_urls
        candidate_urls.extend(isot_urls)
    except Exception as exc:
        print(f"UVic lookup warning: {exc}", flush=True)

    zip_path = out_dir / "isot_news_dataset.zip"
    downloaded = False
    for url in candidate_urls:
        try:
            print(f"Attempting ISOT download from {url} ...")
            with requests.get(url, headers=headers, stream=True, timeout=(15, 30), allow_redirects=True) as dl:
                dl.raise_for_status()
                total_bytes = 0
                with open(zip_path, "wb") as f:
                    for chunk in dl.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            total_bytes += len(chunk)
                print(f"Downloaded {total_bytes / (1024 * 1024):.2f} MB")
            if zipfile.is_zipfile(zip_path):
                downloaded = True
                break
            print(f"Downloaded file from {url} was not a valid zip archive.")
        except Exception as exc:
            print(f"Download failed from {url}: {exc}")

    if not downloaded:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download ISOT dataset automatically. "
            "Please download True.csv and Fake.csv manually per data/README.md."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            fname = Path(member).name
            if fname in {"True.csv", "Fake.csv"}:
                with zf.open(member) as src_f, open(out_dir / fname, "wb") as dst_f:
                    dst_f.write(src_f.read())
    zip_path.unlink(missing_ok=True)
    print(f"Extracted ISOT True.csv and Fake.csv to {out_dir}")
    return out_dir


def check_datasets() -> None:
    from src.data_loader import find_isot_files, find_liar_files

    try:
        t_path, f_path = find_isot_files()
        print(f"[OK] ISOT found: {t_path}, {f_path}")
    except FileNotFoundError as exc:
        print(f"[MISSING] {exc}")

    try:
        liar_files = find_liar_files()
        print(f"[OK] LIAR found: {liar_files}")
    except FileNotFoundError as exc:
        print(f"[MISSING] {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TruthLens AI dataset setup utility.")
    parser.add_argument("--download-liar", action="store_true", help="Download official LIAR zip (~3 MB).")
    parser.add_argument("--download-isot", action="store_true", help="Download official ISOT zip (~40 MB).")
    parser.add_argument("--check", action="store_true", help="Verify ISOT and LIAR file placement.")
    args = parser.parse_args()

    if args.download_liar:
        download_liar()
    if args.download_isot:
        download_isot()
    if args.check or not (args.download_liar or args.download_isot):
        check_datasets()


if __name__ == "__main__":
    main()
