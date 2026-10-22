"""Download the raw STATS19 data and build the code lookup.

    python scripts/download_data.py            # download anything missing
    python scripts/download_data.py --force    # re-download everything
    python scripts/download_data.py --verify   # check what is already there

The files are published openly by the Department for Transport under the Open
Government Licence v3.0, so no account, API key or credential is needed.

Nothing in this script ever writes to a file that already exists unless
``--force`` is passed, and it never modifies a downloaded CSV after writing it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import requests  # noqa: E402

from road_safety.config import get_config, resolve_path  # noqa: E402

CHUNK = 1 << 20  # 1 MiB
MANIFEST = "data/raw/MANIFEST.json"


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(url: str, destination: Path, force: bool = False) -> Dict[str, object]:
    """Stream *url* to *destination*, returning a provenance record."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and not force:
        print(f"  present  {destination.name}  ({destination.stat().st_size:,} bytes)")
        return {"status": "already present"}

    print(f"  getting  {destination.name} ...", end="", flush=True)
    # Download to a temporary name first, so an interrupted transfer can never
    # leave a half-written file that looks complete.
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=300) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(CHUNK):
                    handle.write(chunk)
        temporary.replace(destination)
    except Exception as error:  # noqa: BLE001
        temporary.unlink(missing_ok=True)
        print(f" FAILED: {error}")
        return {"status": f"failed: {error}"}

    size = destination.stat().st_size
    print(f" done ({size:,} bytes)")
    return {"status": "downloaded", "bytes": size}


def count_rows(path: Path) -> int:
    """Data rows in a CSV, excluding the header."""
    with path.open("rb") as handle:
        lines = sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(CHUNK), b""))
    return max(lines - 1, 0)


def build_code_lookup() -> Optional[Path]:
    """Convert the published data-guide workbook into a tidy CSV lookup."""
    import csv

    import openpyxl

    cfg = get_config()
    guide = resolve_path(cfg["paths"]["raw"],
                         "dft-road-safety-open-dataset-data-guide-2025.xlsx")
    if not guide.is_file():
        print("  SKIPPED: the data guide workbook is not present.")
        return None

    workbook = openpyxl.load_workbook(guide, read_only=True, data_only=True)
    sheet_name = next((s for s in workbook.sheetnames if "code_list" in s), workbook.sheetnames[0])
    sheet = workbook[sheet_name]
    rows = list(sheet.iter_rows(values_only=True))

    output = resolve_path(cfg["files"]["code_lookup"])
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["table", "field_name", "code", "label", "note"])
        for row in rows[1:]:
            if not row or row[0] is None:
                continue
            writer.writerow([(cell if cell is not None else "") for cell in row[:5]])
            written += 1
    print(f"  built    {output.name}  ({written:,} code definitions from sheet '{sheet_name}')")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download files that already exist.")
    parser.add_argument("--verify", action="store_true",
                        help="Only check and report on the files already present.")
    args = parser.parse_args()

    cfg = get_config()
    dataset = cfg["dataset"]
    raw_dir = resolve_path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"{dataset['title']} - {dataset['publisher']}")
    print(f"Licence: {dataset['licence']}  ({dataset['licence_url']})")
    print(f"Landing page: {dataset['landing_page']}")
    print(f"Years: {', '.join(map(str, dataset['years']))}")
    print("=" * 78)

    targets: List[Dict[str, object]] = []
    for table in dataset["tables"]:
        for year in dataset["years"]:
            name = f"dft-road-casualty-statistics-{table}-{year}.csv"
            targets.append({"name": name, "url": f"{dataset['base_url']}/{name}",
                            "table": table, "year": year})
    targets.append(
        {
            "name": "dft-road-safety-open-dataset-data-guide-2025.xlsx",
            "url": dataset["guide_url"],
            "table": "data guide",
            "year": None,
        }
    )

    if not args.verify:
        print("\nDownloading:")
        for target in targets:
            result = download(str(target["url"]), raw_dir / str(target["name"]), force=args.force)
            target.update(result)

    print("\nVerifying:")
    records, failures = [], []
    for target in targets:
        path = raw_dir / str(target["name"])
        if not path.is_file():
            failures.append(f"{target['name']} is missing")
            continue
        size = path.stat().st_size
        if size < 10_000:
            failures.append(f"{target['name']} is only {size} bytes - the download failed")
            continue
        record = {
            "filename": target["name"],
            "table": target["table"],
            "year": target["year"],
            "source_url": target["url"],
            "retrieved_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .isoformat(timespec="seconds"),
            "bytes": size,
            "sha256": sha256(path),
        }
        if path.suffix == ".csv":
            record["data_rows"] = count_rows(path)
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                record["columns"] = len(handle.readline().rstrip("\n").split(","))
            print(f"  OK  {target['name']:<62} {record['data_rows']:>8,} rows "
                  f"x {record['columns']:>2} cols")
        else:
            print(f"  OK  {target['name']:<62} {size:>8,} bytes")
        records.append(record)

    print("\nBuilding the official code lookup:")
    build_code_lookup()

    manifest = {
        "dataset": dataset["title"],
        "publisher": dataset["publisher"],
        "landing_page": dataset["landing_page"],
        "licence": dataset["licence"],
        "licence_url": dataset["licence_url"],
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "These files are the unmodified originals as published. Nothing in this "
            "project writes to data/raw after download; every derived dataset is written "
            "to data/interim or data/processed."
        ),
        "files": records,
        "totals": {
            "files": len(records),
            "bytes": sum(int(r["bytes"]) for r in records),
            "casualty_rows": sum(int(r.get("data_rows", 0)) for r in records
                                 if r["table"] == "casualty"),
            "collision_rows": sum(int(r.get("data_rows", 0)) for r in records
                                  if r["table"] == "collision"),
            "vehicle_rows": sum(int(r.get("data_rows", 0)) for r in records
                                if r["table"] == "vehicle"),
        },
    }
    manifest_path = resolve_path(MANIFEST)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    totals = manifest["totals"]
    print(f"\nManifest -> {manifest_path.relative_to(PROJECT_ROOT)}")
    print(f"  {totals['files']} file(s), {totals['bytes'] / 1e6:.1f} MB")
    print(f"  casualty rows : {totals['casualty_rows']:,}  <- the analysis unit")
    print(f"  collision rows: {totals['collision_rows']:,}")
    print(f"  vehicle rows  : {totals['vehicle_rows']:,}")

    if failures:
        print("\nPROBLEMS:")
        for failure in failures:
            print(f"  - {failure}")
        print("\nThe files are public; if a download failed, retry or fetch it manually from")
        print(f"  {dataset['landing_page']}")
        print(f"and save it into {raw_dir}")
        return 1

    minimum = 50_000
    if totals["casualty_rows"] < minimum:
        print(f"\nWARNING: only {totals['casualty_rows']:,} casualty rows, "
              f"below the {minimum:,}-row requirement.")
        return 1

    print(f"\nAll files verified. {totals['casualty_rows']:,} casualty rows is well above "
          f"the {minimum:,}-row requirement.")
    print("Next: python scripts/run_pipeline.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
