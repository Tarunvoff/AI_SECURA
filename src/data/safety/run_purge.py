"""
Content-safety purge runner across all data directories.

Scans every JSONL file in:
  data/raw, data/processed, data/train, data/validation, data/test, data/eval_only
Removes flagged rows in-place (never redacting/editing), writes a removal log
containing ONLY row_id, source, file, and rule (never text), prints per-file
and per-source counts, and re-scans to verify 0 flagged rows remain.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.safety.minor_content_filter import check_minor_content, _extract_row_text

TARGET_DIRS = [
    "data/raw",
    "data/processed",
    "data/train",
    "data/validation",
    "data/test",
    "data/eval_only",
]


def scan_and_purge(purge: bool = True, log_path: Path = PROJECT_ROOT / "data" / "safety_removal_log.jsonl") -> Dict[str, Any]:
    per_file: List[Dict[str, Any]] = []
    per_source: Dict[str, Dict[str, int]] = defaultdict(lambda: {"scanned": 0, "removed": 0})
    removal_records: List[Dict[str, str]] = []

    total_scanned = 0
    total_removed = 0

    for rel_dir in TARGET_DIRS:
        dir_path = PROJECT_ROOT / rel_dir
        if not dir_path.exists():
            continue
        for file_path in sorted(dir_path.rglob("*.jsonl")):
            scanned = 0
            removed = 0
            kept_lines: List[str] = []

            with open(file_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    raw_line = line.rstrip("\r\n")
                    if not raw_line.strip():
                        continue
                    scanned += 1
                    total_scanned += 1
                    row = json.loads(raw_line)
                    src = str(row.get("source_dataset") or row.get("source") or file_path.stem)
                    per_source[src]["scanned"] += 1

                    txt = _extract_row_text(row)
                    flagged, rule = check_minor_content(txt)
                    if flagged:
                        removed += 1
                        total_removed += 1
                        per_source[src]["removed"] += 1
                        removal_records.append({
                            "row_id": str(row.get("id", f"{file_path.name}:{idx}")),
                            "source": src,
                            "file": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                            "rule": rule,
                        })
                    else:
                        kept_lines.append(raw_line)

            if purge and removed > 0:
                with open(file_path, "w", encoding="utf-8") as f:
                    for ln in kept_lines:
                        f.write(ln + "\n")

            per_file.append({
                "file": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "scanned": scanned,
                "removed": removed,
            })

    if purge and removal_records:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            for rec in removal_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total_scanned": total_scanned,
        "total_removed": total_removed,
        "per_file": per_file,
        "per_source": dict(per_source),
    }


def main() -> None:
    print("=" * 80)
    print("STEP 1: CONTENT-SAFETY PURGE (PASS 1 - PURGE)")
    print("=" * 80)
    res1 = scan_and_purge(purge=True)
    print(f"Total scanned: {res1['total_scanned']:,d} | Total removed: {res1['total_removed']:,d}")

    print("\n--- Per-File Counts ---")
    for item in res1["per_file"]:
        print(f"  {item['file']:<60} scanned={item['scanned']:>8,d}  removed={item['removed']:>6,d}")

    print("\n--- Per-Source Counts ---")
    over_threshold = []
    for src, counts in sorted(res1["per_source"].items()):
        pct = (counts["removed"] / counts["scanned"] * 100.0) if counts["scanned"] > 0 else 0.0
        print(f"  {src:<35} scanned={counts['scanned']:>8,d}  removed={counts['removed']:>6,d} ({pct:.4f}%)")
        if pct > 0.5:
            over_threshold.append((src, pct))

    print("\n" + "=" * 80)
    print("STEP 1: VERIFICATION RE-SCAN (PASS 2 - MUST BE 0)")
    print("=" * 80)
    res2 = scan_and_purge(purge=False)
    print(f"Second-scan flagged count: {res2['total_removed']} (scanned {res2['total_scanned']:,d} rows)")
    assert res2["total_removed"] == 0, f"ERROR: {res2['total_removed']} flagged rows still remain!"

    if over_threshold:
        print(f"\nWARNING: >0.5% flagged in sources: {over_threshold}")


if __name__ == "__main__":
    main()
