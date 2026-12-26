"""Compatibility wrapper for scan_and_purge_jsonl used by evaluation scripts."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from src.data.safety.minor_content_filter import check_minor_content, _extract_row_text


def scan_and_purge_jsonl(
    file_path: Path,
    removal_log: List[Dict[str, str]],
    dry_run: bool = False,
) -> Tuple[int, int, Dict[str, int]]:
    """Scan a JSONL file and optionally remove flagged rows in-place."""
    scanned = 0
    flagged = 0
    per_source: Dict[str, int] = defaultdict(int)
    kept_lines: List[str] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            scanned += 1
            row = json.loads(raw)
            src = str(row.get("source_dataset") or row.get("source") or file_path.stem)
            is_flagged, rule = check_minor_content(_extract_row_text(row))
            if is_flagged:
                flagged += 1
                per_source[src] += 1
                removal_log.append({
                    "row_id": str(row.get("id", f"{file_path.name}:{idx}")),
                    "source": src,
                    "file": str(file_path),
                    "rule": rule,
                })
            elif not dry_run:
                kept_lines.append(raw)

    if not dry_run and flagged > 0:
        with open(file_path, "w", encoding="utf-8") as f:
            for ln in kept_lines:
                f.write(ln + "\n")

    return scanned, flagged, dict(per_source)
