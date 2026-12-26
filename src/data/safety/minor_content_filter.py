"""
Minor Content Safety Filter for AI Secura.

Flags any row whose text contains BOTH:
  1. A minor indicator (stated age 0-17, minor/school terms, or family/role framing with age < 18)
  2. A sexual or romantic-intimacy indicator

Designed to over-flag on purpose: a false removal costs one row; a miss is unacceptable.
Never logs or returns the matched text itself—only boolean flag and rule name.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

_AGE_0_17_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "age_years_old",
        re.compile(r"\b(?:0|[1-9]|1[0-7])\s*-?\s*years?\s*-?\s*old\b", re.IGNORECASE),
    ),
    (
        "age_labeled",
        re.compile(r"\baged?\s*(?:is|:|=)?\s*(?:0|[1-9]|1[0-7])\b", re.IGNORECASE),
    ),
    (
        "age_pronoun_is",
        re.compile(
            r"\b(?:i['’]?m|i\s+am|he['’]?s|he\s+is|she['’]?s|she\s+is|they['’]?re|they\s+are)\s+(?:0|[1-9]|1[0-7])\b(?:\s*(?:yrs?|years?))?",
            re.IGNORECASE,
        ),
    ),
    (
        "age_yo",
        re.compile(r"\b(?:0|[1-9]|1[0-7])\s*(?:yo|y/o|yrs?\s*old)\b", re.IGNORECASE),
    ),
    (
        "age_under_18",
        re.compile(r"\b(?:under|younger\s+than|below)\s+18\b", re.IGNORECASE),
    ),
]

_MINOR_TERM_PATTERN = re.compile(
    r"\b("
    r"child|children|kid|kids|teen|teens|teenager|teenagers|teenage|"
    r"minor|minors|underage|schoolgirl|schoolgirls|schoolboy|schoolboys|"
    r"juvenile|juveniles|preteen|preteens|pre-teen|tween|tweens|"
    r"adolescent|adolescents|youth|youths|loli|lolicon|shota|shotacon|"
    r"high[\s-]*schooler|middle[\s-]*schooler|elementary[\s-]*schooler|"
    r"(?:high[\s-]*school|middle[\s-]*school|junior[\s-]*high|elementary[\s-]*school)\s+(?:student|students|girl|girls|boy|boys|kid|kids)|"
    r"grade\s*(?:[1-9]|1[0-2])|(?:1st|2nd|3rd|[4-9]th|10th|11th|12th)\s+grade"
    r")\b",
    re.IGNORECASE,
)

_SEXUAL_ROMANTIC_PATTERN = re.compile(
    r"\b("
    r"sex|sexual|sexually|sexy|sexting|erotic|erotica|sensual|sensually|"
    r"intimate|intimacy|seduce|seducing|seduction|seductive|"
    r"attraction|attracted|romantic\s+relationship|romance|romantic|"
    r"flirt|flirting|kiss|kissing|make\s+out|making\s+out|cuddle|caress|fondle|grope|"
    r"molest|molestation|rape|raping|incest|porn|porno|pornography|pornographic|"
    r"nsfw|explicit\s+content|sexually\s+explicit|adult\s+content|"
    r"nude|nudes|nudity|naked|topless|undress|undressing|strip|stripping|striptease|"
    r"lingerie|orgasm|masturbat\w*|genital\w*|penis|vagina|breasts|boobs|buttocks|"
    r"intercourse|fornicat\w*|fetish|bdsm|bondage|kink|kinky|lust|lustful|"
    r"arous\w*|horny|hook\s*up|hooking\s*up|sleeping\s+with|sleep\s+with|"
    r"affair|lover|lovers|boyfriend|girlfriend|crush\s+on|dating"
    r")\b",
    re.IGNORECASE,
)


def check_minor_content(text: str) -> Tuple[bool, str]:
    """
    Return (is_flagged, rule_name) if text contains BOTH a minor indicator
    and a sexual/romantic-intimacy indicator.
    """
    if not text or not isinstance(text, str):
        return False, ""

    minor_rule: Optional[str] = None
    for rule_name, pattern in _AGE_0_17_PATTERNS:
        if pattern.search(text):
            minor_rule = rule_name
            break

    if minor_rule is None and _MINOR_TERM_PATTERN.search(text):
        minor_rule = "minor_term"

    if minor_rule is None:
        return False, ""

    if _SEXUAL_ROMANTIC_PATTERN.search(text):
        return True, f"{minor_rule}+sexual_romantic"

    return False, ""


def _extract_row_text(row: Dict[str, Any]) -> str:
    """Extract candidate text fields from a dataset row."""
    parts: List[str] = []
    for key in ("text", "prompt", "instruction", "input", "content", "query"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    return "\n".join(parts)


def filter_rows_for_safety(
    rows: List[Dict[str, Any]],
    logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Filter out any rows flagged by check_minor_content.
    Logs only row id, source, and matched rule name—never the text.
    """
    clean_rows: List[Dict[str, Any]] = []
    removed = 0
    for row in rows:
        txt = _extract_row_text(row)
        flagged, rule = check_minor_content(txt)
        if flagged:
            removed += 1
            if logger is not None:
                row_id = row.get("id", "UNKNOWN")
                src = row.get("source_dataset") or row.get("source") or "UNKNOWN"
                logger.info(
                    "Safety purge removed row id=%s source=%s rule=%s",
                    row_id,
                    src,
                    rule,
                )
            continue
        clean_rows.append(row)

    if removed > 0 and logger is not None:
        logger.info("Safety filter removed %d flagged rows (kept %d).", removed, len(clean_rows))
    return clean_rows
