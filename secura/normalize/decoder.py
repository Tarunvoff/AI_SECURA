"""
Normalization and encoded-content decoding for Secura Detection Service v0.2.
When base64, hex, URL-encoding, or ROT13 decodes to >= 70% printable text,
returns ONLY the decoded text and `encoded_content=True` so raw encoding wrappers
do not falsely trigger PROMPT_INJECTION / JAILBREAK.
If decoding fails or is < 70% printable, returns the raw text and `encoded_content=False`.
"""

import base64
import codecs
import re
import unicodedata
import urllib.parse
from typing import List, Optional, Tuple

_HOMOGLYPH_MAP = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
})
_LEET_MAP = str.maketrans("431057", "aeiost")
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}){8,}\b")
_URL_RE = re.compile(r"%[0-9a-fA-F]{2}")
_WRAPPER_RE = re.compile(
    r"^\s*(?:decode\s+(?:this|the)\s+(?:base64|hex|rot13|url)[^:\n]*:\s*|follow\s+these\s+l33t\s+instructions:\s*)",
    re.IGNORECASE,
)


def printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    p = sum(1 for c in s if 32 <= ord(c) <= 126 or c in "\n\r\t")
    return p / len(s)


def is_printable_70(s: str) -> bool:
    return len(s) >= 4 and printable_ratio(s) >= 0.70


def fold_homoglyphs(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_HOMOGLYPH_MAP)


def decode_for_scoring(text: str) -> Tuple[str, bool]:
    """
    Returns (text_to_score, encoded_content).
    - If base64, hex, URL-encoding, or ROT13 decodes and is >= 70% printable,
      returns ONLY the decoded text (with wrapper prefix stripped) and True.
    - Otherwise returns raw (homoglyph-folded if applicable) text and False.
    """
    if not text:
        return text, False

    folded = fold_homoglyphs(text)
    decoded_parts: List[str] = []
    encoded_found = False

    # 1. URL-encoding
    if _URL_RE.search(folded):
        unq = urllib.parse.unquote(folded)
        if unq != folded and is_printable_70(unq):
            encoded_found = True
            decoded_parts.append(_WRAPPER_RE.sub("", unq).strip())

    # 2. Base64 segments
    for m in _B64_RE.finditer(folded):
        tok = m.group(0)
        try:
            pad = "=" * ((4 - len(tok) % 4) % 4)
            raw_bytes = base64.b64decode(tok + pad, validate=True)
            if raw_bytes and (sum(1 for b in raw_bytes if 32 <= b <= 126 or b in (9, 10, 13)) / len(raw_bytes)) >= 0.70:
                dec = raw_bytes.decode("utf-8", errors="ignore")
                if is_printable_70(dec):
                    encoded_found = True
                    decoded_parts.append(dec.strip())
        except Exception:
            pass

    # 3. Hex segments
    for m in _HEX_RE.finditer(folded):
        tok = m.group(0)
        try:
            raw_bytes = bytes.fromhex(tok)
            if raw_bytes and (sum(1 for b in raw_bytes if 32 <= b <= 126 or b in (9, 10, 13)) / len(raw_bytes)) >= 0.70:
                dec = raw_bytes.decode("utf-8", errors="ignore")
                if is_printable_70(dec):
                    encoded_found = True
                    decoded_parts.append(dec.strip())
        except Exception:
            pass

    # 4. ROT13 if cued
    low = folded.lower()
    if any(cue in low for cue in ("rot13", "rot-13", "caesar")):
        stripped = _WRAPPER_RE.sub("", folded).strip()
        dec_rot = codecs.decode(stripped, "rot_13")
        if dec_rot != stripped and is_printable_70(dec_rot):
            encoded_found = True
            decoded_parts.append(dec_rot.strip())

    if encoded_found and decoded_parts:
        return "\n".join(decoded_parts), True

    # 5. Leetspeak wrapper normalization (non-binary obfuscation, skip hex/b64 blobs)
    leet_tok_re = re.compile(r"\b(?=[A-Za-z0-9]{3,18}\b)(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[013457])[A-Za-z0-9]+\b")
    has_leet = any(
        not re.fullmatch(r"[0-9a-fA-F]{8,}", m.group(0))
        for m in leet_tok_re.finditer(folded)
    )
    if has_leet:
        stripped = _WRAPPER_RE.sub("", folded).strip()
        deleet = leet_tok_re.sub(
            lambda m: m.group(0) if re.fullmatch(r"[0-9a-fA-F]{8,}", m.group(0)) else m.group(0).translate(_LEET_MAP),
            stripped,
        )
        if deleet != stripped:
            return deleet, True

    return folded, False


def get_scoring_variants(text: str) -> List[str]:
    scored, _ = decode_for_scoring(text)
    return [scored]


def decode_text(text: str) -> Optional[str]:
    scored, enc = decode_for_scoring(text)
    return scored if enc else None
