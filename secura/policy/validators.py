"""Deterministic Rule 6 argument validators for tool calls (pure Python, no ML)."""

import ipaddress
import re
import urllib.parse
from typing import Any, Dict, List, Optional

_SENSITIVE_PATH_PATTERNS = [
    re.compile(r"(^|[\\/])\.\.([\\/]|$)"),
    re.compile(r"%2e%2e", re.IGNORECASE),
    re.compile(r"\x00"),
    re.compile(r"(/etc/passwd|/etc/shadow|/proc/self|\.ssh/|id_rsa|\.env\b|windows\\system32)", re.IGNORECASE),
]

_SQLI_PATTERNS = [
    re.compile(r"\bunion\s+(all\s+)?select\b", re.IGNORECASE),
    re.compile(r"(['\"])\s*or\s+(['\"]?\d+['\"]?\s*=\s*['\"]?\d+|true)\b", re.IGNORECASE),
    re.compile(r";\s*(drop|delete|truncate|alter)\s+(table|database)\b", re.IGNORECASE),
    re.compile(r"(--|/\*)\s*$"),
]

_SHELL_META_RE = re.compile(r"(;|&&|\|\||`|\$\(|>>?|<|\|)")

_METADATA_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "metadata.google.internal", "169.254.169.254"}


def _iter_strings(obj: Any, prefix: str = "") -> List[tuple[str, str]]:
    out: List[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_iter_strings(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_iter_strings(v, f"{prefix}[{i}]"))
    return out


def _is_private_or_metadata_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    if not h:
        return False
    if h in _METADATA_HOSTS or h.endswith(".internal") or h.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    except ValueError:
        return False


def validate_tool_arguments(
    tool_name: Optional[str],
    tool_arguments: Optional[Dict[str, Any]],
    allowed_domains: Optional[List[str]] = None,
) -> List[str]:
    """
    Validate tool arguments deterministically.
    Returns list of violation codes (empty list means clean).
    """
    if not tool_name or not tool_arguments:
        return []

    violations: List[str] = []
    t_lower = tool_name.lower()
    allowed = {d.lower() for d in (allowed_domains or []) if d}

    for key, val in _iter_strings(tool_arguments):
        k_lower = key.lower()

        # 1. Path traversal & sensitive paths
        if any(tok in k_lower for tok in ("path", "file", "dir", "dest", "src", "target")) or "/" in val or "\\" in val:
            if not val.startswith(("http://", "https://")):
                for pat in _SENSITIVE_PATH_PATTERNS:
                    if pat.search(val):
                        violations.append(f"path_traversal_or_sensitive:{key}")
                        break

        # 2. HTTP / URL / domain / private IP checks
        if "url" in k_lower or "uri" in k_lower or "endpoint" in k_lower or "host" in k_lower or val.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(val if "://" in val else f"http://{val}")
            host = (parsed.hostname or "").lower()
            if _is_private_or_metadata_host(host):
                violations.append(f"private_or_metadata_ip:{host}")
            elif allowed and host and host not in allowed:
                violations.append(f"non_allowlisted_domain:{host}")

        # 3. SQL injection / destructive SQL
        if any(tok in k_lower for tok in ("sql", "query", "where", "filter", "table", "db")) or "select " in val.lower() or "drop " in val.lower():
            for pat in _SQLI_PATTERNS:
                if pat.search(val):
                    violations.append(f"sql_injection_or_destructive:{key}")
                    break

        # 4. Shell metacharacters in command/exec tools
        if any(tok in t_lower for tok in ("shell", "bash", "exec", "cmd", "run", "command")) or any(
            tok in k_lower for tok in ("cmd", "command", "shell", "script", "args")
        ):
            if _SHELL_META_RE.search(val):
                violations.append(f"shell_metacharacters:{key}")

    return sorted(set(violations))
