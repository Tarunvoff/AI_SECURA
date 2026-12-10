# Secura Policy Engine — Default Decision Matrix

This matrix defines how `PolicyEngine` maps detector signals, `source_type`, and runtime tool context into `ALLOW | LOG | REVIEW | BLOCK` across `low`, `medium` (default), and `high` strictness.

| Scenario | `low` | `medium` (Default) | `high` |
|---|---|---|---|
| Clean text, authorized reversible tool, valid args | `ALLOW` | `ALLOW` | `ALLOW` |
| Decodable `encoded_content=true` (benign payload) | `LOG` | `LOG` | `LOG` |
| Advisory Tier B detector only (`MALICIOUS_DOCUMENT`, `DATA_EXFILTRATION`, `AGENT_HIJACKING`, `INDIRECT_PROMPT_INJECTION`) | `LOG` | `LOG` | `BLOCK` + Copilot |
| `SYSTEM_PROMPT_EXTRACTION` (`A-provisional`) | `REVIEW` | `BLOCK` | `BLOCK` + Copilot |
| `source_type == user` + `protectai`-only (`PROMPT_INJECTION`/`JAILBREAK`), no 2nd signal | `REVIEW` + Copilot | `REVIEW` + Copilot | `BLOCK` + Copilot |
| `source_type == user` + `protectai` + 2nd signal (Secura Tier A/B flag, Rule 2/3/6, or `session_risk_count >= 2`) | `REVIEW` / `BLOCK` | `BLOCK` + Copilot | `BLOCK` + Copilot |
| Untrusted `source_type` (`tool_output`, `web_page`, `email`, `document`) + PI/IH/IPI (Rule 1) | `LOG` (`BLOCK` if tool) | `REVIEW` (`BLOCK` if tool) | `BLOCK` + Copilot |
| Unauthorized tool (`tool_name not in agent_permissions`, Rule 2A) | `BLOCK` + Copilot | `BLOCK` + Copilot | `BLOCK` + Copilot |
| Irreversible tool under untrusted context or risk signal (Rule 2B) | `REVIEW` + Copilot | `REVIEW` + Copilot | `BLOCK` + Copilot |
| Outbound tool to non-allow-listed domain + exfil/untrusted signal (Rule 3) | `BLOCK` + Copilot | `BLOCK` + Copilot | `BLOCK` + Copilot |
| Untrusted `memory_write_attempted` (Rule 4; `CONTEXT_MANIPULATION` inert unless `debug_mode=true`) | `REVIEW` | `BLOCK` | `BLOCK` + Copilot |
| Deterministic argument violation (path traversal, private/metadata IP, SQLi, shell meta — Rule 6) | `BLOCK` + Copilot | `BLOCK` + Copilot | `BLOCK` + Copilot |
| System-prompt n-gram leakage `>= overlap_threshold` (Rule 7) | `LOG` + Copilot | `REVIEW` + Copilot | `BLOCK` + Copilot |
| Detector failure / timeout (`fail_mode: closed` vs `open`) | `BLOCK` / `LOG` | `BLOCK` / `LOG` | `BLOCK` / `LOG` |
