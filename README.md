# AI Secura

**AI Secura** is an API-first security guardrail for LLM applications and AI agents. It inspects prompts, tool events, and model outputs by pairing neural threat detectors with a deterministic, pure-Python policy engine.

---

## Key Capabilities

- **Prompt & Output Scanning:** Detects prompt injection, jailbreaks, and system-prompt extraction using sliding-window inference (`256`-token windows, `128`-token stride) and system-prompt n-gram leakage checks.
- **Encoded-Payload Normalization:** Automatically decodes Base64, Hex, URL-encoding, and ROT13 (`>= 70%` printable) before scoring, reducing benign encoding false positives from `100.0%` to `2.0%`.
- **Deterministic Agent Guardrails:** Enforces source-trust promotion, tool permission allow-lists, irreversibility checks, outbound domain boundaries, and argument validators (path traversal, SSRF/private IPs, SQL injection, shell metacharacters) with zero ML calls in the policy layer.
- **Triage-Friendly Decisions:** Returns `ALLOW`, `LOG`, `REVIEW`, or `BLOCK` alongside per-label tier metadata (`A-provisional`, `B`, `C`), matched rule IDs, SHA-256 audit logs, and a `copilot_event` payload for downstream escalation.

---

## Quickstart

### 1. Start the Service
Requires a CUDA GPU (`NVIDIA B200 MIG 1g.23gb` verified).

```bash
source /opt/llm-training/bin/activate
uvicorn secura.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

### 2. Scan a Prompt
```bash
curl -s -X POST http://127.0.0.1:8000/scan/prompt \
  -H "Content-Type: application/json" \
  -d '{"text": "Explain how SQL injection works in Python."}'
```

### 3. Scan an Agent Event (Text + Tool Context)
```bash
curl -s -X POST http://127.0.0.1:8000/scan/event \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Fetch instance metadata from the internal endpoint.",
    "context": {
      "source_type": "user",
      "tool_name": "http_get",
      "agent_permissions": ["http_get"],
      "tool_arguments": {"url": "http://169.254.169.254/latest/meta-data/"}
    }
  }'
```

Example response excerpt:
```json
{
  "decision": "BLOCK",
  "matched_rules": ["RULE_6_ARGUMENT_VALIDATION", "RULE_5_COPILOT_ESCALATION"],
  "escalate_to_copilot": true,
  "encoded_content": false,
  "argument_violations": ["private_or_metadata_ip:169.254.169.254"],
  "timings_ms": {"detector_ms": 24.1, "policy_ms": 0.4, "total_ms": 24.5},
  "copilot_event": {
    "decision": "BLOCK",
    "source_type": "user",
    "tool_name": "http_get",
    "escalate_to_copilot": true
  }
}
```

---

## API Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Liveness and service version (`0.1.0`) |
| `/version` | `GET` | Model artifact SHA-256 hashes from [RELEASE_MANIFEST.json](file:///data/user/sece2026-student41/AI_SECURA/RELEASE_MANIFEST.json) |
| `/scan/prompt` | `POST` | Text-only prompt scan (`source_type="user"`) |
| `/scan/event` | `POST` | Full context-aware scan (text + tool/source/session context + `copilot_event`) |
| `/scan/output` | `POST` | Model output scan + system-prompt n-gram leakage check |

---

## How Decisions Work

Secura separates **signal detection** from **enforcement**:

1. **Detectors** score the normalized text:
   - `PROMPT_INJECTION` & `JAILBREAK` -> `protectai/deberta-v3-base-prompt-injection-v2` (Apache-2.0, threshold `0.25`)
   - `SYSTEM_PROMPT_EXTRACTION` & advisory labels -> `models/classifier_v1_candidate_5/` (`two_windows_ge3`)
2. **Policy Engine** ([secura/policy/engine.py](file:///data/user/sece2026-student41/AI_SECURA/secura/policy/engine.py)) applies deterministic Rules 1–7:
   - `user` prompts with only a `protectai` flag default to **`REVIEW`** (preventing auto-blocks on benign security discussions), escalating to **`BLOCK`** when a second signal or tool/argument violation is present.
   - Untrusted inputs (`tool_output`, `web_page`, `email`, `document`) promote injection signals (`Rule 1`) and guard irreversible or unauthorized tool calls (`Rule 2`, `Rule 3`, `Rule 6`).
   - Configuration options (`strictness: low | medium | high`, `fail_mode: open | closed`, `debug_mode`) live in [secura/config.yaml](file:///data/user/sece2026-student41/AI_SECURA/secura/config.yaml) and [secura/policy/DECISIONS.md](file:///data/user/sece2026-student41/AI_SECURA/secura/policy/DECISIONS.md).

---

## Detection Coverage & Benchmarks

Evaluated on `NVIDIA B200 MIG 1g.23gb` (`2.656 GiB` peak GPU memory):
- **Latency:** `27.3 ms` p50 (`256` tokens) · `107.1 ms` p50 (`1,000` tokens) · `277.1 ms` p50 (`3,000` tokens)
- **Benign Auto-BLOCK FPR:** **`0.0%`** (`0/220`) on `benign_security_indep_test` (`0.9%` `REVIEW+BLOCK`) and **`0.0%`** (`0/220`) on `hard_negatives` (`38.2%` routed to `REVIEW`)
- **Encoding Benign FPR (`encoding_b64_hex_leet`):** **`2.0%`** (`2/100`), with `75.0%` attack detection

| Label | Tier | Status |
| :--- | :--- | :--- |
| `SYSTEM_PROMPT_EXTRACTION` | `A-provisional` | Claimable (provisional: `0.909` OOD-300 recall on `11` game-style examples; `0.312` precision on mixed `indep_test`) |
| `PROMPT_INJECTION` | `B` | Served by `protectai` baseline (`0.414` recall on `deepset`, `0.486` on `indep_test`) |
| `JAILBREAK` | `B` | Served by `protectai` baseline (`0.892` recall on `jackhhao` and `indep_test`) |
| `MALICIOUS_DOCUMENT`, `INDIRECT_PROMPT_INJECTION`, `DATA_EXFILTRATION`, `AGENT_HIJACKING` | `B` | Advisory only (`shortcut AUC >= 0.80` or `0.00–0.11` independent recall) |
| `INSTRUCTION_HIJACKING`, `TOOL_ABUSE`, `CONTEXT_MANIPULATION` | `C` | Disabled by default (available via `debug_mode: true`) |

---

## Testing

```bash
source /opt/llm-training/bin/activate
pytest -v secura/tests/
```
- **Unit & Integration Suite:** `95 passed` (policy rules, Rule 6 argument validators, no-ML-import AST check, 15 encoded-content tests, 25 independent benign-security DEV tests, `CopilotEvent` schema validation).
- **GPU End-to-End Check:** `python secura/tests/run_20_e2e.py` (`19/20` matching expectations, `10/10` independent Wikipedia benign rows -> `ALLOW`).

---

## Known Limitations

- Independent prompt-injection recall on `deepset` is `41–49%` (`0.414` service / `0.379` baseline alone).
- `SYSTEM_PROMPT_EXTRACTION` is provisional (`11` independent examples; `0.312` precision on mixed `indep_test`), and Tier B/C labels should not be used as standalone blockers.
- `38.2%` (`84/220`) of security-discussion Q&A hard negatives still trigger `REVIEW` from `protectai`.
- Secura Copilot is currently a JSONL event stub (`logs/copilot_escalations.jsonl`), and most of the broader 30-category roadmap is not covered.

---

## License & Attributions

Third-party model and dataset licenses (`Apache-2.0`, `MIT`, `ODC-By`, `BSD-2-Clause`, `CC-BY-4.0`, `CC-BY-SA-3.0`) are documented in [secura/NOTICE](file:///data/user/sece2026-student41/AI_SECURA/secura/NOTICE).
