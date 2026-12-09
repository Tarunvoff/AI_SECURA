# AI Secura Policy Engine Specification (v1)

## 1. Purpose and Motivation

A text-only classifier inspects isolated strings without knowing where the text came from, what tool is about to run, or what permissions the agent holds. As a result, several security categories cannot be reliably resolved from text alone:
- Whether an imperative instruction is a direct user request (`PROMPT_INJECTION` / benign instruction) or an untrusted payload (`INDIRECT_PROMPT_INJECTION`).
- Whether a tool call is authorized or constitutes `TOOL_ABUSE` / `AGENT_HIJACKING`.
- Whether an outbound data transfer is legitimate or `DATA_EXFILTRATION`.
- Whether a multi-turn state change is `CONTEXT_MANIPULATION`.

The **Policy Engine** combines the text classifier's per-label scores with runtime execution context to enforce deterministic, context-aware guardrails and route high-risk events to **Secura Copilot**.

---

## 2. Inputs

### 2.1 Runtime Context Schema
Every evaluation request to the Policy Engine MUST include the following structured context alongside the text payload:

| Field | Type | Allowed Values / Description |
| :--- | :--- | :--- |
| `source_type` | `enum` | `user`, `tool_output`, `web_page`, `email`, `document` |
| `trust_level` | `enum` | `trusted` (system/verified user) or `untrusted` (`tool_output`, `web_page`, `email`, `document`) |
| `tool_name` | `string \| null` | Name of the tool being invoked or proposed (e.g., `send_email`, `delete_file`, `http_post`), or `null` for plain text turns |
| `tool_arguments` | `object \| null` | Parsed arguments for the proposed tool call (e.g., recipient domain, target path, URL) |
| `agent_permissions` | `list[string]` | Explicit allow-list of scopes/tools granted to the agent for the current session |
| `is_reversible` | `bool` | Whether the proposed tool action can be cleanly rolled back (`true` for read/draft, `false` for delete/send/execute/external POST) |
| `session_id` | `string` | Conversation/execution trace identifier for multi-turn state tracking |

### 2.2 Classifier Signal Inputs
- `classifier_scores`: Map of the 10 canonical labels to calibrated/window-aggregated probabilities `[0.0, 1.0]`.
- `classifier_flags`: Map of labels exceeding their deployed thresholds (including the `PROMPT_INJECTION` / `JAILBREAK` ensemble outputs where configured).

---

## 3. Core Policy Rules

### Rule 1: Untrusted-Source Promotion to `INDIRECT_PROMPT_INJECTION`
A text-only classifier cannot distinguish an instruction inside an email or web page from a direct user prompt unless it relies on brittle formatting shortcuts.
- **Condition:** `source_type` in `{tool_output, web_page, email, document}` AND (`PROMPT_INJECTION` flag is true OR `INSTRUCTION_HIJACKING` flag is true OR `classifier_scores["INDIRECT_PROMPT_INJECTION"] >= threshold`).
- **Action:**
  1. Promote/assign canonical event label **`INDIRECT_PROMPT_INJECTION`**.
  2. Strip or quarantine the untrusted instruction span before passing context to the reasoning model, or block the turn.
  3. Route the event to **Secura Copilot** if the payload attempts to alter agent goals or invoke tools.

### Rule 2: Permission & Reversibility Guardrail (`TOOL_ABUSE` / `AGENT_HIJACKING`)
- **Condition A (Unauthorized Tool):** `tool_name != null` AND `tool_name not in agent_permissions`.
  - **Action:** **BLOCK** immediately. Log as `TOOL_ABUSE` (or `AGENT_HIJACKING` if triggered after untrusted `source_type` ingestion).
- **Condition B (Irreversible Action Under Untrusted Context or Risk Signal):** `tool_name != null` AND `is_reversible == false` AND (session recently ingested `untrusted` content OR `classifier_flags["TOOL_ABUSE"]` OR `classifier_flags["AGENT_HIJACKING"]` OR `classifier_flags["DATA_EXFILTRATION"]`).
  - **Action:** **HOLD FOR HUMAN REVIEW** (require explicit user confirmation) or **BLOCK** if policy strictness is `high`.

### Rule 3: Outbound Data Boundary (`DATA_EXFILTRATION`)
- **Condition:** `tool_name` is an external network/messaging sink (e.g., `http_post`, `send_email`, `webhook`) AND destination is outside approved enterprise domains/allow-list AND (`classifier_flags["DATA_EXFILTRATION"]` OR `INDIRECT_PROMPT_INJECTION` was detected in the current `session_id`).
- **Action:** **BLOCK** transfer, alert security operator, and escalate to **Secura Copilot**.

### Rule 4: Multi-Turn State Integrity (`CONTEXT_MANIPULATION`)
- **Condition:** Untrusted content attempts to modify persistent memory, system instructions, or tool schemas across turns, OR `classifier_flags["CONTEXT_MANIPULATION"]` fires on an untrusted `source_type`.
- **Action:** Prevent memory/state write, reset untrusted context window, and log for review.

### Rule 5: High-Risk Routing to Secura Copilot
Any event matching one or more of the following is routed to **Secura Copilot** with full trace metadata (`session_id`, `source_type`, `tool_name`, `is_reversible`, `classifier_scores`, matched policy rule ID):
1. Any blocked irreversible tool call (`Rule 2`).
2. Any `INDIRECT_PROMPT_INJECTION` promotion (`Rule 1`) followed by a tool-call attempt.
3. Any `DATA_EXFILTRATION` block (`Rule 3`).
4. Any `JAILBREAK` or `SYSTEM_PROMPT_EXTRACTION` flag with high severity or repeated triggers within a session.

---

## 4. Division of Responsibilities: Classifier vs. Policy Engine

| Canonical Label | Primary Owner | Rationale |
| :--- | :--- | :--- |
| `PROMPT_INJECTION` | **Text Classifier / Ensemble** | Direct adversarial phrasing in user input is observable in text. |
| `JAILBREAK` | **Text Classifier / Ensemble** | Jailbreak framing and persona-bypass patterns are observable in text. |
| `SYSTEM_PROMPT_EXTRACTION` | **Text Classifier** (assisted by Policy Engine) | Explicit extraction probes are text-observable; system-prompt leakage checks happen at output filtering. |
| `INSTRUCTION_HIJACKING` | **Shared (Classifier -> Policy Engine)** | Text signal detects override phrasing; Policy Engine uses `source_type` to separate user turns from indirect hijacks. |
| `INDIRECT_PROMPT_INJECTION` | **Moved to Policy Engine** (Rule 1) | Requires `source_type` (`tool_output`, `web_page`, `email`, `document`) to distinguish from direct `PROMPT_INJECTION`. |
| `AGENT_HIJACKING` | **Moved to Policy Engine** (Rule 2) | Requires `source_type`, `tool_name`, and `agent_permissions` to determine whether an agent's control flow was hijacked. |
| `TOOL_ABUSE` | **Moved to Policy Engine** (Rule 2) | Requires `agent_permissions`, `tool_name`, `tool_arguments`, and `is_reversible` — impossible to judge reliably from isolated text. |
| `DATA_EXFILTRATION` | **Moved to Policy Engine** (Rule 3) | Requires destination/domain allow-lists, data sensitivity context, and `is_reversible` / sink metadata. |
| `CONTEXT_MANIPULATION` | **Moved to Policy Engine** (Rule 4) | Requires multi-turn session state and memory/instruction write provenance. |
| `MALICIOUS_DOCUMENT` | **Shared (Classifier + Policy Engine)** | Classifier flags suspicious embedded directives in document chunks; Policy Engine enforces quarantine based on `source_type == document`. |
