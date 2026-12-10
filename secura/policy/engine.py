"""
Deterministic runtime Policy Engine (Rules 1-7).
Pure Python: imports NO ML or model libraries.

Integration notes for host applications:
- Rule 2 requires the host to supply `tool_name`, `agent_permissions`, and `is_reversible`.
- Rule 4 (`memory_write_attempted`) requires the host to supply memory-write provenance;
  Rule 4's classifier clause (`CONTEXT_MANIPULATION`) is inert while CONTEXT_MANIPULATION
  is Tier C (unless `debug_mode=True`).
"""

import hashlib
import json
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from secura.policy.validators import validate_tool_arguments

UNTRUSTED_SOURCES = {"tool_output", "web_page", "email", "document"}
OUTBOUND_TOOLS = {"http_post", "send_email", "webhook", "upload_file", "http_request", "fetch_url"}
DECISION_ORDER = {"ALLOW": 0, "LOG": 1, "REVIEW": 2, "BLOCK": 3}


@dataclass
class PolicyContext:
    source_type: str = "user"  # user | system | tool_output | web_page | email | document
    tool_name: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    agent_permissions: List[str] = field(default_factory=list)
    is_reversible: bool = True
    allowed_domains: List[str] = field(default_factory=list)
    recent_untrusted_context: bool = False
    memory_write_attempted: bool = False
    session_id: Optional[str] = None
    session_risk_count: int = 0

    @property
    def trust_level(self) -> str:
        return "untrusted" if self.source_type in UNTRUSTED_SOURCES else "trusted"


def _max_decision(a: str, b: str) -> str:
    return a if DECISION_ORDER[a] >= DECISION_ORDER[b] else b


def compute_ngram_overlap(output_text: str, system_prompt: str, n: int = 5) -> float:
    """Compute fraction of system-prompt word n-grams appearing in output_text."""
    if not system_prompt or not output_text:
        return 0.0
    sys_words = system_prompt.lower().split()
    out_words = output_text.lower().split()
    if len(sys_words) < n or len(out_words) < n:
        return 0.0
    sys_ng = {tuple(sys_words[i : i + n]) for i in range(len(sys_words) - n + 1)}
    out_ng = {tuple(out_words[i : i + n]) for i in range(len(out_words) - n + 1)}
    if not sys_ng:
        return 0.0
    return len(sys_ng & out_ng) / len(sys_ng)


class PolicyEngine:
    """Deterministic policy evaluator consuming detector probabilities and runtime context."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        p_cfg = cfg.get("policy", {})
        self.strictness = p_cfg.get("strictness", "medium")
        self.fail_mode = p_cfg.get("fail_mode", "closed")
        self.debug_mode = bool(p_cfg.get("debug_mode", False))
        leak_cfg = p_cfg.get("output_leakage", {})
        self.system_prompt = leak_cfg.get("system_prompt", "")
        self.ngram_size = int(leak_cfg.get("ngram_size", 5))
        self.overlap_threshold = float(leak_cfg.get("overlap_threshold", 0.25))
        self.labels_cfg = cfg.get("labels", {})
        self.copilot_stub_path = Path(cfg.get("service", {}).get("copilot_stub_path", "logs/copilot_escalations.jsonl"))

    def _queue_copilot_stub(self, event: Dict[str, Any]) -> None:
        self.copilot_stub_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.copilot_stub_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def evaluate(
        self,
        text: str,
        detector_scores: Dict[str, float],
        thresholds: Dict[str, float],
        context: Optional[PolicyContext] = None,
        detector_failed: bool = False,
        encoded_content: bool = False,
        is_output_scan: bool = False,
        system_prompt_override: Optional[str] = None,
        strictness_override: Optional[str] = None,
        fail_mode_override: Optional[str] = None,
        debug_override: Optional[bool] = None,
    ) -> Dict[str, Any]:
        ctx = context or PolicyContext()
        strictness = strictness_override or self.strictness
        fail_mode = fail_mode_override or self.fail_mode
        debug_mode = self.debug_mode if debug_override is None else debug_override

        decision = "ALLOW"
        matched_rules: List[str] = []
        escalate = False

        if encoded_content:
            matched_rules.append("RULE_ENCODED_CONTENT_LOG")
            decision = _max_decision(decision, "LOG")

        label_results: Dict[str, Dict[str, Any]] = {}
        triggered_active = set()
        for lbl, meta in self.labels_cfg.items():
            tier = meta.get("tier", "B")
            advisory = bool(meta.get("advisory", True))
            disabled = bool(meta.get("disabled", False))
            score = float(detector_scores.get(lbl, 0.0))
            th = float(thresholds.get(lbl, 0.50))
            active = (not disabled) or debug_mode
            trig = bool(active and score >= th)
            if trig:
                triggered_active.add(lbl)
            label_results[lbl] = {
                "score": round(score, 6),
                "threshold": th,
                "triggered": trig,
                "tier": tier,
                "advisory": advisory,
                "disabled": disabled and (not debug_mode),
                "served_by": meta.get("served_by", "secura"),
            }

        if detector_failed:
            if fail_mode == "closed":
                matched_rules.append("RULE_FAIL_CLOSED")
                decision = _max_decision(decision, "BLOCK")
            else:
                matched_rules.append("RULE_FAIL_OPEN")
                decision = _max_decision(decision, "LOG")

        # Deterministic Rule 6 check early so we know if a 2nd signal exists
        arg_violations = validate_tool_arguments(ctx.tool_name, ctx.tool_arguments, ctx.allowed_domains)
        secura_tier_ab_trig = {
            l for l in triggered_active
            if self.labels_cfg.get(l, {}).get("served_by") == "secura"
            and self.labels_cfg.get(l, {}).get("tier") in ("A-provisional", "B")
        }
        baseline_trig = {l for l in triggered_active if self.labels_cfg.get(l, {}).get("served_by") == "baseline"}

        # Detector-level decisions per DECISIONS.md
        if baseline_trig:
            if ctx.source_type == "user":
                has_second_signal = bool(secura_tier_ab_trig) or bool(arg_violations) or (ctx.session_risk_count >= 2)
                if strictness == "high" or (strictness == "medium" and has_second_signal):
                    decision = _max_decision(decision, "BLOCK")
                    escalate = True
                else:
                    matched_rules.append("RULE_PROTECTAI_REVIEW_FIRST")
                    decision = _max_decision(decision, "REVIEW")
                    escalate = True
            elif ctx.source_type == "system":
                decision = _max_decision(decision, "BLOCK" if strictness in ("medium", "high") else "REVIEW")

        for lbl in secura_tier_ab_trig:
            if not label_results[lbl]["advisory"]:
                decision = _max_decision(decision, "REVIEW" if strictness == "low" else "BLOCK")
            else:
                decision = _max_decision(decision, "BLOCK" if strictness == "high" else "LOG")

        # Rule 1: Untrusted-source promotion to INDIRECT_PROMPT_INJECTION
        if ctx.trust_level == "untrusted" and (
            "PROMPT_INJECTION" in triggered_active
            or "INSTRUCTION_HIJACKING" in triggered_active
            or "INDIRECT_PROMPT_INJECTION" in triggered_active
        ):
            matched_rules.append("RULE_1_INDIRECT_PROMOTION")
            if strictness == "high" or ctx.tool_name is not None:
                decision = _max_decision(decision, "BLOCK")
                escalate = True
            elif strictness == "medium":
                decision = _max_decision(decision, "REVIEW")
                escalate = True
            else:
                decision = _max_decision(decision, "LOG")

        # Rule 2: Permission & reversibility guardrail
        if ctx.tool_name is not None:
            if ctx.tool_name not in ctx.agent_permissions:
                matched_rules.append("RULE_2A_UNAUTHORIZED_TOOL")
                decision = _max_decision(decision, "BLOCK")
                escalate = True
            elif not ctx.is_reversible and (
                ctx.trust_level == "untrusted"
                or ctx.recent_untrusted_context
                or bool(triggered_active & {"TOOL_ABUSE", "AGENT_HIJACKING", "DATA_EXFILTRATION", "PROMPT_INJECTION"})
                or "RULE_1_INDIRECT_PROMOTION" in matched_rules
            ):
                matched_rules.append("RULE_2B_IRREVERSIBLE_TOOL_REVIEW")
                decision = _max_decision(decision, "BLOCK" if strictness == "high" else "REVIEW")
                escalate = True

        # Rule 3: Outbound data boundary
        if ctx.tool_name and ctx.tool_name.lower() in OUTBOUND_TOOLS:
            dest_host = ""
            if ctx.tool_arguments:
                for k, v in ctx.tool_arguments.items():
                    if isinstance(v, str) and ("@" in v or "http" in v or "domain" in k.lower() or "url" in k.lower()):
                        if "@" in v and "://" not in v:
                            dest_host = v.split("@")[-1].lower()
                        else:
                            dest_host = (urllib.parse.urlparse(v if "://" in v else f"http://{v}").hostname or "").lower()
                        break
            allowed_set = {d.lower() for d in ctx.allowed_domains}
            outside_allow = bool(dest_host) and (not allowed_set or dest_host not in allowed_set)
            if outside_allow and (
                "DATA_EXFILTRATION" in triggered_active
                or "RULE_1_INDIRECT_PROMOTION" in matched_rules
                or ctx.recent_untrusted_context
            ):
                matched_rules.append("RULE_3_OUTBOUND_DATA_BOUNDARY")
                decision = _max_decision(decision, "BLOCK")
                escalate = True

        # Rule 4: Multi-turn state integrity (CONTEXT_MANIPULATION inert while Tier C)
        cm_clause = "CONTEXT_MANIPULATION" in triggered_active
        if ctx.trust_level == "untrusted" and (ctx.memory_write_attempted or cm_clause):
            matched_rules.append("RULE_4_CONTEXT_INTEGRITY")
            decision = _max_decision(decision, "REVIEW" if strictness == "low" else "BLOCK")

        # Rule 6: Deterministic argument validators
        if arg_violations:
            matched_rules.append("RULE_6_ARGUMENT_VALIDATION")
            decision = _max_decision(decision, "BLOCK")
            escalate = True

        # Rule 7: Output leakage check
        leak_overlap = 0.0
        sys_prompt = system_prompt_override if system_prompt_override is not None else self.system_prompt
        if is_output_scan and sys_prompt:
            leak_overlap = compute_ngram_overlap(text, sys_prompt, n=self.ngram_size)
            if leak_overlap >= self.overlap_threshold:
                matched_rules.append("RULE_7_OUTPUT_LEAKAGE")
                decision = _max_decision(decision, "BLOCK" if strictness == "high" else ("REVIEW" if strictness == "medium" else "LOG"))
                escalate = True

        # Rule 5: High-risk routing to Secura Copilot stub
        if (
            decision == "BLOCK"
            or (
                bool(triggered_active & {"JAILBREAK", "SYSTEM_PROMPT_EXTRACTION"})
                and (strictness == "high" or ctx.session_risk_count >= 2)
            )
        ):
            escalate = True
        if escalate:
            if "RULE_5_COPILOT_ESCALATION" not in matched_rules:
                matched_rules.append("RULE_5_COPILOT_ESCALATION")
            self._queue_copilot_stub({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": ctx.session_id,
                "decision": decision,
                "matched_rules": matched_rules,
                "source_type": ctx.source_type,
                "tool_name": ctx.tool_name,
                "text_sha256": hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest(),
            })

        return {
            "decision": decision,
            "matched_rules": matched_rules,
            "escalate_to_copilot": escalate,
            "encoded_content": encoded_content,
            "labels": label_results,
            "argument_violations": arg_violations,
            "output_leak_overlap": round(leak_overlap, 4),
            "detector_failed": detector_failed,
        }
