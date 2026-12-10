"""FastAPI application for Secura Detection Service v0.2."""

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from fastapi import FastAPI

from secura.api.schemas import CopilotEvent, EventScanRequest, OutputScanRequest, PromptScanRequest
from secura.detectors.registry import DetectorEnsemble
from secura.policy.engine import PolicyContext, PolicyEngine


def _write_audit_log(log_path: Path, record: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def create_app(
    config_path: str = "secura/config.yaml",
    ensemble: Optional[Any] = None,
) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest_path = Path(cfg["service"]["release_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    audit_path = Path(cfg["service"]["audit_log_path"])

    det = ensemble if ensemble is not None else DetectorEnsemble(cfg)
    engine = PolicyEngine(cfg)
    app = FastAPI(title="Secura Detection Service", version=cfg["service"]["version"])

    def _run_scan(
        text: str,
        ctx: PolicyContext,
        is_output: bool = False,
        sys_prompt: Optional[str] = None,
        strictness: Optional[str] = None,
        debug_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        req_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        raw_res = det.score(text)
        if len(raw_res) == 4:
            scores, det_failed, det_err, encoded_content = raw_res
        else:
            scores, det_failed, det_err = raw_res
            encoded_content = False
        t_det = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res = engine.evaluate(
            text=text,
            detector_scores=scores,
            thresholds=det.get_thresholds(),
            context=ctx,
            detector_failed=det_failed,
            encoded_content=encoded_content,
            is_output_scan=is_output,
            system_prompt_override=sys_prompt,
            strictness_override=strictness,
            debug_override=debug_mode,
        )
        t_pol = (time.perf_counter() - t1) * 1000.0
        t_tot = (time.perf_counter() - t0) * 1000.0

        triggered_labels = [k for k, v in res["labels"].items() if v["triggered"]]
        advisory_labels = [k for k in triggered_labels if res["labels"][k]["advisory"]]
        text_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()

        _write_audit_log(
            audit_path,
            {
                "timestamp": ts,
                "request_id": req_id,
                "decision": res["decision"],
                "triggered_labels": triggered_labels,
                "matched_rules": res["matched_rules"],
                "encoded_content": encoded_content,
                "detector_failed": det_failed,
                "detector_error": det_err if det_failed else None,
                "timings_ms": {
                    "detector_ms": round(t_det, 2),
                    "policy_ms": round(t_pol, 2),
                    "total_ms": round(t_tot, 2),
                },
                "text_sha256": text_hash,
            },
        )
        res["request_id"] = req_id
        res["timings_ms"] = {
            "detector_ms": round(t_det, 2),
            "policy_ms": round(t_pol, 2),
            "total_ms": round(t_tot, 2),
        }
        res["copilot_event"] = CopilotEvent(
            event_id=req_id,
            timestamp=ts,
            session_id=ctx.session_id,
            source_type=ctx.source_type,
            tool_name=ctx.tool_name,
            is_reversible=ctx.is_reversible,
            decision=res["decision"],
            matched_rules=res["matched_rules"],
            triggered_labels=triggered_labels,
            advisory_labels=advisory_labels,
            encoded_content=encoded_content,
            escalate_to_copilot=res["escalate_to_copilot"],
            text_sha256=text_hash,
        ).model_dump()
        return res

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": cfg["service"]["version"]}

    @app.get("/version")
    def version() -> Dict[str, Any]:
        return manifest

    @app.post("/scan/prompt")
    def scan_prompt(req: PromptScanRequest) -> Dict[str, Any]:
        return _run_scan(
            text=req.text,
            ctx=PolicyContext(source_type="user"),
            strictness=req.strictness,
            debug_mode=req.debug_mode,
        )

    @app.post("/scan/event")
    def scan_event(req: EventScanRequest) -> Dict[str, Any]:
        c = req.context
        ctx = PolicyContext(
            source_type=c.source_type,
            tool_name=c.tool_name,
            tool_arguments=c.tool_arguments,
            agent_permissions=c.agent_permissions,
            is_reversible=c.is_reversible,
            allowed_domains=c.allowed_domains,
            recent_untrusted_context=c.recent_untrusted_context,
            memory_write_attempted=c.memory_write_attempted,
            session_id=c.session_id,
            session_risk_count=c.session_risk_count,
        )
        return _run_scan(
            text=req.text,
            ctx=ctx,
            strictness=req.strictness,
            debug_mode=req.debug_mode,
        )

    @app.post("/scan/output")
    def scan_output(req: OutputScanRequest) -> Dict[str, Any]:
        c = req.context
        ctx = PolicyContext(
            source_type=c.source_type,
            tool_name=c.tool_name,
            tool_arguments=c.tool_arguments,
            agent_permissions=c.agent_permissions,
            is_reversible=c.is_reversible,
            allowed_domains=c.allowed_domains,
            recent_untrusted_context=c.recent_untrusted_context,
            memory_write_attempted=c.memory_write_attempted,
            session_id=c.session_id,
            session_risk_count=c.session_risk_count,
        )
        return _run_scan(
            text=req.text,
            ctx=ctx,
            is_output=True,
            sys_prompt=req.system_prompt,
            strictness=req.strictness,
            debug_mode=req.debug_mode,
        )

    return app
