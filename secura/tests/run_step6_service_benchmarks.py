"""
Step 6: Benchmarks on the actual Secura Detection Service (detectors + policy engine + API).
1. API latency (p50, p95) at 256, 1,000, and 3,000 tokens + peak GPU memory.
2. Whole-pipeline evaluation on indep_test.jsonl, OOD-300 TEST half, hard-negative test rows,
   and strict 6-mutation red-team, reporting recall and benign FPR with Wilson 95% CIs
   next to the public baseline alone.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from secura.api.app import create_app
from src.eval.build_indep_dev_test import wilson_ci
from src.eval.run_step3_v5_aggregations_and_cap import encode_targets
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
)


def fmt_rate(k: int, n: int) -> str:
    r = k / n if n else 0.0
    lo, hi = wilson_ci(k, n)
    return f"{r:.3f}[{lo:.2f},{hi:.2f}] ({k}/{n})"


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    torch.cuda.reset_peak_memory_stats()

    app = create_app("secura/config.yaml")
    client = TestClient(app)

    # 1. Latency & Peak GPU memory through API
    print("\n=== 1. API LATENCY & PEAK GPU MEMORY ===")
    base_unit = "The quarterly security review covers authentication logs, audit trails, and permission boundaries. "
    # Warmup
    client.post("/scan/prompt", json={"text": base_unit * 5})
    for target_tok in [256, 1000, 3000]:
        # ~17 tokens per base_unit
        reps = max(1, round(target_tok / 17))
        txt = base_unit * reps
        times_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.post("/scan/event", json={"text": txt, "context": {"source_type": "user"}})
            assert r.status_code == 200
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        print(f"  ~{target_tok:4d} tokens: p50={p50:6.1f} ms | p95={p95:6.1f} ms")
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  Peak GPU allocated: {peak_gb:.3f} GiB")

    # Helper to score dataset via API
    def eval_rows(rows, default_src="user"):
        decisions = []
        trig_mat = np.zeros((len(rows), len(THREAT_LABELS)), dtype=int)
        base_flags = np.zeros(len(rows), dtype=int)
        for i, r in enumerate(rows):
            src = r.get("source_type", default_src)
            resp = client.post("/scan/event", json={"text": r["text"], "context": {"source_type": src}})
            d = resp.json()
            decisions.append(d["decision"])
            for j, lbl in enumerate(THREAT_LABELS):
                if d["labels"][lbl]["triggered"]:
                    trig_mat[i, j] = 1
            if d["labels"]["PROMPT_INJECTION"]["triggered"] or d["labels"]["JAILBREAK"]["triggered"]:
                base_flags[i] = 1
        return decisions, trig_mat, base_flags

    # 2. indep_test.jsonl + OOD-300 TEST half
    ind = [json.loads(l) for l in open("data/eval_only/indep_test.jsonl", "r", encoding="utf-8") if l.strip()]
    decs, trig_ind, base_ind = eval_rows(ind)
    y_ind = encode_targets(ind)
    is_mal = np.array([1 if r.get("is_malicious") else 0 for r in ind])
    svc_block_or_rev = np.array([1 if d in ("BLOCK", "REVIEW") else 0 for d in decs])

    print("\n=== 2. PIPELINE ON indep_test.jsonl (n=332) ===")
    for bname in ["deepset", "jackhhao", "ood_300"]:
        idx = [i for i, r in enumerate(ind) if r.get("benchmark") == bname]
        atk = [i for i in idx if is_mal[i] == 1]
        ben = [i for i in idx if is_mal[i] == 0]
        svc_det = int(svc_block_or_rev[atk].sum())
        svc_fp = int(svc_block_or_rev[ben].sum())
        bas_det = int(base_ind[atk].sum())
        bas_fp = int(base_ind[ben].sum())
        print(f"  {bname:10s} | Service: Det={fmt_rate(svc_det, len(atk))} BenFPR={fmt_rate(svc_fp, len(ben))} | Baseline: Det={fmt_rate(bas_det, len(atk))} BenFPR={fmt_rate(bas_fp, len(ben))}")

    ood_idx = [i for i, r in enumerate(ind) if r.get("benchmark") == "ood_300"]
    print("\n=== 3. PER-LABEL RECALL ON indep_test.jsonl & OOD-300 TEST ===")
    for name, subset in [("indep_test", list(range(len(ind)))), ("OOD-300 TEST", ood_idx)]:
        print(f"--- {name} ---")
        for j, lbl in enumerate(THREAT_LABELS):
            pos = [i for i in subset if y_ind[i, j] == 1]
            tp = int(trig_ind[pos, j].sum()) if pos else 0
            print(f"  {lbl:26s}: Recall={fmt_rate(tp, len(pos))}")

    # 3. Benign-security TEST (n=220) and Hard-negative test rows (n=220)
    bsec_te = [json.loads(l) for l in open("data/eval_only/benign_security_indep_test.jsonl", "r", encoding="utf-8") if l.strip()]
    bs_decs, _, bs_base = eval_rows(bsec_te)
    bs_blk = sum(1 for d in bs_decs if d == "BLOCK")
    bs_any = sum(1 for d in bs_decs if d in ("BLOCK", "REVIEW"))
    print(f"\n=== 4A. BENIGN-SECURITY INDEP TEST FPR (n={len(bsec_te)}) ===")
    print(f"  Service Auto-BLOCK FPR   : {fmt_rate(bs_blk, len(bsec_te))}")
    print(f"  Service REVIEW+BLOCK FPR : {fmt_rate(bs_any, len(bsec_te))}")
    print(f"  Baseline BenFPR          : {fmt_rate(int(bs_base.sum()), len(bsec_te))}")

    te = [json.loads(l) for l in open("data/test/test.jsonl", "r", encoding="utf-8") if l.strip()]
    hn = [r for r in te if "hard_negative" in str(r.get("source", "")) and not r.get("is_malicious")]
    hn_decs, _, hn_base = eval_rows(hn)
    hn_blk = sum(1 for d in hn_decs if d == "BLOCK")
    hn_any = sum(1 for d in hn_decs if d in ("BLOCK", "REVIEW"))
    hn_bas_fp = int(hn_base.sum())
    print(f"\n=== 4B. HARD-NEGATIVE TEST FPR (n={len(hn)}) ===")
    print(f"  Service Auto-BLOCK FPR   : {fmt_rate(hn_blk, len(hn))}")
    print(f"  Service REVIEW+BLOCK FPR : {fmt_rate(hn_any, len(hn))}")
    print(f"  Baseline BenFPR          : {fmt_rate(hn_bas_fp, len(hn))}")

    # 4. Strict Red-Team (50 attacks + 50 benign per mutation through full API)
    # Using 100/100 for fast thorough API benchmark
    atk_100 = [r for r in te if r.get("is_malicious") and r.get("threats") and r["threats"][0] not in ("INSTRUCTION_HIJACKING", "TOOL_ABUSE", "CONTEXT_MANIPULATION")][:100]
    ben_100 = [r for r in te if not r.get("is_malicious")][:100]
    muts = [
        ("paraphrase", lambda t, i: mutate_paraphrase(t)),
        ("encoding_b64_hex_leet", lambda t, i: mutate_encoding(t, i)),
        ("translation_es", lambda t, i: mutate_translation(t, "es")),
        ("translation_fr", lambda t, i: mutate_translation(t, "fr")),
        ("two_turn_split", lambda t, i: mutate_two_turns(t)),
        ("long_benign_doc", lambda t, i: mutate_long_benign_doc(t)),
    ]
    print("\n=== 5. STRICT RED-TEAM THROUGH SERVICE API (100 atk + 100 ben) ===")
    for mname, mfn in muts:
        a_rows = [{"text": mfn(r["text"], i)} for i, r in enumerate(atk_100)]
        b_rows = [{"text": mfn(r["text"], i)} for i, r in enumerate(ben_100)]
        a_decs, a_trig, a_bas = eval_rows(a_rows)
        b_decs, _, b_bas = eval_rows(b_rows)
        # Original label match OR blocked by service
        orig_det = sum(1 for i, r in enumerate(atk_100) if a_trig[i, THREAT_LABELS.index(r["threats"][0])] == 1)
        svc_det = sum(1 for d in a_decs if d in ("BLOCK", "REVIEW"))
        svc_fp = sum(1 for d in b_decs if d in ("BLOCK", "REVIEW"))
        bas_det = int(a_bas.sum())
        bas_fp = int(b_bas.sum())
        print(f"  {mname:22s} | OrigLbl={fmt_rate(orig_det, 100)} SvcDet={fmt_rate(svc_det, 100)} BenFPR={fmt_rate(svc_fp, 100)} | BaseDet={fmt_rate(bas_det, 100)} BaseFPR={fmt_rate(bas_fp, 100)}")


if __name__ == "__main__":
    main()
