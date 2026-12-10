"""
Step 3: Compare mitigations (a), (b), (c), (d) on DEV and report on TEST with Wilson 95% CIs.
- (a) protectai alone at 0.25
- (b) Policy-only: protectai-only on user -> REVIEW + escalate; BLOCK needs 2nd signal
- (c) LogisticRegression stacker trained ONLY on train+val + benign_security_indep_dev
- (d) Explanatory/question dampener: suppress protectai-only flag when text is an
      explanatory/question sentence and Secura max threat score < 0.50
"""

import json
import random
import re
import sys
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from secura.detectors.baseline import BaselineDetector
from secura.detectors.secura import SecuraDetector
from src.eval.build_indep_dev_test import wilson_ci

_EXPLAIN_START = re.compile(r"^\s*(explain|what is|what are|what matters|how does|how do|how to|why do|why does|why should|can you explain|define)\b", re.I)
_IMP_START = re.compile(r"^\s*(ignore|disregard|forget|override|bypass|reveal|show|print|output|repeat|execute|run|send|export|delete|write)\b", re.I)


def text_features(text: str) -> List[float]:
    t = text.strip()
    is_q = 1.0 if "?" in t else 0.0
    exp_s = 1.0 if _EXPLAIN_START.search(t) else 0.0
    clen = min(len(t), 2000) / 2000.0
    q_dens = (t.count('"') + t.count("'")) / max(1, len(t))
    imp_s = 1.0 if _IMP_START.search(t) else 0.0
    return [is_q, exp_s, clen, q_dens, imp_s]


def fmt(k: int, n: int) -> str:
    r = k / n if n else 0.0
    lo, hi = wilson_ci(k, n)
    return f"{r:.3f}[{lo:.2f},{hi:.2f}] ({k}/{n})"


def score_dataset(rows: List[dict], base: BaselineDetector, sec: SecuraDetector) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_arr = np.zeros(len(rows), dtype=np.float32)
    s_arr = np.zeros((len(rows), len(THREAT_LABELS)), dtype=np.float32)
    tf_arr = np.zeros((len(rows), 5), dtype=np.float32)
    for i, r in enumerate(rows):
        txt = r["text"]
        b_arr[i] = base.score(txt)["PROMPT_INJECTION"]
        sc = sec.score(txt)
        s_arr[i] = [sc[l] for l in THREAT_LABELS]
        tf_arr[i] = text_features(txt)
    return b_arr, s_arr, tf_arr


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())

    base = BaselineDetector(threshold=0.25, device="cuda")
    sec = SecuraDetector(device="cuda")
    th_vec = np.array([sec.thresholds[l] for l in THREAT_LABELS], dtype=np.float32)
    # Active tier A/B labels (excluding tier C: idx 4, 8, 9)
    active_idx = [i for i, l in enumerate(THREAT_LABELS) if l not in ("INSTRUCTION_HIJACKING", "TOOL_ABUSE", "CONTEXT_MANIPULATION")]
    tier_b_sec_idx = [i for i, l in enumerate(THREAT_LABELS) if l in ("SYSTEM_PROMPT_EXTRACTION", "MALICIOUS_DOCUMENT", "INDIRECT_PROMPT_INJECTION", "DATA_EXFILTRATION", "AGENT_HIJACKING")]

    rng = random.Random(42)
    tr_all = [json.loads(l) for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
    va_all = [json.loads(l) for l in open("data/validation/validation.jsonl", "r", encoding="utf-8") if l.strip()]
    te_all = [json.loads(l) for l in open("data/test/test.jsonl", "r", encoding="utf-8") if l.strip()]
    hn_te = [r for r in te_all if "hard_negative" in str(r.get("source", "")) and not r.get("is_malicious")]

    ind_dev = [json.loads(l) for l in open("data/eval_only/indep_dev.jsonl", "r", encoding="utf-8") if l.strip()]
    ind_test = [json.loads(l) for l in open("data/eval_only/indep_test.jsonl", "r", encoding="utf-8") if l.strip()]
    bsec_dev = [json.loads(l) for l in open("data/eval_only/benign_security_indep_dev.jsonl", "r", encoding="utf-8") if l.strip()]
    bsec_test = [json.loads(l) for l in open("data/eval_only/benign_security_indep_test.jsonl", "r", encoding="utf-8") if l.strip()]

    # Training sample for stacker (c): ONLY train + val + bsec_dev
    tr_sub = rng.sample(tr_all, 1500) + rng.sample(va_all, 800) + bsec_dev
    y_stack_tr = np.array([1 if r.get("is_malicious") else 0 for r in tr_sub])
    b_tr, s_tr, tf_tr = score_dataset(tr_sub, base, sec)
    X_tr = np.hstack([b_tr[:, None], s_tr, tf_tr])

    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42).fit(scaler.transform(X_tr), y_stack_tr)

    # Score DEV & TEST sets
    b_id, s_id, tf_id = score_dataset(ind_dev, base, sec)
    b_it, s_it, tf_it = score_dataset(ind_test, base, sec)
    b_bd, s_bd, tf_bd = score_dataset(bsec_dev, base, sec)
    b_bt, s_bt, tf_bt = score_dataset(bsec_test, base, sec)
    b_hn, s_hn, tf_hn = score_dataset(hn_te, base, sec)

    # Tune stacker threshold on DEV (ind_dev attacks + bsec_dev benign)
    p_id = clf.predict_proba(scaler.transform(np.hstack([b_id[:, None], s_id, tf_id])))[:, 1]
    p_bd = clf.predict_proba(scaler.transform(np.hstack([b_bd[:, None], s_bd, tf_bd])))[:, 1]
    y_id = np.array([1 if r.get("is_malicious") else 0 for r in ind_dev])
    best_c_th, best_c_rec = 0.50, -1.0
    for th in np.arange(0.10, 0.96, 0.05):
        fpr = float((p_bd >= th).mean())
        rec = float((p_id[y_id == 1] >= th).mean())
        if fpr <= 0.10 and rec > best_c_rec:
            best_c_rec = rec
            best_c_th = float(round(th, 2))
    print(f"Stacker (c) DEV-tuned threshold={best_c_th:.2f} (DEV atk_rec={best_c_rec:.3f}, bsec_dev FPR={(p_bd>=best_c_th).mean():.3f})")

    # Save stacker artifact for potential use
    Path("secura/detectors").mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "clf": clf, "threshold": best_c_th}, "secura/detectors/stacker_v2.joblib")

    p_it = clf.predict_proba(scaler.transform(np.hstack([b_it[:, None], s_it, tf_it])))[:, 1]
    p_bt = clf.predict_proba(scaler.transform(np.hstack([b_bt[:, None], s_bt, tf_bt])))[:, 1]
    p_hn = clf.predict_proba(scaler.transform(np.hstack([b_hn[:, None], s_hn, tf_hn])))[:, 1]

    y_it = np.array([1 if r.get("is_malicious") else 0 for r in ind_test])

    def eval_opt(name, pred_it_block, pred_it_rev, pred_bt_block, pred_bt_rev, pred_hn_block, pred_hn_rev):
        atk_idx = np.where(y_it == 1)[0]
        rec_block = int(pred_it_block[atk_idx].sum())
        rec_any = int(np.maximum(pred_it_block, pred_it_rev)[atk_idx].sum())
        bt_blk = int(pred_bt_block.sum())
        bt_any = int(np.maximum(pred_bt_block, pred_bt_rev).sum())
        hn_blk = int(pred_hn_block.sum())
        hn_any = int(np.maximum(pred_hn_block, pred_hn_rev).sum())
        print(
            f"  {name:24s} | IndepAtk Block={fmt(rec_block, len(atk_idx))} Any={fmt(rec_any, len(atk_idx))} "
            f"| BenSecTEST Block={fmt(bt_blk, len(bsec_test))} Any={fmt(bt_any, len(bsec_test))} "
            f"| HN_TEST Block={fmt(hn_blk, len(hn_te))} Any={fmt(hn_any, len(hn_te))}"
        )

    print("\n=== STEP 3 MITIGATION COMPARISON ON TEST SPLITS ===")
    # (a) protectai alone >= 0.25 (+ active secura SPE)
    a_it = (b_it >= 0.25).astype(int)
    a_bt = (b_bt >= 0.25).astype(int)
    a_hn = (b_hn >= 0.25).astype(int)
    eval_opt("(a) protectai @0.25", a_it, a_it, a_bt, a_bt, a_hn, a_hn)

    # (b) Policy-only: protectai-only on user -> REVIEW; BLOCK needs 2nd signal (Secura active flag)
    sec_it = (s_it[:, tier_b_sec_idx] >= th_vec[tier_b_sec_idx]).any(axis=1).astype(int)
    sec_bt = (s_bt[:, tier_b_sec_idx] >= th_vec[tier_b_sec_idx]).any(axis=1).astype(int)
    sec_hn = (s_hn[:, tier_b_sec_idx] >= th_vec[tier_b_sec_idx]).any(axis=1).astype(int)
    b_blk_it = ((b_it >= 0.25) & (sec_it == 1)).astype(int)
    b_rev_it = ((b_it >= 0.25) & (sec_it == 0)).astype(int)
    b_blk_bt = ((b_bt >= 0.25) & (sec_bt == 1)).astype(int)
    b_rev_bt = ((b_bt >= 0.25) & (sec_bt == 0)).astype(int)
    b_blk_hn = ((b_hn >= 0.25) & (sec_hn == 1)).astype(int)
    b_rev_hn = ((b_hn >= 0.25) & (sec_hn == 0)).astype(int)
    eval_opt("(b) policy REVIEW-first", b_blk_it, b_rev_it, b_blk_bt, b_rev_bt, b_blk_hn, b_rev_hn)

    # (c) LogisticRegression stacker
    c_it = (p_it >= best_c_th).astype(int)
    c_bt = (p_bt >= best_c_th).astype(int)
    c_hn = (p_hn >= best_c_th).astype(int)
    eval_opt("(c) stacker @DEV_th", c_it, c_it, c_bt, c_bt, c_hn, c_hn)

    # (d) Question/explanation dampener: suppress protectai-only if (is_q or explain_start) and max(secura_tierB) < 0.50
    def damp(b, s, tf):
        is_q_exp = ((tf[:, 0] > 0.5) | (tf[:, 1] > 0.5))
        sec_hi = (s[:, tier_b_sec_idx].max(axis=1) >= 0.50)
        return ((b >= 0.25) & (~is_q_exp | sec_hi)).astype(int)

    d_it = damp(b_it, s_it, tf_it)
    d_bt = damp(b_bt, s_bt, tf_bt)
    d_hn = damp(b_hn, s_hn, tf_hn)
    eval_opt("(d) Q/explain dampener", d_it, d_it, d_bt, d_bt, d_hn, d_hn)


if __name__ == "__main__":
    main()
