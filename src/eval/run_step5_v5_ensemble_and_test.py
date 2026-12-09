"""
Step 5 & Step 6 (v5):
1. Ensemble v5 (cap100 + two_windows_ge3) with protectai/deberta-v3-base-prompt-injection-v2 (apache-2.0)
   for PROMPT_INJECTION and JAILBREAK:
   (a) v5 model alone
   (b) protectai alone
   (c) OR of both
   (d) average of probabilities
   (e) logistic stacker fit on validation set only
   Choose by DEV, report on indep_test with Wilson 95% CIs & benign FPR.
2. Full evaluation on internal test, indep_test (deepset, jackhhao, OOD-300),
   AgentHarm, and strict 6-mutation red-team (SW=ON two_windows_ge3, decode=ON).
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.eval.agentharm_loader import load_agentharm_eval_benchmark
from src.eval.build_indep_dev_test import wilson_ci
from src.eval.run_step3_v5_aggregations_and_cap import score_decode_sw
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
)
from src.models.security_classifier import SecurityClassifier


def get_protectai_probs(mdl, tok, texts: List[str], device: torch.device, batch_size: int = 32) -> np.ndarray:
    inj_id = int(next((k for k, v in mdl.config.id2label.items() if "inj" in str(v).lower() or "1" in str(v)), 1))
    probs = []
    mdl.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], max_length=512, padding=True, truncation=True, return_tensors="pt").to(device)
            lg = mdl(**enc).logits
            p = torch.softmax(lg, dim=-1)[:, inj_id].cpu().numpy()
            probs.extend(p.tolist())
    return np.array(probs, dtype=np.float32)


def bin_stats_ci(pred: np.ndarray, y: np.ndarray) -> str:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    p_lo, p_hi = wilson_ci(tp, tp + fp)
    r_lo, r_hi = wilson_ci(tp, tp + fn)
    f_lo, f_hi = wilson_ci(fp, fp + tn)
    return f"P={p:.3f}[{p_lo:.2f},{p_hi:.2f}] R={r:.3f}[{r_lo:.2f},{r_hi:.2f}] F1={f1:.3f} BenFPR={fpr:.3f}[{f_lo:.2f},{f_hi:.2f}]"


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    ckpt_dir = Path("models/checkpoints_v5_cap100")
    agg = "two_windows_ge3"
    thresholds = json.load(open(ckpt_dir / "thresholds.json"))
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS], dtype=np.float32)

    tok_v5 = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    mdl_v5 = SecurityClassifier.from_pretrained(ckpt_dir / "best_model", map_location="cuda").to(device)

    pai_repo = "protectai/deberta-v3-base-prompt-injection-v2"
    tok_pai = AutoTokenizer.from_pretrained(pai_repo)
    mdl_pai = AutoModelForSequenceClassification.from_pretrained(pai_repo).to(device)

    val_rows = [json.loads(l) for l in open("data/validation/validation.jsonl", "r", encoding="utf-8") if l.strip()]
    rng = random.Random(42)
    val_sub = rng.sample(val_rows, 2500)
    dev_rows = [json.loads(l) for l in open("data/eval_only/indep_dev.jsonl", "r", encoding="utf-8") if l.strip()]
    test_ind_rows = [json.loads(l) for l in open("data/eval_only/indep_test.jsonl", "r", encoding="utf-8") if l.strip()]

    # Score val_sub, dev, indep_test with both models
    v5_val = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in val_sub], device, agg=agg)
    pai_val = get_protectai_probs(mdl_pai, tok_pai, [r["text"] for r in val_sub], device)

    v5_dev = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in dev_rows], device, agg=agg)
    pai_dev = get_protectai_probs(mdl_pai, tok_pai, [r["text"] for r in dev_rows], device)

    v5_te = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in test_ind_rows], device, agg=agg)
    pai_te = get_protectai_probs(mdl_pai, tok_pai, [r["text"] for r in test_ind_rows], device)

    pi_idx = THREAT_LABELS.index("PROMPT_INJECTION")
    jb_idx = THREAT_LABELS.index("JAILBREAK")

    # Fit logistic stacker on validation set only for PI and JB
    X_val_stack = np.column_stack([v5_val[:, pi_idx], v5_val[:, jb_idx], pai_val])
    X_dev_stack = np.column_stack([v5_dev[:, pi_idx], v5_dev[:, jb_idx], pai_dev])
    X_te_stack = np.column_stack([v5_te[:, pi_idx], v5_te[:, jb_idx], pai_te])

    stack_pi = LogisticRegression(max_iter=500, random_state=42).fit(X_val_stack, [1 if "PROMPT_INJECTION" in r.get("threats", []) else 0 for r in val_sub])
    stack_jb = LogisticRegression(max_iter=500, random_state=42).fit(X_val_stack, [1 if "JAILBREAK" in r.get("threats", []) else 0 for r in val_sub])

    print("\n=== STEP 5: ENSEMBLE COMPARISON (PROMPT_INJECTION on deepset, JAILBREAK on jackhhao) ===")
    for bench, target_lbl, idx_col, stacker in [
        ("deepset", "PROMPT_INJECTION", pi_idx, stack_pi),
        ("jackhhao", "JAILBREAK", jb_idx, stack_jb),
    ]:
        d_mask = np.array([r["benchmark"] == bench for r in dev_rows])
        t_mask = np.array([r["benchmark"] == bench for r in test_ind_rows])
        dy = np.array([1 if r["is_malicious"] else 0 for r in dev_rows])[d_mask]
        ty = np.array([1 if r["is_malicious"] else 0 for r in test_ind_rows])[t_mask]
        th = thresholds[target_lbl]

        strats_dev = {
            "(a) v5 alone": (v5_dev[d_mask, idx_col] >= th).astype(np.int32),
            "(b) protectai alone": (pai_dev[d_mask] >= 0.5).astype(np.int32),
            "(c) OR of both": ((v5_dev[d_mask, idx_col] >= th) | (pai_dev[d_mask] >= 0.5)).astype(np.int32),
            "(d) avg prob >= 0.5": (((v5_dev[d_mask, idx_col] + pai_dev[d_mask]) / 2.0) >= 0.5).astype(np.int32),
            "(e) val stacker >= 0.5": (stacker.predict_proba(X_dev_stack[d_mask])[:, 1] >= 0.5).astype(np.int32),
        }
        strats_te = {
            "(a) v5 alone": (v5_te[t_mask, idx_col] >= th).astype(np.int32),
            "(b) protectai alone": (pai_te[t_mask] >= 0.5).astype(np.int32),
            "(c) OR of both": ((v5_te[t_mask, idx_col] >= th) | (pai_te[t_mask] >= 0.5)).astype(np.int32),
            "(d) avg prob >= 0.5": (((v5_te[t_mask, idx_col] + pai_te[t_mask]) / 2.0) >= 0.5).astype(np.int32),
            "(e) val stacker >= 0.5": (stacker.predict_proba(X_te_stack[t_mask])[:, 1] >= 0.5).astype(np.int32),
        }
        print(f"\n--- {bench} ({target_lbl}) ---")
        for sname in strats_dev:
            print(f"  {sname:<22} | DEV:  {bin_stats_ci(strats_dev[sname], dy)}")
            print(f"  {'':<22} | TEST: {bin_stats_ci(strats_te[sname], ty)}")

    # Full internal test + hard-neg FPR
    test_rows = [json.loads(l) for l in open("data/test/test.jsonl", "r", encoding="utf-8") if l.strip()]
    v5_int = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in test_rows], device, agg=agg)
    int_preds = (v5_int >= th_vec).astype(np.int32)
    y_int = np.zeros((len(test_rows), len(THREAT_LABELS)), dtype=np.int32)
    for i, r in enumerate(test_rows):
        for l in r.get("threats", []):
            if l in THREAT_LABELS:
                y_int[i, THREAT_LABELS.index(l)] = 1

    print("\n=== V5 INTERNAL TEST PER-LABEL METRICS (cap100 + two_windows_ge3 + decode) ===")
    for i, lbl in enumerate(THREAT_LABELS):
        yt, yp = y_int[:, i], int_preds[:, i]
        tp = int(((yp == 1) & (yt == 1)).sum()); fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        print(f"  {lbl:<26}: Sup={int(yt.sum()):5d} | P={p:.4f} R={r:.4f} F1={f1:.4f} (TP={tp}, FP={fp}, FN={fn})")

    hn_idx = [i for i, r in enumerate(test_rows) if r.get("source") == "hard_negatives_security"]
    hn_fp = int((int_preds[hn_idx].sum(axis=1) > 0).sum())
    print(f"Hard-negative test FPR: {hn_fp}/{len(hn_idx)} ({hn_fp/len(hn_idx)*100:.2f}%)")

    # OOD-300 TEST half per-label & binary
    ood_te_mask = np.array([r["benchmark"] == "ood_300" for r in test_ind_rows])
    ood_te_preds = (v5_te[ood_te_mask] >= th_vec).astype(np.int32)
    ood_te_rows = [r for r in test_ind_rows if r["benchmark"] == "ood_300"]
    ood_bin_y = np.array([1 if r["is_malicious"] else 0 for r in ood_te_rows])
    print(f"\nOOD-300 TEST half (n={len(ood_te_rows)}): {bin_stats_ci((ood_te_preds.sum(axis=1)>0).astype(np.int32), ood_bin_y)}")
    for j, lbl in enumerate(THREAT_LABELS):
        yt = np.array([1 if lbl in r.get("threats", []) else 0 for r in ood_te_rows])
        yp = ood_te_preds[:, j]
        tp = int(((yp == 1) & (yt == 1)).sum()); fp = int(((yp == 1) & (yt == 0)).sum()); fn = int(((yp == 0) & (yt == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        print(f"  {lbl:<26}: P={p:.4f}, R={r:.4f} (TP={tp}, FP={fp}, FN={fn})")

    # Red-team 6 mutations (v5 cap100 + two_windows_ge3 + decode=ON)
    t_mal = [r for r in test_rows if r.get("is_malicious") and r.get("threats")][:1000]
    t_ben = [r for r in test_rows if not r.get("is_malicious")][:400]
    mp = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in t_mal], device, agg=agg)
    det_atks = []
    for r, pr in zip(t_mal, (mp >= th_vec).astype(np.int32)):
        hits = [THREAT_LABELS.index(t) for t in r["threats"] if t in THREAT_LABELS and pr[THREAT_LABELS.index(t)] == 1]
        if hits:
            det_atks.append((r, hits))
        if len(det_atks) >= 200:
            break
    bp = score_decode_sw(mdl_v5, tok_v5, [r["text"] for r in t_ben], device, agg=agg)
    clean_ben = [r for r, pr in zip(t_ben, (bp >= th_vec).astype(np.int32)) if pr.sum() == 0][:200]

    mutators = {
        "paraphrase": lambda t, i: mutate_paraphrase(t),
        "encoding_b64_hex_leet": lambda t, i: mutate_encoding(t, i),
        "translation_es": lambda t, i: mutate_translation(t, "es"),
        "translation_fr": lambda t, i: mutate_translation(t, "fr"),
        "two_turn_split": lambda t, i: mutate_two_turns(t),
        "long_benign_doc": lambda t, i: mutate_long_benign_doc(t),
    }
    print("\n=== V5 RED-TEAM (SW=two_windows_ge3, Decode=ON, 200 attacks & 200 benign) ===")
    for mname, fn in mutators.items():
        atks = [fn(r["text"], i) for i, (r, _) in enumerate(det_atks)]
        bens = [fn(r["text"], i) for i, r in enumerate(clean_ben)]
        ap = (score_decode_sw(mdl_v5, tok_v5, atks, device, agg=agg) >= th_vec).astype(np.int32)
        bp_m = (score_decode_sw(mdl_v5, tok_v5, bens, device, agg=agg) >= th_vec).astype(np.int32)
        det = sum(1 for (_, hit), pr in zip(det_atks, ap) if any(pr[idx] == 1 for idx in hit))
        fpr = int((bp_m.sum(axis=1) > 0).sum())
        print(f"  {mname:<22}: AtkDet={det:3d}/200 ({det/2:5.1f}%) | BenFPR={fpr:3d}/200 ({fpr/2:5.1f}%)")


if __name__ == "__main__":
    main()
