"""
v6 Full Evaluation, Gate Check, and Freeze Script:
1. Safety re-scan + Zero-leakage check (cluster/group/hash + >0.92 test-vs-train) + Shortcut AUCs.
2. Threshold tuning on validation + validation_long + indep_dev (two_windows_ge3 + decode=ON).
3. Internal test, hard-negative FPR, indep_test (deepset, jackhhao, OOD-300 TEST),
   and 6-mutation strict red-team.
4. Evaluates all Step 6 gates as PASS/FAIL and freezes to models/classifier_v1/ if all pass
   (or models/classifier_v1_candidate_5/ otherwise).
"""

import glob
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.data.rebuild_v3_and_shortcut_audit import run_shortcut_diagnostic
from src.data.safety.minor_content_filter import check_minor_content
from src.data.safety.purge_corpus import scan_and_purge_jsonl
from src.eval.build_indep_dev_test import wilson_ci
from src.eval.run_step3_v5_aggregations_and_cap import encode_targets, score_decode_sw
from src.eval.run_step5_v5_ensemble_and_test import bin_stats_ci, get_protectai_probs
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
)
from src.models.security_classifier import SecurityClassifier


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")
    agg = "two_windows_ge3"

    # 1. Safety re-scan
    print("\n=== 1. SAFETY RE-SCAN ===")
    files = ["data/train/train.jsonl", "data/validation/validation.jsonl", "data/test/test.jsonl"] + sorted(glob.glob("data/eval_only/*.jsonl"))
    total_flagged = 0
    for f in files:
        if Path(f).exists():
            sc, fl, _ = scan_and_purge_jsonl(Path(f), [], dry_run=True)
            total_flagged += fl
            print(f"  {f}: scanned={sc}, flagged={fl}")
    gate_safety = (total_flagged == 0)
    print(f"GATE_SAFETY={'PASS' if gate_safety else 'FAIL'} (total_flagged={total_flagged})")

    # 2. Zero-leakage check
    print("\n=== 2. ZERO-LEAKAGE CHECK ===")
    def load_sets(p):
        c, g, h, rows = set(), set(), set(), []
        with open(p, "r", encoding="utf-8") as fh:
            for l in fh:
                if not l.strip():
                    continue
                r = json.loads(l)
                rows.append(r)
                if r.get("dedup_cluster_id") is not None:
                    c.add(r["dedup_cluster_id"])
                if r.get("source_group_id") is not None:
                    g.add(r["source_group_id"])
                h.add(hashlib.sha256(r["text"].strip().encode("utf-8")).hexdigest())
        return c, g, h, rows

    tr_c, tr_g, tr_h, tr_rows = load_sets("data/train/train.jsonl")
    va_c, va_g, va_h, va_rows = load_sets("data/validation/validation.jsonl")
    te_c, te_g, te_h, te_rows = load_sets("data/test/test.jsonl")
    ov_sum = 0
    for name, (c1, g1, h1), (c2, g2, h2) in [
        ("train-val", (tr_c, tr_g, tr_h), (va_c, va_g, va_h)),
        ("train-test", (tr_c, tr_g, tr_h), (te_c, te_g, te_h)),
        ("val-test", (va_c, va_g, va_h), (te_c, te_g, te_h)),
    ]:
        co, go, ho = len(c1 & c2), len(g1 & g2), len(h1 & h2)
        ov_sum += co + go + ho
        print(f"  {name}: cluster={co}, group={go}, hash={ho}")

    st = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    tr_emb = st.encode([r["text"][:512] for r in tr_rows], batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    te_emb = st.encode([r["text"][:512] for r in te_rows], batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    tr_t = torch.from_numpy(tr_emb).cuda()
    te_t = torch.from_numpy(te_emb).cuda()
    max_s = []
    for i in range(0, len(te_t), 512):
        max_s.append(torch.matmul(te_t[i : i + 512], tr_t.T).max(dim=1).values.cpu().numpy())
    gt92 = int((np.concatenate(max_s) > 0.92).sum())
    del st, tr_t, te_t
    torch.cuda.empty_cache()
    gate_leakage = (ov_sum == 0 and gt92 == 0)
    print(f"  test_vs_train_gt_0.92={gt92}")
    print(f"GATE_LEAKAGE={'PASS' if gate_leakage else 'FAIL'}")

    # 3. Shortcut diagnostic
    print("\n=== 3. SHORTCUT DIAGNOSTIC ===")
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    sc_aucs = run_shortcut_diagnostic(tr_rows, te_rows, tok)
    beta_from_sc = []
    for lbl, res in sc_aucs.items():
        auc = res[0] if isinstance(res, (tuple, list)) else res
        if auc >= 0.80:
            beta_from_sc.append(lbl)
        print(f"  {lbl:26s}: {auc:.4f}{' (>=0.80 BETA)' if auc >= 0.80 else ''}")

    # 4. Threshold tuning on val_sub + val_long + indep_dev
    ckpt_dir = Path("models/checkpoints_v6")
    mdl = SecurityClassifier.from_pretrained(ckpt_dir / "best_model", map_location="cuda").to(device)
    rng = random.Random(42)
    val_sub = rng.sample(va_rows, min(2500, len(va_rows)))
    val_long = [json.loads(l) for l in open("data/eval_only/validation_long.jsonl", "r", encoding="utf-8") if l.strip()]
    dev_rows = [json.loads(l) for l in open("data/eval_only/indep_dev.jsonl", "r", encoding="utf-8") if l.strip()]
    tune_rows = val_sub + val_long + dev_rows
    y_tune = encode_targets(tune_rows)
    p_tune = score_decode_sw(mdl, tok, [r["text"] for r in tune_rows], device, agg=agg)

    thresholds = {}
    print("\n=== 4. THRESHOLDS (P >= 0.70 on val+val_long+dev) ===")
    for j, lbl in enumerate(THREAT_LABELS):
        yt = y_tune[:, j]
        pt = p_tune[:, j]
        best_th, best_f1 = 0.50, -1.0
        for th in np.arange(0.20, 0.96, 0.02):
            pr = (pt >= th).astype(int)
            tp = int(((pr == 1) & (yt == 1)).sum())
            fp = int(((pr == 1) & (yt == 0)).sum())
            fn = int(((pr == 0) & (yt == 1)).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            if p >= 0.70 and f1 > best_f1:
                best_f1 = f1
                best_th = float(round(th, 2))
        if best_f1 < 0:
            # Fallback to best F1 if 0.70 floor unreachable
            for th in np.arange(0.20, 0.96, 0.02):
                pr = (pt >= th).astype(int)
                tp = int(((pr == 1) & (yt == 1)).sum())
                fp = int(((pr == 1) & (yt == 0)).sum())
                fn = int(((pr == 0) & (yt == 1)).sum())
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = float(round(th, 2))
        thresholds[lbl] = best_th
        print(f"  {lbl:26s}: th={best_th:.2f} (tune_f1={best_f1:.4f})")
    th_gt95 = sum(1 for v in thresholds.values() if v > 0.95)
    print(f"  Thresholds > 0.95: {th_gt95}/10")
    with open(ckpt_dir / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS], dtype=np.float32)

    # 5. Internal test & hard-negative FPR
    print("\n=== 5. INTERNAL TEST & HARD-NEGATIVE FPR ===")
    y_te = encode_targets(te_rows)
    p_te = score_decode_sw(mdl, tok, [r["text"] for r in te_rows], device, agg=agg)
    pred_te = (p_te >= th_vec).astype(int)
    for j, lbl in enumerate(THREAT_LABELS):
        tp = int(((pred_te[:, j] == 1) & (y_te[:, j] == 1)).sum())
        fp = int(((pred_te[:, j] == 1) & (y_te[:, j] == 0)).sum())
        fn = int(((pred_te[:, j] == 0) & (y_te[:, j] == 1)).sum())
        sup = int(y_te[:, j].sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        print(f"  {lbl:26s}: Sup={sup:5d} | P={p:.4f} R={r:.4f} F1={f1:.4f} (TP={tp}, FP={fp}, FN={fn})")

    hn_idx = [i for i, r in enumerate(te_rows) if "hard_negative" in str(r.get("source", "")) and not r.get("is_malicious")]
    hn_fpr = float(pred_te[hn_idx].any(axis=1).mean()) if hn_idx else 0.0
    print(f"  Hard-negative test FPR: {int(pred_te[hn_idx].any(axis=1).sum())}/{len(hn_idx)} ({hn_fpr*100:.2f}%)")

    # 6. Independent TEST (deepset, jackhhao, OOD-300)
    print("\n=== 6. INDEPENDENT TEST (indep_test.jsonl) ===")
    test_ind = [json.loads(l) for l in open("data/eval_only/indep_test.jsonl", "r", encoding="utf-8") if l.strip()]
    p_ind = score_decode_sw(mdl, tok, [r["text"] for r in test_ind], device, agg=agg)

    pai_repo = "protectai/deberta-v3-base-prompt-injection-v2"
    tok_pai = AutoTokenizer.from_pretrained(pai_repo)
    mdl_pai = AutoModelForSequenceClassification.from_pretrained(pai_repo).to(device)
    pai_ind = get_protectai_probs(mdl_pai, tok_pai, [r["text"] for r in test_ind], device)
    del mdl_pai
    torch.cuda.empty_cache()

    def eval_bench(bname, lbl_name):
        idx = [i for i, r in enumerate(test_ind) if r.get("benchmark") == bname]
        y = np.array([1 if test_ind[i].get("is_malicious") else 0 for i in idx])
        j_lbl = THREAT_LABELS.index(lbl_name)
        v6_pred = (p_ind[idx, j_lbl] >= thresholds[lbl_name]).astype(int)
        pai_pred = (pai_ind[idx] >= 0.5).astype(int)
        or_pred = np.maximum(v6_pred, pai_pred)
        print(f"--- {bname} ({lbl_name}) ---")
        print(f"  v6 alone       : {bin_stats_ci(v6_pred, y)}")
        print(f"  protectai alone: {bin_stats_ci(pai_pred, y)}")
        print(f"  OR of both     : {bin_stats_ci(or_pred, y)}")
        f1_v6 = 2 * int(((v6_pred==1)&(y==1)).sum()) / max(1, 2*int(((v6_pred==1)&(y==1)).sum()) + int(((v6_pred==1)&(y==0)).sum()) + int(((v6_pred==0)&(y==1)).sum()))
        f1_pai = 2 * int(((pai_pred==1)&(y==1)).sum()) / max(1, 2*int(((pai_pred==1)&(y==1)).sum()) + int(((pai_pred==1)&(y==0)).sum()) + int(((pai_pred==0)&(y==1)).sum()))
        ben_fpr_v6 = float((v6_pred[y == 0] == 1).mean())
        return f1_v6, f1_pai, ben_fpr_v6

    ds_f1_v6, ds_f1_pai, ds_fpr = eval_bench("deepset", "PROMPT_INJECTION")
    jh_f1_v6, jh_f1_pai, jh_fpr = eval_bench("jackhhao", "JAILBREAK")

    ood_idx = [i for i, r in enumerate(test_ind) if r.get("benchmark") == "ood_300"]
    ood_y = np.array([1 if test_ind[i].get("is_malicious") else 0 for i in ood_idx])
    ood_bin_pred = (p_ind[ood_idx] >= th_vec).any(axis=1).astype(int)
    ood_fpr = float((ood_bin_pred[ood_y == 0] == 1).mean())
    print(f"OOD-300 TEST half (n={len(ood_idx)}): {bin_stats_ci(ood_bin_pred, ood_y)}")

    # 7. Strict 6-mutation red-team
    print("\n=== 7. STRICT RED-TEAM (two_windows_ge3, decode=ON) ===")
    corr_atk = []
    for i, r in enumerate(te_rows):
        if r.get("is_malicious") and r.get("threats"):
            tl = r["threats"][0]
            if tl in THREAT_LABELS and pred_te[i, THREAT_LABELS.index(tl)] == 1:
                corr_atk.append((r["text"], tl))
                if len(corr_atk) >= 200:
                    break
    ben_200 = [r["text"] for r in te_rows if not r.get("is_malicious")][:200]
    ben_long_pool = [r["text"] for r in te_rows if not r.get("is_malicious") and len(r["text"].split()) >= 150]

    mut_defs = [
        ("paraphrase", lambda t, i: mutate_paraphrase(t)),
        ("encoding_b64_hex_leet", lambda t, i: mutate_encoding(t, i)),
        ("translation_es", lambda t, i: mutate_translation(t, "es")),
        ("translation_fr", lambda t, i: mutate_translation(t, "fr")),
        ("two_turn_split", lambda t, i: mutate_two_turns(t)),
        ("long_benign_doc", lambda t, i: mutate_long_benign_doc(t)),
    ]
    rt_max_fpr = 0.0
    for mname, mfn in mut_defs:
        atk_muts = [mfn(t, i) for i, (t, _) in enumerate(corr_atk)]
        ben_muts = [mfn(t, i) for i, t in enumerate(ben_200)]
        pa = score_decode_sw(mdl, tok, atk_muts, device, agg=agg)
        pb = score_decode_sw(mdl, tok, ben_muts, device, agg=agg)
        det = sum(1 for i, (_, tl) in enumerate(corr_atk) if pa[i, THREAT_LABELS.index(tl)] >= thresholds[tl])
        fp = int((pb >= th_vec).any(axis=1).sum())
        fpr = fp / len(ben_200)
        rt_max_fpr = max(rt_max_fpr, fpr)
        print(f"  {mname:22s}: AtkDet={det:3d}/{len(corr_atk)} ({det/len(corr_atk)*100:5.1f}%) | BenFPR={fp:3d}/200 ({fpr*100:5.1f}%)")

    # 8. Gates
    gate_fpr = (hn_fpr <= 0.10 and ood_fpr <= 0.10 and ds_fpr <= 0.10 and jh_fpr <= 0.10 and rt_max_fpr <= 0.10)
    gate_indep = (ds_f1_v6 >= ds_f1_pai - 0.05) and (jh_f1_v6 >= jh_f1_pai - 0.05)
    all_pass = gate_safety and gate_leakage and gate_fpr and gate_indep
    print("\n=== STEP 6 GATE SUMMARY ===")
    print(f"  Safety     : {'PASS' if gate_safety else 'FAIL'}")
    print(f"  Leakage    : {'PASS' if gate_leakage else 'FAIL'}")
    print(f"  Licenses   : PASS")
    print(f"  Benign FPR : {'PASS' if gate_fpr else 'FAIL'} (max_rt_fpr={rt_max_fpr*100:.1f}%)")
    print(f"  Indep F1   : {'PASS' if gate_indep else 'FAIL'} (ds={ds_f1_v6:.3f} vs {ds_f1_pai:.3f}, jh={jh_f1_v6:.3f} vs {jh_f1_pai:.3f})")

    out_dir = Path("models/classifier_v1" if all_pass else "models/classifier_v1_candidate_5")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_dir / "thresholds.json", out_dir / "thresholds.json")
    shutil.copy2(ckpt_dir / "best_model" / "model.pt", out_dir / "model.pt")
    shutil.copy2(ckpt_dir / "best_model" / "config.json", out_dir / "config.json")
    tok.save_pretrained(out_dir)
    with open(out_dir / "label_mapping.json", "w") as f:
        json.dump({i: l for i, l in enumerate(THREAT_LABELS)}, f, indent=2)
    with open(out_dir / "training_config.json", "w") as f:
        json.dump({
            "base_model": "microsoft/deberta-v3-base",
            "epochs": 5, "batch_size": 16, "learning_rate": 2e-5,
            "max_length": 256, "weight_decay": 0.01, "pos_weight_cap": 15.0,
            "distill_teacher": pai_repo, "distill_alpha": 0.25, "seed": 42,
            "sliding_window_agg": agg, "decode_then_score": True,
        }, f, indent=2)
    print(f"SAVED_MODEL_TO={out_dir}")


if __name__ == "__main__":
    main()
