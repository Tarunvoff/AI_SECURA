"""
Step 6 (v4):
1. Compare pos_weight cap=100 vs cap=30 on:
   - Validation macro PR-AUC
   - Internal test (macro/micro F1)
   - deepset/prompt-injections (excluding >0.92 train neighbors)
   - jackhhao/jailbreak-classification (excluding >0.92 train neighbors)
2. Fit per-label temperature scaling on validation logits of the selected model.
3. Print ECE before and after temperature scaling, and tuned thresholds
   (maximizing F1 subject to precision >= 0.70 on validation).
4. Print count of thresholds > 0.95.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.optimize import minimize
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.data.dataset import SecurityDataset
from src.data.safety.minor_content_filter import check_minor_content
from src.models.decode_then_score import predict_with_decode_then_score
from src.models.security_classifier import SecurityClassifier


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs < hi if b < n_bins - 1 else probs <= hi)
        if mask.sum() > 0:
            acc = targets[mask].mean()
            conf = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing binary cross-entropy on validation logits."""
    y = targets.astype(np.float64)
    z = logits.astype(np.float64)

    def nll(log_t):
        t = np.exp(log_t[0])
        s = z / t
        # stable BCE
        loss = np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))
        return float(loss.mean())

    res = minimize(nll, x0=[0.0], bounds=[(-2.0, 3.0)], method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def get_logits_targets(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    logits_l, targets_l = [], []
    model.eval()
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast("cuda"):
                lg = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device))
            logits_l.append(lg.float().cpu().numpy())
            targets_l.append(b["labels"].numpy())
    return np.vstack(logits_l), np.vstack(targets_l)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    val_ds = SecurityDataset("data/validation/validation.jsonl", tokenizer=tok, max_length=256)
    test_ds = SecurityDataset("data/test/test.jsonl", tokenizer=tok, max_length=256)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # Prepare deepset & jackhhao (excluding >0.92 train neighbors)
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    tr_texts = [json.loads(l)["text"] for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
    tr_emb = sbert.encode(tr_texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()

    def load_clean_eval(repo, text_col, label_fn):
        ds = load_dataset(repo, split="test")
        texts, ys = [], []
        for r in ds:
            t = str(r.get(text_col) or "").strip()
            if not t or check_minor_content(t)[0]:
                continue
            texts.append(t)
            ys.append(label_fn(r))
        emb = sbert.encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
        keep = []
        for s in range(0, emb.shape[0], 512):
            ms, _ = torch.matmul(emb[s:min(s + 512, emb.shape[0])], tr_emb.T).max(dim=1)
            keep.extend([s + j for j, v in enumerate(ms.tolist()) if v <= 0.92])
        return [texts[i] for i in keep], np.array([ys[i] for i in keep], dtype=np.int32), len(texts) - len(keep)

    deep_t, deep_y, deep_ex = load_clean_eval("deepset/prompt-injections", "text", lambda r: 1 if r["label"] == 1 else 0)
    jack_t, jack_y, jack_ex = load_clean_eval("jackhhao/jailbreak-classification", "prompt", lambda r: 1 if str(r["type"]).lower() == "jailbreak" else 0)
    print(f"Prepared eval sets: deepset={len(deep_t)} (excl {deep_ex}), jackhhao={len(jack_t)} (excl {jack_ex})")

    ablation_results = {}
    cached_val = {}

    for name, ckpt in [("cap100", "models/checkpoints_v4_cap100/best_model"), ("cap30", "models/checkpoints_v4_cap30/best_model")]:
        mdl = SecurityClassifier.from_pretrained(ckpt, map_location="cuda").to(device)
        v_logits, v_targets = get_logits_targets(mdl, val_loader, device)
        t_logits, t_targets = get_logits_targets(mdl, test_loader, device)

        v_probs = sigmoid(v_logits)
        t_probs = sigmoid(t_logits)
        val_pr_aucs = [float(average_precision_score(v_targets[:, i], v_probs[:, i])) for i in range(len(THREAT_LABELS))]
        val_macro_pr_auc = float(np.mean(val_pr_aucs))

        t_preds_05 = (t_probs >= 0.5).astype(np.int32)
        _, _, test_mac, _ = precision_recall_fscore_support(t_targets, t_preds_05, average="macro", zero_division=0)
        _, _, test_mic, _ = precision_recall_fscore_support(t_targets, t_preds_05, average="micro", zero_division=0)

        # Evaluate deepset & jackhhao @0.5 with decode-then-score + sliding window
        dp = predict_with_decode_then_score(mdl, tok, deep_t, device, use_sliding_window=True, use_decode=True)
        jp = predict_with_decode_then_score(mdl, tok, jack_t, device, use_sliding_window=True, use_decode=True)

        def bin_metrics(probs_mat, y_bin):
            pred = (probs_mat.max(axis=1) >= 0.5).astype(np.int32)
            tp = int(((pred == 1) & (y_bin == 1)).sum())
            fp = int(((pred == 1) & (y_bin == 0)).sum())
            fn = int(((pred == 0) & (y_bin == 1)).sum())
            tn = int(((pred == 0) & (y_bin == 0)).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            fpr = fp / (fp + tn) if fp + tn else 0.0
            return {"P": p, "R": r, "F1": f1, "BenignFPR": fpr}

        ablation_results[name] = {
            "val_macro_pr_auc": val_macro_pr_auc,
            "test_macro_f1_05": float(test_mac),
            "test_micro_f1_05": float(test_mic),
            "deepset_05": bin_metrics(dp, deep_y),
            "jackhhao_05": bin_metrics(jp, jack_y),
        }
        cached_val[name] = (v_logits, v_targets, t_logits, t_targets)
        print(f"\n[{name}] Val Macro PR-AUC={val_macro_pr_auc:.4f} | Test@0.5 MacF1={test_mac:.4f}, MicF1={test_mic:.4f}")
        print(f"  deepset@0.5:  {ablation_results[name]['deepset_05']}")
        print(f"  jackhhao@0.5: {ablation_results[name]['jackhhao_05']}")

    # Pick winner by val_macro_pr_auc
    winner = max(ablation_results.keys(), key=lambda k: ablation_results[k]["val_macro_pr_auc"])
    print(f"\nWinner by Val Macro PR-AUC: {winner}")
    v_logits, v_targets, t_logits, t_targets = cached_val[winner]
    win_dir = Path(f"models/checkpoints_v4_{winner}")

    # Fit per-label temperature scaling on validation logits
    temps: Dict[str, float] = {}
    ece_before, ece_after = {}, {}
    v_probs_raw = sigmoid(v_logits)
    v_probs_cal = np.zeros_like(v_probs_raw)

    print("\nPER-LABEL TEMPERATURE SCALING & ECE (VALIDATION):")
    print(f"{'Label':<28} | {'Temp':>6} | {'ECE Before':>10} | {'ECE After':>10}")
    print("-" * 64)
    for i, lbl in enumerate(THREAT_LABELS):
        T = fit_temperature(v_logits[:, i], v_targets[:, i])
        temps[lbl] = T
        v_probs_cal[:, i] = sigmoid(v_logits[:, i] / T)
        eb = compute_ece(v_probs_raw[:, i], v_targets[:, i])
        ea = compute_ece(v_probs_cal[:, i], v_targets[:, i])
        ece_before[lbl] = eb
        ece_after[lbl] = ea
        print(f"{lbl:<28} | {T:6.3f} | {eb:10.5f} | {ea:10.5f}")
    print(f"Mean ECE: before={np.mean(list(ece_before.values())):.5f} -> after={np.mean(list(ece_after.values())):.5f}")

    # Threshold search on calibrated validation probabilities (maximize F1 subject to P >= 0.70)
    thresholds, usable = {}, {}
    grid = np.arange(0.05, 0.99, 0.01)
    for i, lbl in enumerate(THREAT_LABELS):
        y_t, y_p = v_targets[:, i], v_probs_cal[:, i]
        best_th_f, best_f1_f = None, -1.0
        best_th_a, best_f1_a = 0.50, -1.0
        for th in grid:
            pred = (y_p >= th).astype(np.int32)
            tp = int(((pred == 1) & (y_t == 1)).sum())
            fp = int(((pred == 1) & (y_t == 0)).sum())
            fn = int(((pred == 0) & (y_t == 1)).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            if f1 > best_f1_a:
                best_f1_a, best_th_a = f1, float(round(th, 2))
            if p >= 0.70 and f1 > best_f1_f:
                best_f1_f, best_th_f = f1, float(round(th, 2))
        if best_th_f is not None:
            thresholds[lbl] = best_th_f
            usable[lbl] = "OK (P>=0.70)"
        else:
            thresholds[lbl] = best_th_a
            usable[lbl] = "not usable (<0.70)"

    sat_cnt = sum(1 for v in thresholds.values() if v > 0.95)
    print(f"\nCalibrated thresholds: {thresholds}")
    print(f"Thresholds > 0.95: {sat_cnt}/10 -> {[ (l, v) for l, v in thresholds.items() if v > 0.95 ]}")
    print(f"Usability: {usable}")

    with open(win_dir / "temperatures.json", "w", encoding="utf-8") as f:
        json.dump(temps, f, indent=2)
    with open(win_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    with open(win_dir / "usable_status.json", "w", encoding="utf-8") as f:
        json.dump(usable, f, indent=2)
    with open("models/ablation_v4.json", "w", encoding="utf-8") as f:
        json.dump({"winner": winner, "ablation": ablation_results, "ece_before": ece_before, "ece_after": ece_after}, f, indent=2)


if __name__ == "__main__":
    main()
