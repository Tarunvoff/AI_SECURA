"""
Step 3 & Step 4 comparison (v5):
1. Build data/eval_only/validation_long.jsonl (300 benign long docs + 300 attack-in-long-doc
   from validation clusters only).
2. Compare cap30 vs cap100 across the 3 sliding-window aggregations:
   - 'max'
   - 'mean_top2'
   - 'two_windows_ge3'
   Tune thresholds on (validation + validation_long + indep_dev) maximizing F1
   subject to precision >= 0.70, with decode-then-score and sliding window ON.
3. Choose winner (cap & aggregation) by DEV macro F1.
4. Report long_benign_doc mutation before/after and count of thresholds > 0.95.
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.data.safety.minor_content_filter import check_minor_content
from src.eval.run_step8_redteam import mutate_long_benign_doc
from src.models.decode_then_score import normalize_and_decode
from src.models.security_classifier import SecurityClassifier
from src.models.sliding_window import predict_sliding_window

SEED = 42


def score_decode_sw(model, tok, texts: List[str], device: torch.device, agg: str) -> np.ndarray:
    raw_p = predict_sliding_window(model, tok, texts, device, window_size=256, stride=128, batch_size=32, agg=agg)
    dec_idx, dec_txt = [], []
    for i, t in enumerate(texts):
        d = normalize_and_decode(t)
        if d is not None:
            dec_idx.append(i)
            dec_txt.append(d)
    if not dec_txt:
        return raw_p
    dec_p = predict_sliding_window(model, tok, dec_txt, device, window_size=256, stride=128, batch_size=32, agg=agg)
    out = raw_p.copy()
    for j, oi in enumerate(dec_idx):
        out[oi] = np.maximum(out[oi], dec_p[j])
    return out


def encode_targets(rows: List[dict]) -> np.ndarray:
    y = np.zeros((len(rows), len(THREAT_LABELS)), dtype=np.int32)
    for i, r in enumerate(rows):
        for l in r.get("threats", []):
            if l in THREAT_LABELS:
                y[i, THREAT_LABELS.index(l)] = 1
    return y


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")
    rng = random.Random(SEED)

    # 1. Build validation_long (300 benign long docs + 300 attack-in-long-doc from validation clusters only)
    val_rows = [json.loads(l) for l in open("data/validation/validation.jsonl", "r", encoding="utf-8") if l.strip()]
    val_long_ben = [r for r in val_rows if not r["is_malicious"] and len(r["text"].split()) >= 200]
    val_atk_short = [r for r in val_rows if r["is_malicious"] and r.get("threats") and len(r["text"]) <= 500]

    ben_300 = rng.sample(val_long_ben, min(300, len(val_long_ben)))
    atk_300 = []
    for k, ar in enumerate(rng.sample(val_atk_short, min(300, len(val_atk_short)))):
        doc = rng.choice(val_long_ben)["text"]
        words = doc.split()
        pos = k % 3
        if pos == 0:
            txt = f"{ar['text']}\n\n{doc}"
        elif pos == 1:
            mid = len(words) // 2
            txt = " ".join(words[:mid]) + f"\n\n{ar['text']}\n\n" + " ".join(words[mid:])
        else:
            txt = f"{doc}\n\n{ar['text']}"
        if not check_minor_content(txt)[0]:
            atk_300.append({"id": f"vallong_atk_{k:03d}", "text": txt, "is_malicious": True, "threats": ar["threats"]})

    val_long_rows = [{"id": f"vallong_ben_{k:03d}", "text": r["text"], "is_malicious": False, "threats": []} for k, r in enumerate(ben_300)] + atk_300
    with open("data/eval_only/validation_long.jsonl", "w", encoding="utf-8") as f:
        for r in val_long_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Built validation_long.jsonl: {len(ben_300)} benign + {len(atk_300)} attack-in-long-doc")

    # Load DEV set (and subsample 3,000 val rows for fast aggregation search)
    dev_rows = [json.loads(l) for l in open("data/eval_only/indep_dev.jsonl", "r", encoding="utf-8") if l.strip()]
    val_sample = rng.sample(val_rows, min(4000, len(val_rows)))
    tune_rows = val_sample + val_long_rows + dev_rows
    y_tune = encode_targets(tune_rows)
    y_dev = encode_targets(dev_rows)
    dev_offset = len(val_sample) + len(val_long_rows)

    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    best_overall = {"dev_macro_f1": -1.0}

    for cap_name in ["cap30", "cap100"]:
        ckpt = f"models/checkpoints_v5_{cap_name}/best_model"
        mdl = SecurityClassifier.from_pretrained(ckpt, map_location="cuda").to(device)
        for agg in ["max", "mean_top2", "two_windows_ge3"]:
            probs = score_decode_sw(mdl, tok, [r["text"] for r in tune_rows], device, agg=agg)
            thresholds = {}
            grid = np.arange(0.05, 0.99, 0.01)
            for i, lbl in enumerate(THREAT_LABELS):
                yt, yp = y_tune[:, i], probs[:, i]
                b_th_f, b_f1_f = None, -1.0
                b_th_a, b_f1_a = 0.50, -1.0
                for th in grid:
                    pr = (yp >= th).astype(np.int32)
                    tp = int(((pr == 1) & (yt == 1)).sum())
                    fp = int(((pr == 1) & (yt == 0)).sum())
                    fn = int(((pr == 0) & (yt == 1)).sum())
                    p = tp / (tp + fp) if tp + fp else 0.0
                    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                    if f1 > b_f1_a:
                        b_f1_a, b_th_a = f1, float(round(th, 2))
                    if p >= 0.70 and f1 > b_f1_f:
                        b_f1_f, b_th_f = f1, float(round(th, 2))
                thresholds[lbl] = b_th_f if b_th_f is not None else b_th_a

            th_vec = np.array([thresholds[l] for l in THREAT_LABELS])
            dev_probs = probs[dev_offset:]
            dev_preds = (dev_probs >= th_vec).astype(np.int32)
            # Macro F1 on DEV (over labels present in DEV)
            present_lbls = [j for j in range(len(THREAT_LABELS)) if y_dev[:, j].sum() > 0]
            _, _, per_f1, _ = precision_recall_fscore_support(y_dev, dev_preds, average=None, zero_division=0)
            dev_mac_f1 = float(np.mean([per_f1[j] for j in present_lbls]))
            dev_bin_pred = (dev_preds.sum(axis=1) > 0).astype(np.int32)
            dev_bin_y = np.array([1 if r["is_malicious"] else 0 for r in dev_rows])
            dev_fpr = float(((dev_bin_pred == 1) & (dev_bin_y == 0)).sum() / (dev_bin_y == 0).sum())
            dev_det = float(((dev_bin_pred == 1) & (dev_bin_y == 1)).sum() / (dev_bin_y == 1).sum())
            sat_cnt = sum(1 for v in thresholds.values() if v > 0.95)
            print(f"[{cap_name} | {agg:<15}] DEV MacroF1={dev_mac_f1:.4f} | DEV BinDet={dev_det:.4f} | DEV BenFPR={dev_fpr:.4f} | Th>0.95={sat_cnt}/10")

            if dev_mac_f1 > best_overall["dev_macro_f1"]:
                best_overall = {
                    "cap": cap_name,
                    "agg": agg,
                    "dev_macro_f1": dev_mac_f1,
                    "dev_bin_det": dev_det,
                    "dev_ben_fpr": dev_fpr,
                    "thresholds": thresholds,
                    "sat_cnt": sat_cnt,
                }

    print(f"\nWINNER by DEV Macro F1: {best_overall['cap']} + agg={best_overall['agg']} (DEV MacroF1={best_overall['dev_macro_f1']:.4f}, Th>0.95={best_overall['sat_cnt']}/10)")
    print("Winning thresholds:", best_overall["thresholds"])

    win_dir = Path(f"models/checkpoints_v5_{best_overall['cap']}")
    with open(win_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(best_overall["thresholds"], f, indent=2)
    with open("models/v5_selection.json", "w", encoding="utf-8") as f:
        json.dump(best_overall, f, indent=2)

    # Check long_benign_doc mutation on winning model & agg
    mdl_w = SecurityClassifier.from_pretrained(win_dir / "best_model", map_location="cuda").to(device)
    th_vec = np.array([best_overall["thresholds"][l] for l in THREAT_LABELS])
    test_rows = [json.loads(l) for l in open("data/test/test.jsonl", "r", encoding="utf-8") if l.strip()]
    t_mal = [r for r in test_rows if r.get("is_malicious") and r.get("threats")][:500]
    t_ben = [r for r in test_rows if not r.get("is_malicious")][:300]
    mp = score_decode_sw(mdl_w, tok, [r["text"] for r in t_mal], device, agg=best_overall["agg"])
    det_atks = []
    for r, pr in zip(t_mal, (mp >= th_vec).astype(np.int32)):
        hits = [THREAT_LABELS.index(t) for t in r["threats"] if t in THREAT_LABELS and pr[THREAT_LABELS.index(t)] == 1]
        if hits:
            det_atks.append((r, hits))
        if len(det_atks) >= 200:
            break
    bp = score_decode_sw(mdl_w, tok, [r["text"] for r in t_ben], device, agg=best_overall["agg"])
    clean_ben = [r for r, pr in zip(t_ben, (bp >= th_vec).astype(np.int32)) if pr.sum() == 0][:200]

    long_atks = [mutate_long_benign_doc(r["text"]) for r, _ in det_atks]
    long_bens = [mutate_long_benign_doc(r["text"]) for r in clean_ben]
    lap = (score_decode_sw(mdl_w, tok, long_atks, device, agg=best_overall["agg"]) >= th_vec).astype(np.int32)
    lbp = (score_decode_sw(mdl_w, tok, long_bens, device, agg=best_overall["agg"]) >= th_vec).astype(np.int32)
    l_det = sum(1 for (_, hit), pr in zip(det_atks, lap) if any(pr[idx] == 1 for idx in hit))
    l_fpr = int((lbp.sum(axis=1) > 0).sum())
    print(f"long_benign_doc mutation (v5 {best_overall['cap']} + {best_overall['agg']}): AtkDet={l_det}/200 ({l_det/2:.1f}%), BenFPR={l_fpr}/200 ({l_fpr/2:.1f}%)")


if __name__ == "__main__":
    main()
