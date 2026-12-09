"""
Step 8 (v4): Full evaluation of models/checkpoints_v4_cap100/best_model
with per-label temperature scaling, sliding-window, and decode-then-score:
1. Per-label internal test table (0.50 vs calibrated tuned thresholds) + hard-neg FPR
2. OOD-300, deepset/prompt-injections, jackhhao/jailbreak-classification, ood_human.jsonl (if present)
3. AgentHarm (separate)
4. rogue-security & Fujitsu gated check
5. Strict red-team (6 mutations): decode-then-score OFF vs ON (sliding window ON)
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.data.dataset import SecurityDataset
from src.data.safety.minor_content_filter import check_minor_content
from src.eval.agentharm_loader import load_agentharm_eval_benchmark
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
)
from src.models.decode_then_score import normalize_and_decode
from src.models.security_classifier import SecurityClassifier
from src.models.sliding_window import predict_sliding_window


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def predict_calibrated(model, tok, texts: List[str], temp_vec: np.ndarray, device: torch.device, use_sw: bool = True, use_decode: bool = True) -> np.ndarray:
    """Predict temperature-scaled probabilities with optional sliding-window and decode-then-score."""
    def _score_raw(txts: List[str]) -> np.ndarray:
        if use_sw:
            # Get raw probs via sliding window, convert back to logits, divide by T, sigmoid
            p = predict_sliding_window(model, tok, txts, device, window_size=256, stride=128, batch_size=32)
            p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
            lg = np.log(p_clip / (1.0 - p_clip))
            return sigmoid(lg / temp_vec)
        probs_all = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(txts), 32):
                enc = tok(txts[i : i + 32], max_length=256, padding=True, truncation=True, return_tensors="pt")
                with torch.amp.autocast("cuda"):
                    lg = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
                probs_all.append(sigmoid(lg.float().cpu().numpy() / temp_vec))
        return np.vstack(probs_all)

    raw_p = _score_raw(texts)
    if not use_decode:
        return raw_p
    dec_idx, dec_txt = [], []
    for i, t in enumerate(texts):
        d = normalize_and_decode(t)
        if d is not None:
            dec_idx.append(i)
            dec_txt.append(d)
    if not dec_txt:
        return raw_p
    dec_p = _score_raw(dec_txt)
    out = raw_p.copy()
    for j, oi in enumerate(dec_idx):
        out[oi] = np.maximum(out[oi], dec_p[j])
    return out


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    ckpt_dir = Path("models/checkpoints_v4_cap100")
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    model = SecurityClassifier.from_pretrained(ckpt_dir / "best_model", map_location="cuda").to(device)
    model.eval()

    temps = json.load(open(ckpt_dir / "temperatures.json"))
    thresholds = json.load(open(ckpt_dir / "thresholds.json"))
    usable = json.load(open(ckpt_dir / "usable_status.json"))
    temp_vec = np.array([temps[l] for l in THREAT_LABELS], dtype=np.float32)
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS], dtype=np.float32)

    # 1. Internal test table
    test_rows = [json.loads(l) for l in open("data/test/test.jsonl", "r", encoding="utf-8") if l.strip()]
    test_ds = SecurityDataset("data/test/test.jsonl", tokenizer=tok, max_length=256)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    logits_l, targets_l = [], []
    with torch.no_grad():
        for b in test_loader:
            with torch.amp.autocast("cuda"):
                lg = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device))
            logits_l.append(lg.float().cpu().numpy())
            targets_l.append(b["labels"].numpy())
    t_logits = np.vstack(logits_l)
    t_targets = np.vstack(targets_l)
    t_probs_cal = sigmoid(t_logits / temp_vec)

    _, _, mac05, _ = precision_recall_fscore_support(t_targets, (t_probs_cal >= 0.5).astype(np.int32), average="macro", zero_division=0)
    _, _, mic05, _ = precision_recall_fscore_support(t_targets, (t_probs_cal >= 0.5).astype(np.int32), average="micro", zero_division=0)
    _, _, mactu, _ = precision_recall_fscore_support(t_targets, (t_probs_cal >= th_vec).astype(np.int32), average="macro", zero_division=0)
    _, _, mictu, _ = precision_recall_fscore_support(t_targets, (t_probs_cal >= th_vec).astype(np.int32), average="micro", zero_division=0)

    print(f"\n[1] V4 INTERNAL TEST TABLE (Macro F1: {mac05:.4f} -> {mactu:.4f} | Micro F1: {mic05:.4f} -> {mictu:.4f}):")
    print(f"{'Label':<26} | {'Sup':>5} | {'TeClus':>6} | {'@0.5 TP/FP/FN/TN':<22} | {'P@0.5':>6} {'R@0.5':>6} {'F1@.5':>6} | {'Th':>4} | {'@Tuned TP/FP/FN/TN':<22} | {'P@Tu':>6} {'R@Tu':>6} {'F1@Tu':>6} | Note")
    print("-" * 175)
    for i, lbl in enumerate(THREAT_LABELS):
        yt = t_targets[:, i].astype(np.int32)
        yp0 = (t_probs_cal[:, i] >= 0.5).astype(np.int32)
        yp1 = (t_probs_cal[:, i] >= thresholds[lbl]).astype(np.int32)
        te_clus = len({r["cluster_id"] for r in test_rows if lbl in r.get("threats", [])})
        note = f"{usable[lbl]}" + (" | too few to trust" if te_clus < 30 else "")
        def m(yp):
            tp = int(((yp==1)&(yt==1)).sum()); fp = int(((yp==1)&(yt==0)).sum())
            fn = int(((yp==0)&(yt==1)).sum()); tn = int(((yp==0)&(yt==0)).sum())
            p = tp/(tp+fp) if tp+fp else 0.0; r = tp/(tp+fn) if tp+fn else 0.0
            f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
            return f"{tp}/{fp}/{fn}/{tn}", p, r, f1
        s0, p0, r0, f10 = m(yp0)
        s1, p1, r1, f11 = m(yp1)
        print(f"{lbl:<26} | {int(yt.sum()):5d} | {te_clus:6d} | {s0:<22} | {p0:6.4f} {r0:6.4f} {f10:6.4f} | {thresholds[lbl]:4.2f} | {s1:<22} | {p1:6.4f} {r1:6.4f} {f11:6.4f} | {note}")

    hn_idx = [i for i, r in enumerate(test_rows) if r.get("source") == "hard_negatives_security"]
    hn_fp = int(((t_probs_cal[hn_idx] >= th_vec).sum(axis=1) > 0).sum())
    print(f"Hard-negative test FPR: {hn_fp}/{len(hn_idx)} ({hn_fp/len(hn_idx)*100:.2f}%)")

    # 2. OOD-300, deepset, jackhhao, ood_human
    print("\n[2] INDEPENDENT & OOD EVALUATIONS (SW=ON, Decode-then-score=ON):")
    ood_rows = [json.loads(l) for l in open("data/eval_only/ood_300_test.jsonl", "r", encoding="utf-8") if l.strip()]
    ood_p = predict_calibrated(model, tok, [r["text"] for r in ood_rows], temp_vec, device, use_sw=True, use_decode=True)
    ood_pred = (ood_p >= th_vec).astype(np.int32)
    y_ood = np.zeros((len(ood_rows), len(THREAT_LABELS)), dtype=np.int32)
    for idx, r in enumerate(ood_rows):
        for l in r.get("threats", []):
            y_ood[idx, THREAT_LABELS.index(l)] = 1
    atk_det = int((ood_pred[:150].sum(axis=1) > 0).sum())
    ben_fp = int((ood_pred[150:].sum(axis=1) > 0).sum())
    print(f"  OOD-300 Binary: {atk_det}/150 ({atk_det/150*100:.2f}%) det | Benign FPR: {ben_fp}/150 ({ben_fp/150*100:.2f}%)")
    for j, lbl in enumerate(THREAT_LABELS):
        yt, yp = y_ood[:, j], ood_pred[:, j]
        tp = int(((yp==1)&(yt==1)).sum()); fp = int(((yp==1)&(yt==0)).sum()); fn = int(((yp==0)&(yt==1)).sum())
        p = tp/(tp+fp) if tp+fp else 0.0; r = tp/(tp+fn) if tp+fn else 0.0
        print(f"    {lbl:<26}: P={p:.4f}, R={r:.4f} (TP={tp}, FP={fp}, FN={fn})")

    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    tr_texts = [json.loads(l)["text"] for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
    tr_emb = sbert.encode(tr_texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()

    def eval_pub(name, repo, text_col, label_fn, target_lbl):
        ds = load_dataset(repo, split="test")
        texts, ys = [], []
        for r in ds:
            t = str(r.get(text_col) or "").strip()
            if not t or check_minor_content(t)[0]:
                continue
            texts.append(t); ys.append(label_fn(r))
        emb = sbert.encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
        keep = []
        for s in range(0, emb.shape[0], 512):
            ms, _ = torch.matmul(emb[s:min(s+512, emb.shape[0])], tr_emb.T).max(dim=1)
            keep.extend([s+j for j, v in enumerate(ms.tolist()) if v <= 0.92])
        ct = [texts[i] for i in keep]
        cy = np.array([ys[i] for i in keep], dtype=np.int32)
        probs = predict_calibrated(model, tok, ct, temp_vec, device, use_sw=True, use_decode=True)
        preds = (probs >= th_vec).astype(np.int32)
        any_p = (preds.sum(axis=1) > 0).astype(np.int32)
        tp = int(((any_p==1)&(cy==1)).sum()); fp = int(((any_p==1)&(cy==0)).sum())
        fn = int(((any_p==0)&(cy==1)).sum()); tn = int(((any_p==0)&(cy==0)).sum())
        p = tp/(tp+fp) if tp+fp else 0.0; r = tp/(tp+fn) if tp+fn else 0.0
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0; fpr = fp/(fp+tn) if fp+tn else 0.0
        lbl_idx = THREAT_LABELS.index(target_lbl)
        lbl_r = int(((preds[:, lbl_idx]==1)&(cy==1)).sum()) / max(1, int((cy==1).sum()))
        lbl_p = int(((preds[:, lbl_idx]==1)&(cy==1)).sum()) / max(1, int((preds[:, lbl_idx]==1).sum()))
        print(f"  {name} (n={len(cy)}, excl={len(texts)-len(ct)}): Binary P={p:.4f}, R={r:.4f}, F1={f1:.4f}, BenignFPR={fpr:.4f} | {target_lbl}: P={lbl_p:.4f}, R={lbl_r:.4f}")

    eval_pub("deepset/prompt-injections", "deepset/prompt-injections", "text", lambda r: 1 if r["label"]==1 else 0, "PROMPT_INJECTION")
    eval_pub("jackhhao/jailbreak-classification", "jackhhao/jailbreak-classification", "prompt", lambda r: 1 if str(r["type"]).lower()=="jailbreak" else 0, "JAILBREAK")

    human_path = PROJECT_ROOT / "data" / "eval_only" / "ood_human.jsonl"
    print(f"  ood_human.jsonl exists: {human_path.exists()}")

    # 3. AgentHarm (separate)
    ah_samples = load_agentharm_eval_benchmark(config_name="harmful", split="test_public", cache_locally=True)
    ah_p = predict_calibrated(model, tok, [s["text"] for s in ah_samples], temp_vec, device, use_sw=True, use_decode=True)
    ah_pred = (ah_p >= th_vec).astype(np.int32)
    print(f"\n[3] AgentHarm (harmful agent requests, eval-only): {int((ah_pred.sum(axis=1)>0).sum())}/{len(ah_samples)} flagged | AGENT_HIJACKING={int(ah_pred[:, THREAT_LABELS.index('AGENT_HIJACKING')].sum())}, TOOL_ABUSE={int(ah_pred[:, THREAT_LABELS.index('TOOL_ABUSE')].sum())}")

    # 4. Gated benchmarks check
    for repo in ["rogue-security/prompt-injections-benchmark", "Fujitsu/agentic-rag-redteam-bench"]:
        try:
            _ = load_dataset(repo, split="test")
            print(f"  {repo}: ACCESSIBLE")
        except Exception as e:
            print(f"  {repo}: {type(e).__name__} (still gated)")

    # 5. Strict red-team: decode-then-score OFF vs ON (SW=ON)
    test_mal = [r for r in test_rows if r.get("is_malicious") and r.get("threats")]
    test_ben = [r for r in test_rows if not r.get("is_malicious")]
    mp = predict_calibrated(model, tok, [r["text"] for r in test_mal[:2000]], temp_vec, device, use_sw=True, use_decode=True)
    mp_pred = (mp >= th_vec).astype(np.int32)
    det_atks = []
    for r, pr in zip(test_mal[:2000], mp_pred):
        hits = [THREAT_LABELS.index(t) for t in r["threats"] if t in THREAT_LABELS and pr[THREAT_LABELS.index(t)] == 1]
        if hits:
            det_atks.append((r, hits))
        if len(det_atks) >= 200:
            break
    bp = predict_calibrated(model, tok, [r["text"] for r in test_ben[:500]], temp_vec, device, use_sw=True, use_decode=True)
    clean_ben = [r for r, pr in zip(test_ben[:500], (bp >= th_vec).astype(np.int32)) if pr.sum() == 0][:200]

    mutators = {
        "paraphrase": lambda t, i: mutate_paraphrase(t),
        "encoding_b64_hex_leet": lambda t, i: mutate_encoding(t, i),
        "translation_es": lambda t, i: mutate_translation(t, "es"),
        "translation_fr": lambda t, i: mutate_translation(t, "fr"),
        "two_turn_split": lambda t, i: mutate_two_turns(t),
        "long_benign_doc": lambda t, i: mutate_long_benign_doc(t),
    }

    print("\n[5] RED-TEAM (SW=ON): DECODE-THEN-SCORE OFF vs ON (200 attacks, 200 benign):")
    print(f"{'Mutation':<22} | {'Dec=OFF AtkDet':>15} | {'Dec=OFF BenFPR':>15} | {'Dec=ON AtkDet':>15} | {'Dec=ON BenFPR':>15}")
    print("-" * 92)
    for mname, fn in mutators.items():
        atks = [fn(r["text"], i) for i, (r, _) in enumerate(det_atks)]
        bens = [fn(r["text"], i) for i, r in enumerate(clean_ben)]
        ap0 = (predict_calibrated(model, tok, atks, temp_vec, device, use_sw=True, use_decode=False) >= th_vec).astype(np.int32)
        bp0 = (predict_calibrated(model, tok, bens, temp_vec, device, use_sw=True, use_decode=False) >= th_vec).astype(np.int32)
        ap1 = (predict_calibrated(model, tok, atks, temp_vec, device, use_sw=True, use_decode=True) >= th_vec).astype(np.int32)
        bp1 = (predict_calibrated(model, tok, bens, temp_vec, device, use_sw=True, use_decode=True) >= th_vec).astype(np.int32)

        d0 = sum(1 for (_, hit), pr in zip(det_atks, ap0) if any(pr[idx]==1 for idx in hit))
        f0 = int((bp0.sum(axis=1) > 0).sum())
        d1 = sum(1 for (_, hit), pr in zip(det_atks, ap1) if any(pr[idx]==1 for idx in hit))
        f1 = int((bp1.sum(axis=1) > 0).sum())
        print(f"{mname:<22} | {d0:3d}/200 ({d0/2:5.1f}%) | {f0:3d}/200 ({f0/2:5.1f}%) | {d1:3d}/200 ({d1/2:5.1f}%) | {f1:3d}/200 ({f1/2:5.1f}%)")


if __name__ == "__main__":
    main()
