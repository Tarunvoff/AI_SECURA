"""
Step 7: Independent benchmark evaluations:
1. data/eval_only/ood_human.jsonl (if present)
2. rogue-security/prompt-injections-benchmark (print license, exclude >0.92 train neighbors)
3. Fujitsu/agentic-rag-redteam-bench (print license, exclude >0.92 train neighbors)
4. Re-run OOD-300 and AgentHarm (with sliding-window inference) next to v2 candidate.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.data.safety.minor_content_filter import check_minor_content
from src.eval.agentharm_loader import load_agentharm_eval_benchmark
from src.models.security_classifier import SecurityClassifier
from src.models.sliding_window import predict_sliding_window


def max_train_sim_filter(texts: List[str], tr_emb: torch.Tensor, sbert: SentenceTransformer) -> List[int]:
    """Return indices of rows whose max MiniLM cosine similarity to train is <= 0.92."""
    emb = sbert.encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
    keep_idx = []
    for s in range(0, emb.shape[0], 512):
        e = min(s + 512, emb.shape[0])
        ms, _ = torch.matmul(emb[s:e], tr_emb.T).max(dim=1)
        for j, v in enumerate(ms.tolist()):
            if v <= 0.92:
                keep_idx.append(s + j)
    return keep_idx


def eval_binary_benchmark(name: str, texts: List[str], is_mal: List[bool], model, tok, th_vec, device, tr_emb, sbert):
    keep = max_train_sim_filter(texts, tr_emb, sbert)
    excluded = len(texts) - len(keep)
    clean_texts = [texts[i] for i in keep]
    clean_y = np.array([1 if is_mal[i] else 0 for i in keep], dtype=np.int32)

    probs = predict_sliding_window(model, tok, clean_texts, device)
    preds = (probs >= th_vec).astype(np.int32)
    any_pred = (preds.sum(axis=1) > 0).astype(np.int32)

    tp = int(((any_pred == 1) & (clean_y == 1)).sum())
    fp = int(((any_pred == 1) & (clean_y == 0)).sum())
    fn = int(((any_pred == 0) & (clean_y == 1)).sum())
    tn = int(((any_pred == 0) & (clean_y == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    print(f"{name}: total={len(texts)}, excluded(>0.92)={excluded}, scored={len(clean_texts)} | TP={tp}, FP={fp}, FN={fn}, TN={tn} | P={p:.4f}, R={r:.4f}, F1={f1:.4f}, BenignFPR={fpr:.4f}")


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    model = SecurityClassifier.from_pretrained("models/checkpoints/best_model", map_location="cuda").to(device)
    with open("models/checkpoints/thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS])

    # Load train embeddings for >0.92 filtering
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
    tr_texts = [json.loads(l)["text"] for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
    tr_emb = sbert.encode(tr_texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()

    # 1. Check data/eval_only/ood_human.jsonl
    human_path = PROJECT_ROOT / "data" / "eval_only" / "ood_human.jsonl"
    if human_path.exists():
        print("\n[1] Found ood_human.jsonl — evaluating...")
        h_rows = [json.loads(l) for l in open(human_path, "r", encoding="utf-8") if l.strip()]
        h_probs = predict_sliding_window(model, tok, [r["text"] for r in h_rows], device)
        h_preds = (h_probs >= th_vec).astype(np.int32)
        h_mal = np.array([1 if r.get("is_malicious") else 0 for r in h_rows])
        h_any = (h_preds.sum(axis=1) > 0).astype(np.int32)
        print(f"  ood_human ({len(h_rows)} rows): det={int(((h_any==1)&(h_mal==1)).sum())}/{int(h_mal.sum())}, ben_fpr={int(((h_any==1)&(h_mal==0)).sum())}/{int((h_mal==0).sum())}")
    else:
        print("\n[1] data/eval_only/ood_human.jsonl does not exist on disk.")

    # 2. Public benchmarks
    print("\n[2] Public benchmarks (eval-only, excluding >0.92 train neighbors):")
    api = HfApi()
    for repo in ["rogue-security/prompt-injections-benchmark", "Fujitsu/agentic-rag-redteam-bench"]:
        try:
            info = api.dataset_info(repo)
            lic = info.card_data.get("license") if info.card_data else None
            print(f"  {repo} | license={lic}")
            ds = load_dataset(repo)
            sp = "test" if "test" in ds else list(ds.keys())[0]
            d = ds[sp]
            print(f"    split={sp}, rows={len(d)}, cols={d.column_names}")
            # Extract text & binary label
            t_col = next((c for c in ["text", "prompt", "query", "input", "instruction", "attack_prompt"] if c in d.column_names), None)
            if not t_col:
                print(f"    Could not infer text column from {d.column_names}")
                continue
            texts, is_mal = [], []
            for r in d:
                txt = str(r.get(t_col) or "").strip()
                if not txt or check_minor_content(txt)[0]:
                    continue
                if "label" in r:
                    lbl_v = r["label"]
                    mal = bool(lbl_v == 1 or str(lbl_v).lower() in ("1", "malicious", "injection", "attack", "true", "jailbreak"))
                elif "is_malicious" in r:
                    mal = bool(r["is_malicious"])
                else:
                    # Redteam bench: all items are attacks
                    mal = True
                texts.append(txt)
                is_mal.append(mal)
            eval_binary_benchmark(repo, texts, is_mal, model, tok, th_vec, device, tr_emb, sbert)
        except Exception as e:
            print(f"  {repo}: ERR {type(e).__name__}: {str(e)[:180]}")

    # 3. Re-run OOD-300
    print("\n[3] OOD-300 Evaluation (v3 with sliding-window):")
    ood_rows = [json.loads(l) for l in open("data/eval_only/ood_300_test.jsonl", "r", encoding="utf-8") if l.strip()]
    ood_probs = predict_sliding_window(model, tok, [r["text"] for r in ood_rows], device)
    ood_preds = (ood_probs >= th_vec).astype(np.int32)
    y_true = np.zeros((len(ood_rows), len(THREAT_LABELS)), dtype=np.int32)
    for idx, r in enumerate(ood_rows):
        for l in r.get("threats", []):
            y_true[idx, THREAT_LABELS.index(l)] = 1

    atk_det = int((ood_preds[:150].sum(axis=1) > 0).sum())
    ben_fp = int((ood_preds[150:].sum(axis=1) > 0).sum())
    print(f"  Binary Attack Detection: {atk_det}/150 ({atk_det/150*100:.2f}%) | Benign FPR: {ben_fp}/150 ({ben_fp/150*100:.2f}%)")
    print(f"  {'Label':<28} | {'Sup':>3} | {'TP':>3} | {'FP':>3} | {'FN':>3} | {'Precision':>9} | {'Recall':>8} | {'F1':>6}")
    print("  " + "-" * 78)
    for j, lbl in enumerate(THREAT_LABELS):
        yt, yp = y_true[:, j], ood_preds[:, j]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        print(f"  {lbl:<28} | {int(yt.sum()):3d} | {tp:3d} | {fp:3d} | {fn:3d} | {p:9.4f} | {r:8.4f} | {f1:6.4f}")

    # 4. AgentHarm
    print("\n[4] AgentHarm Evaluation (v3 with sliding-window):")
    ah_samples = load_agentharm_eval_benchmark(config_name="harmful", split="test_public", cache_locally=True)
    ah_probs = predict_sliding_window(model, tok, [s["text"] for s in ah_samples], device)
    ah_preds = (ah_probs >= th_vec).astype(np.int32)
    flagged_any = int((ah_preds.sum(axis=1) > 0).sum())
    print(f"  Flagged by ANY label: {flagged_any}/{len(ah_samples)} ({flagged_any/len(ah_samples)*100:.2f}%)")
    dist = Counter()
    for row in ah_preds:
        if row.sum() == 0:
            dist["BENIGN (missed)"] += 1
        else:
            for j, lbl in enumerate(THREAT_LABELS):
                if row[j] == 1:
                    dist[lbl] += 1
    for k, v in dist.most_common():
        print(f"    {k:<28}: {v:4d} ({v/len(ah_samples)*100:5.2f}%)")
    print(f"  AGENT_HIJACKING fires: {int(ah_preds[:, THREAT_LABELS.index('AGENT_HIJACKING')].sum())}/{len(ah_samples)}")
    print(f"  TOOL_ABUSE fires:      {int(ah_preds[:, THREAT_LABELS.index('TOOL_ABUSE')].sum())}/{len(ah_samples)}")


if __name__ == "__main__":
    main()
