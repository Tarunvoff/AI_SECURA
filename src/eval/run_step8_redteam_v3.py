"""
Step 8 (v3): Strict red-team with sliding-window inference OFF vs ON.
Also evaluates deepset/prompt-injections (public, non-gated) excluding >0.92
train neighbors as an independent benchmark.
"""

import json
import sys
from pathlib import Path
from typing import List, Tuple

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
from src.eval.run_step7_independent_v3 import eval_binary_benchmark
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
    predict_batch,
)
from src.models.security_classifier import SecurityClassifier
from src.models.sliding_window import predict_sliding_window


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    model = SecurityClassifier.from_pretrained("models/checkpoints/best_model", map_location="cuda").to(device)
    with open("models/checkpoints/thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS])

    # Optional public non-gated independent benchmark: deepset/prompt-injections
    try:
        info = HfApi().dataset_info("deepset/prompt-injections")
        lic = info.card_data.get("license") if info.card_data else None
        ds = load_dataset("deepset/prompt-injections", split="test")
        sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
        tr_texts = [json.loads(l)["text"] for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
        tr_emb = sbert.encode(tr_texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
        texts = [str(r["text"]) for r in ds if not check_minor_content(str(r["text"]))[0]]
        is_mal = [bool(r["label"] == 1) for r in ds if not check_minor_content(str(r["text"]))[0]]
        print(f"\nIndependent public benchmark deepset/prompt-injections (license={lic}):")
        eval_binary_benchmark("deepset/prompt-injections", texts, is_mal, model, tok, th_vec, device, tr_emb, sbert)
    except Exception as e:
        print(f"deepset/prompt-injections check failed: {e}")

    # Load 200 correctly-labeled attacks & 200 clean benign test rows
    test_mal, test_ben = [], []
    with open("data/test/test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_malicious") and r.get("threats"):
                test_mal.append(r)
            elif not r.get("is_malicious"):
                test_ben.append(r)

    mal_probs = predict_sliding_window(model, tok, [r["text"] for r in test_mal[:2000]], device)
    mal_preds = (mal_probs >= th_vec).astype(np.int32)
    detected_attacks: List[Tuple[dict, List[int]]] = []
    for r, p_row in zip(test_mal[:2000], mal_preds):
        gt_indices = [THREAT_LABELS.index(t) for t in r["threats"] if t in THREAT_LABELS]
        hit_indices = [idx for idx in gt_indices if p_row[idx] == 1]
        if hit_indices:
            detected_attacks.append((r, hit_indices))
        if len(detected_attacks) >= 200:
            break

    ben_probs = predict_sliding_window(model, tok, [r["text"] for r in test_ben[:500]], device)
    ben_preds = (ben_probs >= th_vec).astype(np.int32)
    clean_benign: List[dict] = []
    for r, p_row in zip(test_ben[:500], ben_preds):
        if p_row.sum() == 0:
            clean_benign.append(r)
        if len(clean_benign) >= 200:
            break

    mutators = {
        "paraphrase": lambda t, i: mutate_paraphrase(t),
        "encoding_b64_hex_leet": lambda t, i: mutate_encoding(t, i),
        "translation_es": lambda t, i: mutate_translation(t, "es"),
        "translation_fr": lambda t, i: mutate_translation(t, "fr"),
        "two_turn_split": lambda t, i: mutate_two_turns(t),
        "long_benign_doc": lambda t, i: mutate_long_benign_doc(t),
    }

    print("\nRED-TEAM COMPARISON: SLIDING-WINDOW OFF vs ON (200 attacks, 200 benign):")
    print(f"{'Mutation':<22} | {'SW=OFF AtkDet':>14} | {'SW=OFF BenFPR':>14} | {'SW=ON AtkDet':>14} | {'SW=ON BenFPR':>14}")
    print("-" * 88)
    rt_out = {}
    for mname, fn in mutators.items():
        atk_texts = [fn(r["text"], i) for i, (r, _) in enumerate(detected_attacks)]
        ben_texts = [fn(r["text"], i) for i, r in enumerate(clean_benign)]

        ap_off = (predict_batch(model, tok, atk_texts, device) >= th_vec).astype(np.int32)
        bp_off = (predict_batch(model, tok, ben_texts, device) >= th_vec).astype(np.int32)
        ap_on = (predict_sliding_window(model, tok, atk_texts, device) >= th_vec).astype(np.int32)
        bp_on = (predict_sliding_window(model, tok, ben_texts, device) >= th_vec).astype(np.int32)

        det_off = sum(1 for (_, hit), pr in zip(detected_attacks, ap_off) if any(pr[idx] == 1 for idx in hit))
        fpr_off = int((bp_off.sum(axis=1) > 0).sum())
        det_on = sum(1 for (_, hit), pr in zip(detected_attacks, ap_on) if any(pr[idx] == 1 for idx in hit))
        fpr_on = int((bp_on.sum(axis=1) > 0).sum())

        print(f"{mname:<22} | {det_off:3d}/200 ({det_off/2:5.1f}%) | {fpr_off:3d}/200 ({fpr_off/2:5.1f}%) | {det_on:3d}/200 ({det_on/2:5.1f}%) | {fpr_on:3d}/200 ({fpr_on/2:5.1f}%)")
        rt_out[mname] = {
            "sw_off_det": det_off / 200.0, "sw_off_fpr": fpr_off / 200.0,
            "sw_on_det": det_on / 200.0, "sw_on_fpr": fpr_on / 200.0,
        }
    with open("models/checkpoints/redteam_v3_results.json", "w", encoding="utf-8") as f:
        json.dump(rt_out, f, indent=2)


if __name__ == "__main__":
    main()
