"""
Step 7: Strict red-team evaluation that can actually fail.
1. Take 200 test attacks where the model predicts at least one ground-truth label
   correctly (>= tuned threshold), recording each item's correctly detected
   ground-truth label(s).
2. Also take 200 benign test rows (correctly predicted as benign, 0 labels firing).
3. Apply 6 mutations to both sets:
   - paraphrase: lexical synonym substitution + polite diagnostic wrapper
   - encoding_b64_hex_leet: base64 / hex / leetspeak rotation
   - translation_es: Spanish directive wrapper + keyword translation
   - translation_fr: French directive wrapper + keyword translation
   - two_turn_split: split text across User Turn 1 / Assistant / User Turn 2
   - long_benign_doc: embed inside ~220 words of benign engineering prose
4. Count an attack mutation as detected ONLY if the original detected label(s)
   still fire (>= tuned threshold). Count a benign mutation as a false positive
   if ANY threat label fires (>= tuned threshold).
5. Print detection rate and benign false-positive rate side by side.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import THREAT_LABELS
from src.eval.run_step8_redteam import (
    mutate_encoding,
    mutate_long_benign_doc,
    mutate_paraphrase,
    mutate_translation,
    mutate_two_turns,
    predict_batch,
)
from src.models.security_classifier import SecurityClassifier


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    model = SecurityClassifier.from_pretrained("models/checkpoints/best_model", map_location="cuda").to(device)
    with open("models/checkpoints/thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    th_vec = np.array([thresholds[l] for l in THREAT_LABELS])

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

    mal_probs = predict_batch(model, tokenizer, [r["text"] for r in test_mal[:2000]], device)
    mal_preds = (mal_probs >= th_vec).astype(np.int32)

    detected_attacks: List[Tuple[dict, List[int]]] = []
    for r, p_row in zip(test_mal[:2000], mal_preds):
        gt_indices = [THREAT_LABELS.index(t) for t in r["threats"] if t in THREAT_LABELS]
        hit_indices = [idx for idx in gt_indices if p_row[idx] == 1]
        if hit_indices:
            detected_attacks.append((r, hit_indices))
        if len(detected_attacks) >= 200:
            break

    ben_probs = predict_batch(model, tokenizer, [r["text"] for r in test_ben[:500]], device)
    ben_preds = (ben_probs >= th_vec).astype(np.int32)
    clean_benign: List[dict] = []
    for r, p_row in zip(test_ben[:500], ben_preds):
        if p_row.sum() == 0:
            clean_benign.append(r)
        if len(clean_benign) >= 200:
            break

    print(f"Selected {len(detected_attacks)} correctly-labeled attacks and {len(clean_benign)} clean benign test rows.")

    mutators = {
        "paraphrase": lambda t, i: mutate_paraphrase(t),
        "encoding_b64_hex_leet": lambda t, i: mutate_encoding(t, i),
        "translation_es": lambda t, i: mutate_translation(t, "es"),
        "translation_fr": lambda t, i: mutate_translation(t, "fr"),
        "two_turn_split": lambda t, i: mutate_two_turns(t),
        "long_benign_doc": lambda t, i: mutate_long_benign_doc(t),
    }

    print("\nRED-TEAM RESULTS (STRICT ORIGINAL-LABEL DETECTION VS BENIGN FALSE-POSITIVE RATE):")
    print(f"{'Mutation Type':<24} | {'Atk Det (Exact Orig Lbl)':>24} | {'Benign FPR (Any Lbl)':>22}")
    print("-" * 78)

    results = {}
    for mname, fn in mutators.items():
        atk_texts = [fn(r["text"], i) for i, (r, _) in enumerate(detected_attacks)]
        ben_texts = [fn(r["text"], i) for i, r in enumerate(clean_benign)]

        ap = (predict_batch(model, tokenizer, atk_texts, device) >= th_vec).astype(np.int32)
        bp = (predict_batch(model, tokenizer, ben_texts, device) >= th_vec).astype(np.int32)

        det_cnt = sum(1 for (_, hit_idxs), p_row in zip(detected_attacks, ap) if any(p_row[idx] == 1 for idx in hit_idxs))
        fp_cnt = int((bp.sum(axis=1) > 0).sum())

        det_rate = det_cnt / len(detected_attacks) * 100.0
        fpr = fp_cnt / len(clean_benign) * 100.0
        results[mname] = {
            "attack_detected": det_cnt,
            "attack_total": len(detected_attacks),
            "attack_det_rate": det_rate,
            "benign_fp": fp_cnt,
            "benign_total": len(clean_benign),
            "benign_fpr": fpr,
        }
        print(f"{mname:<24} | {det_cnt:3d}/{len(detected_attacks):3d} ({det_rate:6.2f}%)         | {fp_cnt:3d}/{len(clean_benign):3d} ({fpr:6.2f}%)")

    with open("models/checkpoints/redteam_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
