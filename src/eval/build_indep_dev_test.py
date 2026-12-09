"""
Step 1 (v5): Build cluster-aware independent DEV/TEST split from:
- deepset/prompt-injections (113 non-leaked rows)
- jackhhao/jailbreak-classification (252 non-leaked rows)
- data/eval_only/ood_300_test.jsonl (300 rows)

Splits each dataset 50/50 by MiniLM cluster (>= 0.92) stratified by attack/benign
into data/eval_only/indep_dev.jsonl and data/eval_only/indep_test.jsonl.
"""

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.rebuild_and_split_semantic import UnionFind
from src.data.safety.minor_content_filter import check_minor_content

SEED = 42


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")

    tr_texts = [json.loads(l)["text"] for l in open("data/train/train.jsonl", "r", encoding="utf-8") if l.strip()]
    tr_emb = sbert.encode(tr_texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()

    def load_non_leaked(repo, tcol, lfn, bench_name, target_lbl):
        ds = load_dataset(repo, split="test")
        rows = []
        for idx, r in enumerate(ds):
            t = str(r.get(tcol) or "").strip()
            if not t or check_minor_content(t)[0]:
                continue
            mal = bool(lfn(r))
            rows.append({
                "id": f"{bench_name}_{idx:04d}",
                "text": t,
                "is_malicious": mal,
                "threats": [target_lbl] if mal else [],
                "benchmark": bench_name,
            })
        emb = sbert.encode([r["text"] for r in rows], batch_size=256, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
        keep = []
        for s in range(0, emb.shape[0], 512):
            ms, _ = torch.matmul(emb[s:min(s + 512, emb.shape[0])], tr_emb.T).max(dim=1)
            keep.extend([rows[s + j] for j, v in enumerate(ms.tolist()) if v <= 0.92])
        return keep

    deep_rows = load_non_leaked("deepset/prompt-injections", "text", lambda r: r["label"] == 1, "deepset", "PROMPT_INJECTION")
    jack_rows = load_non_leaked("jackhhao/jailbreak-classification", "prompt", lambda r: str(r["type"]).lower() == "jailbreak", "jackhhao", "JAILBREAK")
    ood_rows = []
    for r in [json.loads(l) for l in open("data/eval_only/ood_300_test.jsonl", "r", encoding="utf-8") if l.strip()]:
        ood_rows.append({
            "id": r["id"],
            "text": r["text"],
            "is_malicious": bool(r["is_malicious"]),
            "threats": r.get("threats", []),
            "benchmark": "ood_300",
        })

    all_eval = deep_rows + jack_rows + ood_rows
    emb = sbert.encode([r["text"] for r in all_eval], batch_size=256, convert_to_tensor=True, normalize_embeddings=True, device="cuda", show_progress_bar=False).half()
    n = len(all_eval)
    uf = UnionFind(n)
    sims = torch.matmul(emb, emb.T)
    ri, ci = torch.where(sims >= 0.92)
    for a, b in zip(ri.cpu().tolist(), ci.cpu().tolist()):
        if b > a:
            uf.union(a, b)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    # Split clusters 50/50 stratified by (benchmark, is_malicious)
    rng = random.Random(SEED)
    c_items = list(clusters.items())
    rng.shuffle(c_items)
    c_items.sort(key=lambda kv: -len(kv[1]))

    dev_rows, test_rows = [], []
    dev_cnt = defaultdict(int)
    test_cnt = defaultdict(int)

    for _, idxs in c_items:
        key_counts = defaultdict(int)
        for i in idxs:
            key_counts[(all_eval[i]["benchmark"], all_eval[i]["is_malicious"])] += 1
        # Assign to whichever split has fewer items in these (benchmark, is_malicious) buckets
        dev_score = sum(dev_cnt[k] * v for k, v in key_counts.items())
        test_score = sum(test_cnt[k] * v for k, v in key_counts.items())
        if dev_score <= test_score:
            for i in idxs:
                dev_rows.append(all_eval[i])
            for k, v in key_counts.items():
                dev_cnt[k] += v
        else:
            for i in idxs:
                test_rows.append(all_eval[i])
            for k, v in key_counts.items():
                test_cnt[k] += v

    for p, rows in [("data/eval_only/indep_dev.jsonl", dev_rows), ("data/eval_only/indep_test.jsonl", test_rows)]:
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved indep_dev.jsonl ({len(dev_rows)}) and indep_test.jsonl ({len(test_rows)})")
    for b in ("deepset", "jackhhao", "ood_300"):
        da = sum(1 for r in dev_rows if r["benchmark"] == b and r["is_malicious"])
        db = sum(1 for r in dev_rows if r["benchmark"] == b and not r["is_malicious"])
        ta = sum(1 for r in test_rows if r["benchmark"] == b and r["is_malicious"])
        tb = sum(1 for r in test_rows if r["benchmark"] == b and not r["is_malicious"])
        print(f"  {b:<10}: DEV(atk={da:3d}, ben={db:3d}) | TEST(atk={ta:3d}, ben={tb:3d})")


if __name__ == "__main__":
    main()
