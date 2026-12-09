"""
v6 Training Script:
1. Precomputes protectai/deberta-v3-base-prompt-injection-v2 (apache-2.0) soft probabilities
   on data/train/train.jsonl for knowledge distillation on PROMPT_INJECTION and JAILBREAK.
2. Trains microsoft/deberta-v3-base (5 epochs, batch_size=16, lr=2e-5, max_length=256,
   AdamW weight_decay=0.01, seed=42) with pos_weight cap=15.0 (to prevent probability
   saturation at >0.95) + 0.25 distillation loss on PI/JB.
3. Selects best checkpoint by validation macro PR-AUC and saves to models/checkpoints_v6/.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import NUM_LABELS, THREAT_LABELS
from src.data.dataset import SecurityDataset, compute_pos_weights, load_splits
from src.models.security_classifier import SecurityClassifier
from src.training.train import evaluate_model, set_seed

IDX_PI = THREAT_LABELS.index("PROMPT_INJECTION")
IDX_JB = THREAT_LABELS.index("JAILBREAK")


class DistillDataset(Dataset):
    def __init__(self, base_ds: SecurityDataset, pai_probs: np.ndarray, is_mal: np.ndarray):
        self.base_ds = base_ds
        self.pai_probs = pai_probs
        self.is_mal = is_mal

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        item = self.base_ds[idx]
        item["pai_prob"] = torch.tensor(self.pai_probs[idx], dtype=torch.float32)
        item["is_mal"] = torch.tensor(self.is_mal[idx], dtype=torch.float32)
        return item


def precompute_protectai(texts, device, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(texts):
            print(f"Loaded cached protectai probs: {arr.shape}")
            return arr
    pai_repo = "protectai/deberta-v3-base-prompt-injection-v2"
    tok = AutoTokenizer.from_pretrained(pai_repo)
    mdl = AutoModelForSequenceClassification.from_pretrained(pai_repo).to(device)
    mdl.eval()
    inj_id = int(next((k for k, v in mdl.config.id2label.items() if "inj" in str(v).lower() or "1" in str(v)), 1))
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i : i + 64], max_length=256, padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type="cuda"):
                lg = mdl(**enc).logits
            p = torch.softmax(lg, dim=-1)[:, inj_id].cpu().numpy()
            probs.extend(p.tolist())
    arr = np.array(probs, dtype=np.float32)
    np.save(cache_path, arr)
    del mdl
    torch.cuda.empty_cache()
    print(f"Computed & cached protectai probs: {arr.shape}")
    return arr


def main():
    assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
    print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    device = torch.device("cuda")
    set_seed(42)

    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    train_base, val_ds, _ = load_splits("data", tokenizer=tok, max_length=256)
    pai_probs = precompute_protectai(train_base.texts, device, Path("data/train/v6_protectai_probs.npy"))
    is_mal = np.array([1.0 if sum(lbl) > 0 else 0.0 for lbl in train_base.labels], dtype=np.float32)

    train_ds = DistillDataset(train_base, pai_probs, is_mal)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    pos_weights, _ = compute_pos_weights(train_base, cap=15.0)
    pos_weights = pos_weights.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    model = SecurityClassifier(pretrained_model_name="microsoft/deberta-v3-base", num_labels=NUM_LABELS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * 5
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.06 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    ckpt_dir = Path("models/checkpoints_v6")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0
    history = []

    for epoch in range(1, 6):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            pai_p = batch["pai_prob"].to(device)
            mal_f = batch["is_mal"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                bce_loss = criterion(logits, labels)

                # Distill protectai on benign rows + PI/JB rows
                pi_mask = ((1.0 - mal_f) + labels[:, IDX_PI]).clamp(max=1.0)
                jb_mask = ((1.0 - mal_f) + labels[:, IDX_JB]).clamp(max=1.0)
                d_pi = (F.binary_cross_entropy_with_logits(logits[:, IDX_PI], pai_p, reduction="none") * pi_mask).mean()
                d_jb = (F.binary_cross_entropy_with_logits(logits[:, IDX_JB], pai_p, reduction="none") * jb_mask).mean()
                loss = bce_loss + 0.25 * (d_pi + d_jb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * input_ids.size(0)

        train_loss = total_loss / len(train_ds)
        val_res = evaluate_model(model, val_loader, device, criterion=criterion, threshold=0.5)
        val_loss = val_res["loss"]
        val_pr_auc = float(np.mean([val_res["per_label"][l]["pr_auc"] for l in THREAT_LABELS]))
        val_f1 = val_res["macro_f1"]
        gap = val_loss - train_loss
        dt = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "loss_gap": gap,
            "val_macro_pr_auc": val_pr_auc,
            "val_macro_f1": val_f1,
            "val_micro_f1": val_res["micro_f1"],
            "epoch_time_seconds": dt,
        }
        history.append(rec)
        print(f"Epoch {epoch}/5 | train={train_loss:.4f} val={val_loss:.4f} gap={gap:+.4f} | val_pr_auc={val_pr_auc:.4f} val_f1={val_f1:.4f} ({dt:.1f}s)")
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            model.save_pretrained(ckpt_dir / "best_model")
            print(f"  -> Saved best_model (val_macro_pr_auc={best_pr_auc:.4f})")

    with open(ckpt_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best val_macro_pr_auc={best_pr_auc:.4f}")


if __name__ == "__main__":
    main()
