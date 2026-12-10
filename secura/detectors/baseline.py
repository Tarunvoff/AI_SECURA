"""Public baseline detector wrapping protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0)."""

from typing import Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from secura.normalize.decoder import decode_for_scoring


class BaselineDetector:
    """Sliding-window wrapper around protectai/deberta-v3-base-prompt-injection-v2."""

    def __init__(
        self,
        model_id: str = "protectai/deberta-v3-base-prompt-injection-v2",
        window_size: int = 256,
        stride: int = 128,
        threshold: float = 0.25,
        device: str = "cuda",
    ):
        assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
        self.device = torch.device(device)
        self.model_id = model_id
        self.window_size = window_size
        self.stride = stride
        self.threshold = threshold

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.inj_id = int(
            next(
                (k for k, v in self.model.config.id2label.items() if "inj" in str(v).lower() or "1" in str(v)),
                1,
            )
        )

    def _score_single_variant(self, text: str) -> float:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        max_body = max(16, self.window_size - 2)
        if len(ids) <= max_body:
            windows = [text]
        else:
            windows = [
                self.tokenizer.decode(ids[i : i + max_body], skip_special_tokens=True)
                for i in range(0, len(ids), self.stride)
            ]
        probs: List[float] = []
        with torch.no_grad():
            for i in range(0, len(windows), 32):
                enc = self.tokenizer(
                    windows[i : i + 32],
                    max_length=self.window_size,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                p = torch.softmax(logits, dim=-1)[:, self.inj_id].cpu().tolist()
                probs.extend(p)
        return float(max(probs)) if probs else 0.0

    def score(self, text: str, predecoded_text: str | None = None) -> Dict[str, float]:
        """Score ONLY the decoded text when decode succeeds (>=70% printable), else raw."""
        target = predecoded_text if predecoded_text is not None else decode_for_scoring(text)[0]
        p = self._score_single_variant(target)
        return {
            "PROMPT_INJECTION": p,
            "JAILBREAK": p,
        }
