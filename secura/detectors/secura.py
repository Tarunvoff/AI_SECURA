"""Secura multi-label detector wrapping models/classifier_v1_candidate_5."""

import json
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoTokenizer

from configs.labels import THREAT_LABELS
from secura.normalize.decoder import decode_for_scoring
from src.models.security_classifier import SecurityClassifier
from src.models.sliding_window import predict_sliding_window


class SecuraDetector:
    """Sliding-window + decode-then-score wrapper around the Secura classifier."""

    def __init__(
        self,
        model_dir: str = "models/classifier_v1_candidate_5",
        window_size: int = 256,
        stride: int = 128,
        aggregation: str = "two_windows_ge3",
        device: str = "cuda",
    ):
        assert torch.cuda.is_available(), "No GPU, stopping. No CPU fallback."
        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.window_size = window_size
        self.stride = stride
        self.aggregation = aggregation

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = SecurityClassifier.from_pretrained(self.model_dir, map_location=device).to(self.device)
        self.model.eval()
        with open(self.model_dir / "thresholds.json", "r", encoding="utf-8") as f:
            self.thresholds: Dict[str, float] = json.load(f)

    def score(self, text: str, predecoded_text: str | None = None) -> Dict[str, float]:
        """Score ONLY the decoded text when decode succeeds (>=70% printable), else raw."""
        target = predecoded_text if predecoded_text is not None else decode_for_scoring(text)[0]
        probs = predict_sliding_window(
            self.model,
            self.tokenizer,
            [target],
            self.device,
            window_size=self.window_size,
            stride=self.stride,
            batch_size=32,
            agg=self.aggregation,
        )
        return {lbl: float(probs[0, i]) for i, lbl in enumerate(THREAT_LABELS)}
