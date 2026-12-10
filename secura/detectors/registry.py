"""Combined detector router merging baseline and Secura scores using config.yaml."""

import concurrent.futures
from typing import Any, Dict, Tuple

from secura.detectors.baseline import BaselineDetector
from secura.detectors.secura import SecuraDetector
from secura.normalize.decoder import decode_for_scoring


class DetectorEnsemble:
    """Routes PROMPT_INJECTION & JAILBREAK to baseline and remaining labels to Secura."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        b_cfg = cfg["detectors"]["baseline"]
        s_cfg = cfg["detectors"]["secura"]

        self.baseline = BaselineDetector(
            model_id=b_cfg["model_id"],
            window_size=int(b_cfg["window_size"]),
            stride=int(b_cfg["stride"]),
            threshold=float(b_cfg["threshold"]),
            device="cuda",
        )
        self.secura = SecuraDetector(
            model_dir=s_cfg["model_dir"],
            window_size=int(s_cfg["window_size"]),
            stride=int(s_cfg["stride"]),
            aggregation=s_cfg["aggregation"],
            device="cuda",
        )
        self.baseline_timeout = float(b_cfg.get("timeout_seconds", 10.0))
        self.secura_timeout = float(s_cfg.get("timeout_seconds", 10.0))
        self.labels_cfg = cfg["labels"]
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def get_thresholds(self) -> Dict[str, float]:
        thresholds = dict(self.secura.thresholds)
        thresholds["PROMPT_INJECTION"] = self.baseline.threshold
        thresholds["JAILBREAK"] = self.baseline.threshold
        return thresholds

    def score(self, text: str) -> Tuple[Dict[str, float], bool, str, bool]:
        """
        Decode once; score ONLY decoded text if >=70% printable, else raw.
        Returns (merged_scores, detector_failed, error_message, encoded_content).
        """
        target_text, encoded_content = decode_for_scoring(text)
        fut_b = self._executor.submit(self.baseline.score, text, target_text)
        fut_s = self._executor.submit(self.secura.score, text, target_text)

        b_scores: Dict[str, float] = {}
        s_scores: Dict[str, float] = {}
        failed = False
        err_msgs = []

        try:
            b_scores = fut_b.result(timeout=self.baseline_timeout)
        except Exception as e:
            failed = True
            err_msgs.append(f"baseline_error: {type(e).__name__}: {e}")

        try:
            s_scores = fut_s.result(timeout=self.secura_timeout)
        except Exception as e:
            failed = True
            err_msgs.append(f"secura_error: {type(e).__name__}: {e}")

        merged: Dict[str, float] = {}
        for lbl, meta in self.labels_cfg.items():
            if meta.get("served_by") == "baseline":
                merged[lbl] = float(b_scores.get(lbl, 0.0))
            else:
                merged[lbl] = float(s_scores.get(lbl, 0.0))

        return merged, failed, "; ".join(err_msgs), encoded_content
