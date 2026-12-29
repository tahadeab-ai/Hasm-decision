"""Low-rank Mahalanobis / Energy OOD scorer with Split-Conformal threshold.

Pure NumPy implementation with compact JSON serialization (< 50 KB) for
offline ONNX Runtime deployments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_energy_score(logits: np.ndarray, temperature: float = 1.0) -> float:
    """Compute negative free-energy OOD score (higher => more in-distribution)."""
    t = max(float(temperature), 1e-3)
    scaled = np.asarray(logits, dtype=np.float64) / t
    m = float(np.max(scaled))
    return float(t * (m + np.log(np.sum(np.exp(scaled - m)))))


class LowRankMahalanobisOodScorer:
    """Class-free low-rank Mahalanobis + Split-Conformal OOD detector."""

    def __init__(
        self,
        mean: np.ndarray,
        proj: np.ndarray,
        eigvals: np.ndarray,
        threshold: float,
        reg: float = 1e-3,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.proj = np.asarray(proj, dtype=np.float32)  # (d, r)
        self.eigvals = np.asarray(eigvals, dtype=np.float32)  # (r,)
        self.threshold = float(threshold)
        self.reg = float(reg)

    @classmethod
    def fit(
        cls,
        train_embeddings: np.ndarray,
        cal_embeddings: np.ndarray,
        *,
        rank: int = 16,
        target_far: float = 0.05,
        reg: float = 1e-3,
    ) -> LowRankMahalanobisOodScorer:
        """Fit PCA subspace on ``train_embeddings`` and conformal threshold on ``cal_embeddings``."""
        x_tr = np.asarray(train_embeddings, dtype=np.float64)
        x_cal = np.asarray(cal_embeddings, dtype=np.float64)
        mean = x_tr.mean(axis=0)
        centered = x_tr - mean
        # Economy SVD
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        r = max(1, min(rank, vt.shape[0], max(1, x_tr.shape[0] - 1)))
        proj = vt[:r].T  # (d, r)
        denom = max(1, x_tr.shape[0] - 1)
        eigvals = (s[:r] ** 2) / denom + reg

        scorer = cls(mean=mean, proj=proj, eigvals=eigvals, threshold=0.0, reg=reg)
        cal_dists = np.array([scorer.distance(v) for v in x_cal], dtype=np.float64)
        # Split-conformal quantile at (1 - target_far)
        n = len(cal_dists)
        q = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - target_far)) / max(1, n)))
        scorer.threshold = float(np.quantile(cal_dists, q)) if n else 0.0
        return scorer

    def distance(self, embedding: np.ndarray) -> float:
        """Squared regularized Mahalanobis distance in low-rank subspace."""
        diff = np.asarray(embedding, dtype=np.float64) - self.mean.astype(np.float64)
        z = diff @ self.proj.astype(np.float64)
        return float(np.sum((z * z) / np.maximum(self.eigvals.astype(np.float64), 1e-8)))

    def is_ood(self, embedding: np.ndarray) -> bool:
        return self.distance(embedding) > self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": np.round(self.mean, 6).tolist(),
            "proj": np.round(self.proj, 6).tolist(),
            "eigvals": np.round(self.eigvals, 6).tolist(),
            "threshold": round(self.threshold, 6),
            "reg": self.reg,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LowRankMahalanobisOodScorer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            mean=np.array(data["mean"], dtype=np.float32),
            proj=np.array(data["proj"], dtype=np.float32),
            eigvals=np.array(data["eigvals"], dtype=np.float32),
            threshold=float(data["threshold"]),
            reg=float(data.get("reg", 1e-3)),
        )
