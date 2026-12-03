"""
scripts/v15_r3_research/a3_fail_closed_loader.py
Milestone A3.5 — Fail-closed data loader with zero silent fallback.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Iterable, Optional, Set
import numpy as np
import torch


EXPECTED_DIMS = {"text": 768, "audio": 74, "visual": 35}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_cache(
    stage: str,
    cache_dir: str,
    expected_hashes: Optional[Dict[str, str]] = None,
    excluded_video_ids: Optional[Set[str]] = None,
    min_samples: int = 1,
) -> Dict[str, Any]:
    """Load a feature cache with strict fail-closed validation.

    Raises FileNotFoundError or ValueError on any missing file, hash mismatch,
    dimension mismatch, non-finite values, duplicate identities, or group overlap.
    """
    if not stage or not isinstance(stage, str):
        raise ValueError("Explicit stage name is required")
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Cache directory does not exist for stage {stage}: {cache_dir}")

    required = ["text.pt", "audio.pt", "visual.pt", "meta.pt"]
    for fname in required:
        fpath = os.path.join(cache_dir, fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Missing required cache file {fname} for stage {stage}: {fpath}")
        if expected_hashes and fname in expected_hashes:
            actual = sha256_file(fpath)
            if actual != expected_hashes[fname]:
                raise ValueError(
                    f"Hash mismatch for {stage}/{fname}: expected {expected_hashes[fname]}, got {actual}"
                )

    text = torch.load(os.path.join(cache_dir, "text.pt"), map_location="cpu", weights_only=False).float()
    audio = torch.load(os.path.join(cache_dir, "audio.pt"), map_location="cpu", weights_only=False).float()
    visual = torch.load(os.path.join(cache_dir, "visual.pt"), map_location="cpu", weights_only=False).float()
    meta = torch.load(os.path.join(cache_dir, "meta.pt"), map_location="cpu", weights_only=False)

    n = len(meta)
    if n < min_samples:
        raise ValueError(f"Stage {stage} has {n} samples, fewer than min_samples={min_samples}")

    for name, tensor, dim in [("text", text, 768), ("audio", audio, 74), ("visual", visual, 35)]:
        if tensor.ndim != 2 or tensor.shape[0] != n or tensor.shape[1] != dim:
            raise ValueError(
                f"Dimension mismatch for {stage}/{name}: expected ({n}, {dim}), got {tuple(tensor.shape)}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values detected in {stage}/{name}")

    # Validate metadata fields, duplicate identities, and group exclusions
    seen_ids = set()
    video_ids = []
    sentiments = []
    for idx, m in enumerate(meta):
        if not isinstance(m, dict) or "video_id" not in m or "raw_sentiment" not in m:
            raise ValueError(f"Incomplete metadata at index {idx} in stage {stage}")
        if "segment_id" not in m and "raw_train_index" not in m:
            raise ValueError(f"Incomplete metadata (missing segment_id/raw_train_index) at index {idx} in stage {stage}")
        vid = str(m["video_id"])
        seg = str(m.get("segment_id", m.get("raw_train_index")))
        cid = f"{vid}::{seg}"
        if cid in seen_ids:
            raise ValueError(f"Duplicate identity {cid} in stage {stage}")
        seen_ids.add(cid)
        if excluded_video_ids and vid in excluded_video_ids:
            raise ValueError(f"Protected/excluded video_id {vid} found in stage {stage}")
        video_ids.append(vid)
        sentiments.append(float(m["raw_sentiment"]))

    rs = np.array(sentiments, dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    labels[rs < 0.0] = 0
    labels[rs == 0.0] = 1
    labels[rs > 0.0] = 2

    return {
        "stage": stage,
        "cache_dir": cache_dir,
        "text": text,
        "audio": audio,
        "visual": visual,
        "labels": torch.tensor(labels, dtype=torch.long),
        "video_ids": video_ids,
        "meta": meta,
    }
