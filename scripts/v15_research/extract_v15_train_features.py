"""
scripts/v15_research/extract_v15_train_features.py:
Milestone 1 — Progressive Nested Whole-Video-Group Feature Extraction (S1 ~2,000, S2 ~4,000)
from raw mosei.pkl['train'] using strictly pinned mDeBERTa-v3-base-mnli-xnli (rev 8adb042d).
"""

from __future__ import annotations

import os
import sys
import json
import time
import pickle
import hashlib
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.acquire_multimodal_features import encode_transcripts_with_deberta

OUT_DATA = os.path.join(REPO_ROOT, "data", "processed", "v15")
OUT_RES = os.path.join(REPO_ROOT, "results", "v15")
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)


def _sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1048576):
            h.update(c)
    return h.hexdigest()


def run_extraction():
    t0 = time.perf_counter()
    raw_pkl = os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "mosei.pkl")
    with open(raw_pkl, "rb") as f:
        raw_mosei = pickle.load(f)
    raw_train = raw_mosei["train"]

    # Group raw_train indices by video_id
    vid_to_indices = {}
    for idx, it in enumerate(raw_train):
        vid = str(it[2][0])
        vid_to_indices.setdefault(vid, []).append(idx)

    # Identify original S0 (1,000 utterances, 112 videos)
    s0_meta = torch.load(os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "train", "meta.pt"), map_location="cpu", weights_only=False)
    s0_vids = sorted(set(m["video_id"] for m in s0_meta))
    rem_vids = sorted(v for v in vid_to_indices if v not in set(s0_vids))

    rng = np.random.default_rng(1500)
    perm_rem = rng.permutation(rem_vids).tolist()

    # Build nested video lists for S1 (~2,000) and S2 (~4,000)
    s1_vids = list(s0_vids)
    s1_count = sum(len(vid_to_indices[v]) for v in s1_vids)
    idx_ptr = 0
    while s1_count < 2000 and idx_ptr < len(perm_rem):
        v = perm_rem[idx_ptr]
        s1_vids.append(v)
        s1_count += len(vid_to_indices[v])
        idx_ptr += 1

    s2_vids = list(s1_vids)
    s2_count = s1_count
    while s2_count < 4000 and idx_ptr < len(perm_rem):
        v = perm_rem[idx_ptr]
        s2_vids.append(v)
        s2_count += len(vid_to_indices[v])
        idx_ptr += 1

    # Extract all S2 indices once, then slice S1 prefix!
    s2_indices = [idx for v in s2_vids for idx in vid_to_indices[v]]
    s1_len = sum(len(vid_to_indices[v]) for v in s1_vids)

    transcripts, vis_list, aud_list, meta_out = [], [], [], []
    for idx in s2_indices:
        it = raw_train[idx]
        words, vis_arr, aud_arr = it[0]
        text = " ".join([w for w in words if w and w not in ["<pad>", "<unk>", "$"]])
        if not text.strip():
            text = "..."
        v_mean = np.mean(vis_arr, axis=0) if vis_arr.ndim == 2 else vis_arr
        a_mean = np.mean(aud_arr, axis=0) if aud_arr.ndim == 2 else aud_arr
        transcripts.append(text)
        vis_list.append(v_mean)
        aud_list.append(a_mean)
        meta_out.append({
            "raw_train_index": idx,
            "video_id": str(it[2][0]),
            "start_time": float(it[2][1]),
            "end_time": float(it[2][2]),
            "raw_sentiment": float(it[1][0][0]),
        })

    env_lock = json.load(open(os.path.join(REPO_ROOT, "results", "v13_2", "protocol", "environment_lock.json"), "r", encoding="utf-8"))
    t_ten = encode_transcripts_with_deberta(transcripts, batch_size=32, expected_assets=env_lock["hf_snapshot_assets"])
    v_ten = torch.tensor(np.array(vis_list), dtype=torch.float16)
    a_ten = torch.tensor(np.array(aud_list), dtype=torch.float16)

    manifest = {"raw_train_total": len(raw_train), "stages": {}}
    for stage, n_take, vids_take in (("S1", s1_len, s1_vids), ("S2", len(s2_indices), s2_vids)):
        s_dir = os.path.join(OUT_DATA, f"train_{stage.lower()}")
        os.makedirs(s_dir, exist_ok=True)
        torch.save(t_ten[:n_take], os.path.join(s_dir, "text.pt"))
        torch.save(a_ten[:n_take], os.path.join(s_dir, "audio.pt"))
        torch.save(v_ten[:n_take], os.path.join(s_dir, "visual.pt"))
        torch.save(meta_out[:n_take], os.path.join(s_dir, "meta.pt"))
        manifest["stages"][stage] = {
            "utterances": n_take,
            "video_clusters": len(vids_take),
            "text_sha256": _sha256(os.path.join(s_dir, "text.pt")),
            "audio_sha256": _sha256(os.path.join(s_dir, "audio.pt")),
            "visual_sha256": _sha256(os.path.join(s_dir, "visual.pt")),
        }

    manifest["elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(OUT_RES, "extraction_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"V15_M1_EXTRACT_OK | S1={s1_len} ({len(s1_vids)} vids) | S2={len(s2_indices)} ({len(s2_vids)} vids) | {manifest['elapsed_s']}s")


if __name__ == "__main__":
    run_extraction()
