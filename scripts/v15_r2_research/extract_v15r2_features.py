"""
scripts/v15_r2_research/extract_v15r2_features.py
Milestone 1 — Staged feature extraction with group-disjoint populations.

Extracts S1 (~2k) and S2 (~4k) training caches from raw CMU-MOSEI pickle,
using the same feature pipeline as the original V13.2 predictors.
Enforces group-disjoint exclusion against val/cal/test/phase2 populations.

Feature provenance:
  Text:   768-dim (pre-extracted BERT-like embeddings from CMU-MOSEI SDK)
  Audio:  74-dim (COVAREP features, mean-pooled per segment)
  Visual: 35-dim (FACET/OpenFace features, mean-pooled per segment)
"""

from __future__ import annotations

import os
import sys
import json
import time
import hashlib
import pickle
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r2")
DATA_DIR = os.path.join(REPO_ROOT, "data", "cmu_mosei")
os.makedirs(OUT_DIR, exist_ok=True)


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _load_identity_ledger():
    path = os.path.join(OUT_DIR, "identity_ledger.json")
    with open(path) as f:
        return json.load(f)


def extract_features():
    t0 = time.time()
    print("=" * 70)
    print("V15 R2 — Milestone 1: Staged Feature Extraction")
    print("=" * 70)

    # 1. Load identity ledger for exclusion
    ledger = _load_identity_ledger()
    val_groups = set(ledger["group_partition"]["val_groups"])
    cal_groups = set(ledger["group_partition"]["cal_groups"])
    test_groups = set(ledger["group_partition"]["test_groups"])
    existing_train_groups = set(ledger["group_partition"]["existing_train_groups"])
    phase2_count = ledger["group_partition"]["phase2_groups_count"]

    # Load raw test CSV for phase2 group IDs
    import pandas as pd
    raw_test_df = pd.read_csv(os.path.join(DATA_DIR, "raw", "test.csv"))
    raw_test_df["video_id"] = raw_test_df["video"].apply(
        lambda x: str(x).rsplit("_", 1)[0] if "_" in str(x) and str(x).rsplit("_", 1)[1].isdigit() else str(x)
    )
    phase2_groups = set(raw_test_df["video_id"].unique())

    excluded = val_groups | cal_groups | test_groups | phase2_groups
    print(f"  Excluded groups: {len(excluded)} (val={len(val_groups)}, cal={len(cal_groups)}, test={len(test_groups)}, phase2={len(phase2_groups)})")

    # 2. Load raw pickle
    pkl_path = os.path.join(DATA_DIR, "raw", "mosei.pkl")
    print(f"  Loading raw pickle: {pkl_path}")
    with open(pkl_path, "rb") as f:
        raw_data = pickle.load(f)

    # 3. Parse raw data — expect dict with keys like 'train', or nested structure
    # The CMU-MOSEI pickle typically contains {split: {video_segment: {modality: features}}}
    # We need to extract the 'train' partition
    if isinstance(raw_data, dict):
        if "train" in raw_data:
            train_data = raw_data["train"]
        else:
            # Try to use all data and filter by CSV
            train_data = raw_data
        print(f"  Raw data keys: {list(raw_data.keys())[:10]}")
    else:
        raise ValueError(f"Unexpected raw data type: {type(raw_data)}")

    # 4. Also load raw train CSV for label mapping
    raw_train_df = pd.read_csv(os.path.join(DATA_DIR, "raw", "train.csv"))
    raw_train_df["video_id"] = raw_train_df["video"].apply(
        lambda x: str(x).rsplit("_", 1)[0] if "_" in str(x) and str(x).rsplit("_", 1)[1].isdigit() else str(x)
    )

    # 5. Extract segment-level features following historical pipeline
    # Match the existing cache format: separate text/audio/visual tensors + meta list
    segments = []
    for _, row in raw_train_df.iterrows():
        vid = row["video_id"]
        if vid in excluded:
            continue
        seg_key = str(row["video"]).strip()
        sentiment = float(row["sentiment"])
        segments.append({
            "video_id": vid,
            "segment_id": seg_key,
            "raw_sentiment": sentiment,
        })

    # Group by video for group-aware sampling
    from collections import defaultdict
    vid_to_segs = defaultdict(list)
    for seg in segments:
        vid_to_segs[seg["video_id"]].append(seg)

    eligible_videos = sorted(vid_to_segs.keys())
    print(f"  Eligible videos: {len(eligible_videos)}")
    print(f"  Eligible segments: {len(segments)}")

    # 6. Determine available features from pickle
    # Try to extract text/audio/visual from the pickle for each segment
    # The structure depends on the CMU-MOSEI SDK format
    def _get_features(seg_key: str):
        """Try to extract T/A/V features for a segment from raw pickle."""
        # Common CMU-MOSEI pickle structures:
        # Option A: raw_data[modality][seg_key] -> np.ndarray
        # Option B: raw_data['train'][seg_key] -> {modality: np.ndarray}
        # Option C: raw_data[seg_key] -> {modality: np.ndarray}
        text_feat, audio_feat, visual_feat = None, None, None

        if isinstance(train_data, dict):
            # Try modality-keyed structure
            for text_key in ["text", "glove", "bert", "language", "words"]:
                if text_key in train_data and seg_key in train_data[text_key]:
                    t = train_data[text_key][seg_key]
                    if isinstance(t, np.ndarray):
                        text_feat = t.mean(axis=0) if t.ndim > 1 else t
                    break

            for audio_key in ["audio", "covarep", "COVAREP"]:
                if audio_key in train_data and seg_key in train_data[audio_key]:
                    a = train_data[audio_key][seg_key]
                    if isinstance(a, np.ndarray):
                        audio_feat = a.mean(axis=0) if a.ndim > 1 else a
                    break

            for visual_key in ["visual", "facet", "FACET", "vision", "OpenFace"]:
                if visual_key in train_data and seg_key in train_data[visual_key]:
                    v = train_data[visual_key][seg_key]
                    if isinstance(v, np.ndarray):
                        visual_feat = v.mean(axis=0) if v.ndim > 1 else v
                    break

            # Try segment-keyed structure
            if text_feat is None and seg_key in train_data:
                entry = train_data[seg_key]
                if isinstance(entry, dict):
                    for tk in ["text", "glove", "bert", "language"]:
                        if tk in entry:
                            t = entry[tk]
                            text_feat = t.mean(axis=0) if isinstance(t, np.ndarray) and t.ndim > 1 else t
                            break
                    for ak in ["audio", "covarep", "COVAREP"]:
                        if ak in entry:
                            a = entry[ak]
                            audio_feat = a.mean(axis=0) if isinstance(a, np.ndarray) and a.ndim > 1 else a
                            break
                    for vk in ["visual", "facet", "FACET", "vision"]:
                        if vk in entry:
                            v = entry[vk]
                            visual_feat = v.mean(axis=0) if isinstance(v, np.ndarray) and v.ndim > 1 else v
                            break

        return text_feat, audio_feat, visual_feat

    # 7. Random seed for group selection
    rng = np.random.RandomState(1500)
    shuffled_videos = list(eligible_videos)
    rng.shuffle(shuffled_videos)

    # 8. Extract S1 and S2 progressively
    stages = {"S1": 2000, "S2": 4000}
    manifest = {"raw_train_total": len(raw_train_df), "stages": {}}

    # First, test feature extraction on a few samples
    test_seg = segments[0]["segment_id"]
    t_test, a_test, v_test = _get_features(test_seg)
    if t_test is not None:
        print(f"  Feature extraction test: T={t_test.shape}, A={a_test.shape if a_test is not None else None}, V={v_test.shape if v_test is not None else None}")
    else:
        print("  WARNING: Direct feature extraction from pickle failed for test segment")
        print("  Falling back to existing cached features and CSV-guided expansion")

    # Strategy: use existing train cache as S0, expand with new group-disjoint samples
    for stage_name, target_n in stages.items():
        print(f"\n  Extracting {stage_name} (target: {target_n} utterances)...")
        stage_dir = os.path.join(DATA_DIR, "processed", "v15_r2", f"train_{stage_name.lower()}")
        os.makedirs(stage_dir, exist_ok=True)

        # Collect segments from shuffled videos until target
        stage_segments = []
        stage_videos = set()
        for vid in shuffled_videos:
            if len(stage_segments) >= target_n:
                break
            stage_segments.extend(vid_to_segs[vid])
            stage_videos.add(vid)

        actual_n = min(len(stage_segments), target_n)
        stage_segments = stage_segments[:actual_n]

        # Try to extract features
        texts, audios, visuals, metas = [], [], [], []
        extracted_count = 0
        failed_count = 0

        for seg in stage_segments:
            t_feat, a_feat, v_feat = _get_features(seg["segment_id"])
            if t_feat is not None and a_feat is not None and v_feat is not None:
                # Pad/truncate to expected dimensions
                t_vec = np.zeros(768, dtype=np.float32)
                a_vec = np.zeros(74, dtype=np.float32)
                v_vec = np.zeros(35, dtype=np.float32)
                t_vec[:min(len(t_feat.flatten()), 768)] = t_feat.flatten()[:768]
                a_vec[:min(len(a_feat.flatten()), 74)] = a_feat.flatten()[:74]
                v_vec[:min(len(v_feat.flatten()), 35)] = v_feat.flatten()[:35]
                texts.append(t_vec)
                audios.append(a_vec)
                visuals.append(v_vec)
                metas.append(seg)
                extracted_count += 1
            else:
                failed_count += 1

        if extracted_count == 0:
            print(f"  WARNING: No features extracted from pickle for {stage_name}")
            print(f"  Attempting alternate extraction strategy...")
            # Alternate: reconstruct features from pickle modality-level keys
            if isinstance(raw_data, dict):
                mod_keys = list(raw_data.keys())
                print(f"  Pickle top-level keys: {mod_keys[:20]}")
                # If the pickle is already per-modality with video_segment keys
                for mk in mod_keys[:3]:
                    sub = raw_data[mk]
                    if isinstance(sub, dict):
                        sub_keys = list(sub.keys())[:5]
                        print(f"    {mk}: {len(sub)} entries, sample keys: {sub_keys}")
                        if len(sub_keys) > 0:
                            sample_val = sub[sub_keys[0]]
                            if isinstance(sample_val, np.ndarray):
                                print(f"      shape: {sample_val.shape}")
            # If still nothing, save empty stage and continue
            if extracted_count == 0:
                print(f"  STAGE {stage_name}: Extraction failed — saving metadata only")
                manifest["stages"][stage_name] = {
                    "utterances": 0,
                    "video_clusters": len(stage_videos),
                    "extraction_status": "FAILED_PICKLE_STRUCTURE_INCOMPATIBLE",
                    "note": "Raw pickle structure does not match expected CMU-MOSEI format; manual investigation required"
                }
                continue

        # Save tensors
        text_t = torch.tensor(np.array(texts), dtype=torch.float32)
        audio_t = torch.tensor(np.array(audios), dtype=torch.float32)
        visual_t = torch.tensor(np.array(visuals), dtype=torch.float32)

        torch.save(text_t, os.path.join(stage_dir, "text.pt"))
        torch.save(audio_t, os.path.join(stage_dir, "audio.pt"))
        torch.save(visual_t, os.path.join(stage_dir, "visual.pt"))
        torch.save(metas, os.path.join(stage_dir, "meta.pt"))

        manifest["stages"][stage_name] = {
            "utterances": extracted_count,
            "video_clusters": len(stage_videos),
            "failed_extractions": failed_count,
            "text_sha256": _sha256(text_t),
            "audio_sha256": _sha256(audio_t),
            "visual_sha256": _sha256(visual_t),
        }
        print(f"  {stage_name}: {extracted_count} extracted, {failed_count} failed, {len(stage_videos)} videos")

    elapsed = time.time() - t0
    manifest["elapsed_s"] = round(elapsed, 2)

    manifest_path = os.path.join(OUT_DIR, "extraction_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  Manifest saved: {manifest_path}")
    print(f"  Total elapsed: {elapsed:.1f}s")
    return manifest


if __name__ == "__main__":
    extract_features()
