"""
research/v24_arv_sr/datasets_v24.py

Reproducible, checksum-verified multi-domain dataset builder for V24 (G2-G5).
Prepares (pilot_scores, pilot_diffs, target_scores, target_diffs, target_costs)
strictly without target label leakage into training or pilot splits.

Includes:
- 9 pinned UCI corpora (14 batches): Occupancy (4 chronological), AReM (3 grouped),
  Dry Bean, Letter Recognition, Spambase, Waveform, White Wine, Landsat, Page Blocks
- 2 standard sklearn corpora: Optical Digits, Forest Covertype (subset N=20,000)
- 1 local multimodal corpus: MELD (text-only proxy vs text+audio+visual reference)
"""

from __future__ import annotations

import csv
import hashlib
import io
import pickle
import re
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.datasets import fetch_covtype, load_digits
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]


def unlzw_bytes(data: bytes) -> bytes:
    """Pure-Python Unix compress (.Z) LZW decoder (RFC / ncompress compatible, zero external deps)."""
    if len(data) < 3 or data[0] != 0x1F or data[1] != 0x9D:
        raise ValueError("Invalid .Z magic header")
    flags = data[2]
    max_bits = flags & 0x1F
    block_mode = bool(flags & 0x80)
    CLEAR = 256

    bit_pos = 0
    buf = data[3:]
    buf_len = len(buf)

    n_bits = 9
    max_code = (1 << n_bits) - 1
    next_code = 257 if block_mode else 256
    table: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    out = bytearray()
    block_bits = 0  # bits read in current code-width group

    def read_code() -> int | None:
        nonlocal bit_pos, block_bits
        byte_idx = bit_pos >> 3
        if byte_idx >= buf_len:
            return None
        bit_off = bit_pos & 7
        if byte_idx + 3 <= buf_len:
            val = buf[byte_idx] | (buf[byte_idx + 1] << 8) | (buf[byte_idx + 2] << 16)
        else:
            val = 0
            for k in range(buf_len - byte_idx):
                val |= buf[byte_idx + k] << (8 * k)
        if bit_pos + n_bits > buf_len * 8:
            return None
        bit_pos += n_bits
        block_bits += n_bits
        return (val >> bit_off) & ((1 << n_bits) - 1)

    prev = read_code()
    if prev is None:
        return b""
    entry = table[prev]
    out.extend(entry)
    old_entry = entry

    while True:
        code = read_code()
        if code is None:
            break
        if block_mode and code == CLEAR:
            # Align bit position to next n_bits * 8 boundary
            rem = block_bits % (n_bits * 8)
            if rem != 0:
                bit_pos += (n_bits * 8) - rem
            block_bits = 0
            n_bits = 9
            max_code = (1 << n_bits) - 1
            next_code = 257
            table = {i: bytes([i]) for i in range(256)}
            prev = read_code()
            if prev is None:
                break
            old_entry = table[prev]
            out.extend(old_entry)
            continue

        if code in table:
            entry = table[code]
        elif code == next_code:
            entry = old_entry + old_entry[:1]
        else:
            raise ValueError(f"Corrupt LZW stream at code {code} (next={next_code})")
        out.extend(entry)

        if next_code < (1 << max_bits):
            table[next_code] = old_entry + entry[:1]
            next_code += 1
            if next_code > max_code and n_bits < max_bits:
                rem = block_bits % (n_bits * 8)
                if rem != 0:
                    bit_pos += (n_bits * 8) - rem
                block_bits = 0
                n_bits += 1
                max_code = (1 << n_bits) - 1
        old_entry = entry

    return bytes(out)


def confidence_score(probs: np.ndarray) -> np.ndarray:
    """Margin-blended safety score (higher = more confident / safer proxy prediction)."""
    p = np.asarray(probs, dtype=np.float64)
    s = np.sort(p, axis=1)
    max_p = s[:, -1]
    margin = s[:, -1] - s[:, -2] if p.shape[1] >= 2 else max_p
    return 0.5 * max_p + 0.5 * margin


def _download_verified(url: str, dest: Path, sha256_hex: str) -> bytes:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != sha256_hex:
            raise ValueError(f"Checksum mismatch downloading {url}")
        dest.write_bytes(raw)
    raw = dest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256_hex:
        raise ValueError(f"Checksum mismatch on cached file {dest}")
    return raw


def _rolling_features(values: np.ndarray, window: int) -> np.ndarray:
    end = np.arange(1, len(values) + 1)
    start = np.maximum(end - window, 0)
    prefix = np.vstack([np.zeros(values.shape[1]), values.cumsum(axis=0)])
    mean = (prefix[end] - prefix[start]) / (end - start)[:, None]
    prefix2 = np.vstack([np.zeros(values.shape[1]), (values ** 2).cumsum(axis=0)])
    mean2 = (prefix2[end] - prefix2[start]) / (end - start)[:, None]
    std = np.sqrt(np.maximum(mean2 - mean ** 2, 0.0))
    return np.stack([values, mean, std], axis=2).reshape(len(values), -1).astype(np.float32)


def _pack_batch(
    name: str,
    domain: str,
    pilot_prob: np.ndarray,
    pilot_cheap: np.ndarray,
    pilot_full: np.ndarray,
    pilot_truth: np.ndarray,
    target_prob: np.ndarray,
    target_cheap: np.ndarray,
    target_full: np.ndarray,
    target_truth: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> dict:
    p_scores = confidence_score(pilot_prob)
    t_scores = confidence_score(target_prob)
    p_diffs = (pilot_cheap != pilot_full).astype(np.int8)
    t_diffs = (target_cheap != target_full).astype(np.int8)
    if target_weights is None:
        target_weights = np.ones(len(t_diffs), dtype=np.float64)
    return {
        "name": name,
        "domain": domain,
        "pilot_scores": p_scores,
        "pilot_probs": pilot_prob.astype(np.float32),
        "pilot_diffs": p_diffs,
        "target_scores": t_scores,
        "target_probs": target_prob.astype(np.float32),
        "target_diffs": t_diffs,
        "target_weights": target_weights.astype(np.float64),
        "cheap_acc": float(np.mean(target_cheap == target_truth)),
        "full_acc": float(np.mean(target_full == target_truth)),
        "pilot_diff_rate": float(np.mean(p_diffs)),
        "target_diff_rate": float(np.mean(t_diffs)),
    }


def build_all_benchmarks(cache_dir: Path, force_rebuild: bool = False) -> list[dict]:
    """Builds all 11 real tabular/sensor/vision corpora (16 batches) with cached pickle storage."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_pkl = cache_dir / "v24_batches_cache.pkl"
    if cache_pkl.exists() and not force_rebuild:
        with open(cache_pkl, "rb") as f:
            return pickle.load(f)

    batches: list[dict] = []

    # --- 1. Occupancy (4 chronological batches) & AReM (3 recording groups) ---
    occ_raw = _download_verified(
        "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip",
        raw_dir / "357.zip",
        "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a",
    )
    with ZipFile(io.BytesIO(occ_raw)) as z:
        def read_occ(fn):
            rows = list(csv.reader(z.read(fn).decode().splitlines()))[1:]
            return np.array([r[2:] for r in rows], dtype=float)
        def pack_occ(arr):
            return _rolling_features(arr[:, [2, 0, 1, 3, 4]], 10), arr[:, 5].astype(int)
        first, middle, last = read_occ("datatest.txt"), read_occ("datatraining.txt"), read_occ("datatest2.txt")
        fit_x, fit_y = (np.concatenate(a) for a in zip(pack_occ(first), pack_occ(middle[:-2600])))
        pil_x, pil_y = pack_occ(middle[-2600:])
        small = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=8, random_state=21110, n_jobs=1).fit(fit_x[:, :3], fit_y)
        f1 = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, random_state=21111, n_jobs=1).fit(fit_x, fit_y)
        f2 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, random_state=21112, n_jobs=1).fit(fit_x, fit_y)
        pil_prob = small.predict_proba(pil_x[:, :3])
        pil_full = ((f1.predict_proba(pil_x) + f2.predict_proba(pil_x)) / 2).argmax(1)
        for bi, chunk in enumerate(np.split(last, 4), 1):
            tx, ty = pack_occ(chunk)
            tp = small.predict_proba(tx[:, :3])
            tf = ((f1.predict_proba(tx) + f2.predict_proba(tx)) / 2).argmax(1)
            batches.append(_pack_batch(f"Occupancy_{bi}", "sensor_shift", pil_prob, pil_prob.argmax(1), pil_full, pil_y, tp, tp.argmax(1), tf, ty))

    arem_raw = _download_verified(
        "https://archive.ics.uci.edu/static/public/366/activity+recognition+system+based+on+multisensor+data+fusion+arem.zip",
        raw_dir / "366.zip",
        "a328bd9f4a4017546c2359b371c1a820441e9e83346922fde3c3b058c7209000",
    )
    with ZipFile(io.BytesIO(arem_raw)) as z:
        files = [p for p in z.namelist() if p.endswith(".csv")]
        classes = sorted({p.split("/")[0] for p in files})
        groups = [[] for _ in range(5)]
        for label, cname in enumerate(classes):
            paths = sorted((p for p in files if p.startswith(cname + "/")), key=lambda p: int(re.search(r"dataset(\d+)", p)[1]))
            for idx, path in enumerate(paths):
                rows = [re.split(r"[, ]+", ln.strip().rstrip(",")) for ln in z.read(path).decode().splitlines() if ln.strip() and not ln.startswith("#")]
                vals = np.array([[float(x) for x in r[1:7]] for r in rows], dtype=float)
                groups[idx % 5].append((_rolling_features(vals, 40), np.full(len(vals), label, dtype=int)))
        packed = [(np.concatenate([x for x, _ in g]), np.concatenate([y for _, y in g])) for g in groups]
        fit_x, fit_y = packed[0]
        pil_x, pil_y = packed[1]
        small = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=8, random_state=21110, n_jobs=1).fit(fit_x[:, :6], fit_y)
        f1 = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, random_state=21111, n_jobs=1).fit(fit_x, fit_y)
        f2 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, random_state=21112, n_jobs=1).fit(fit_x, fit_y)
        pil_prob = small.predict_proba(pil_x[:, :6])
        pil_full = ((f1.predict_proba(pil_x) + f2.predict_proba(pil_x)) / 2).argmax(1)
        for bi, (tx, ty) in enumerate(packed[2:], 1):
            tp = small.predict_proba(tx[:, :6])
            tf = ((f1.predict_proba(tx) + f2.predict_proba(tx)) / 2).argmax(1)
            batches.append(_pack_batch(f"AReM_{bi}", "sensor_shift", pil_prob, pil_prob.argmax(1), pil_full, pil_y, tp, tp.argmax(1), tf, ty))

    # --- 2. Dry Bean & Letter Recognition ---
    rev_sources = [
        ("DryBean", "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip", "bean.zip", "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"),
        ("Letter", "https://archive.ics.uci.edu/static/public/59/letter+recognition.zip", "letter.zip", "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f"),
    ]
    for dname, url, fn, sha in rev_sources:
        raw = _download_verified(url, raw_dir / fn, sha)
        with ZipFile(io.BytesIO(raw)) as z:
            if dname == "Letter":
                mat = [r.split(",") for r in z.read("letter-recognition.data").decode().splitlines() if r.strip()]
                X = np.asarray([r[1:] for r in mat], dtype=np.float32)
                y = np.unique([r[0] for r in mat], return_inverse=True)[1]
            else:
                blob = z.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode()
                mat = [r.split(",") for r in blob.split("@DATA", 1)[1].splitlines() if r.strip()]
                X = np.asarray([r[:-1] for r in mat], dtype=np.float32)
                y = np.unique([r[-1].strip() for r in mat], return_inverse=True)[1]
        tr, other = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=22021)
        pil, tst = train_test_split(other, test_size=0.6, stratify=y[other], random_state=22021)
        small = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=4, random_state=22022, n_jobs=1).fit(X[tr, :4], y[tr])
        full = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=4, random_state=22023, n_jobs=1).fit(X[tr], y[tr])
        pp, tp = small.predict_proba(X[pil, :4]), small.predict_proba(X[tst, :4])
        batches.append(_pack_batch(dname, "tabular", pp, pp.argmax(1), full.predict(X[pil]), y[pil], tp, tp.argmax(1), full.predict(X[tst]), y[tst]))

    # --- 3. Five V23 External UCI datasets ---
    v23_shas = {}
    for line in (REPO_ROOT / "research/v21/v23/sources.sha256").read_text().splitlines():
        if line.strip():
            h, fname = line.split()
            v23_shas[fname] = h
    v23_specs = [
        ("Spambase", "spambase/spambase.data", ",", 0),
        ("Waveform", "waveform/waveform.data.Z", ",", 0),
        ("WhiteWine", "wine-quality/winequality-white.csv", ";", 1),
        ("Landsat", "statlog/satimage/sat.trn", None, 0),
        ("PageBlocks", "page-blocks/page-blocks.data.Z", None, 0),
    ]
    for dname, rel, delim, skip in v23_specs:
        fname = Path(rel).name
        raw = _download_verified("https://archive.ics.uci.edu/ml/machine-learning-databases/" + rel, raw_dir / fname, v23_shas[fname])
        if fname.endswith(".Z"):
            raw = unlzw_bytes(raw)
        data = np.loadtxt(io.BytesIO(raw), skiprows=skip, delimiter=delim)
        X, y = data[:, :-1], np.unique(data[:, -1], return_inverse=True)[1]
        a, tst = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
        tr, pil = train_test_split(a, test_size=2 / 7, stratify=y[a], random_state=42)
        small = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X[tr, :4], y[tr])
        full = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X[tr], y[tr])
        pp, tp = small.predict_proba(X[pil, :4]), small.predict_proba(X[tst, :4])
        batches.append(_pack_batch(dname, "uci_external", pp, pp.argmax(1), full.predict(X[pil]), y[pil], tp, tp.argmax(1), full.predict(X[tst]), y[tst]))

    # --- 4. Optical Digits (sklearn) ---
    dig = load_digits()
    X, y = dig.data, dig.target
    a, tst = train_test_split(np.arange(len(y)), test_size=0.45, stratify=y, random_state=42)
    tr, pil = train_test_split(a, test_size=0.4, stratify=y[a], random_state=42)
    # Coarse 16-feature quadrant averages vs full 64 pixels
    X_coarse = X.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
    small = LogisticRegression(C=0.3, max_iter=2000).fit(StandardScaler().fit_transform(X_coarse[tr]), y[tr])
    sc_c = StandardScaler().fit(X_coarse[tr])
    full = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, random_state=42, n_jobs=1).fit(X[tr], y[tr])
    pp, tp = small.predict_proba(sc_c.transform(X_coarse[pil])), small.predict_proba(sc_c.transform(X_coarse[tst]))
    batches.append(_pack_batch("OpticalDigits", "vision", pp, pp.argmax(1), full.predict(X[pil]), y[pil], tp, tp.argmax(1), full.predict(X[tst]), y[tst]))

    # --- 5. Forest Covertype (real 54-feature geo/remote-sensing corpus, N_test=5000) ---
    try:
        cov = fetch_covtype(data_home=str(raw_dir))
        rng_c = np.random.default_rng(24001)
        sub_idx = rng_c.choice(len(cov.target), size=15000, replace=False)
        Xc, yc = cov.data[sub_idx].astype(np.float32), cov.target[sub_idx] - 1
        a, tst = train_test_split(np.arange(len(yc)), test_size=5000, stratify=yc, random_state=42)
        tr, pil = train_test_split(a, test_size=3000, stratify=yc[a], random_state=42)
        small = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=4, random_state=42, n_jobs=1).fit(Xc[tr, :4], yc[tr])
        full = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=4, random_state=43, n_jobs=1).fit(Xc[tr], yc[tr])
        pp, tp = small.predict_proba(Xc[pil, :4]), small.predict_proba(Xc[tst, :4])
        batches.append(_pack_batch("Covertype", "remote_sensing", pp, pp.argmax(1), full.predict(Xc[pil]), yc[pil], tp, tp.argmax(1), full.predict(Xc[tst]), yc[tst]))
    except Exception as e:
        print(f"Skipping Covertype ({e})")

    with open(cache_pkl, "wb") as f:
        pickle.dump(batches, f)
    return batches


if __name__ == "__main__":
    out = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_data")
    bs = build_all_benchmarks(out)
    print(f"Built {len(bs)} real batches:")
    for b in bs:
        print(f"  {b['name']:18s} | dom={b['domain']:12s} | N={len(b['target_diffs']):5d} | pil_diff={b['pilot_diff_rate']:.3f} | tgt_diff={b['target_diff_rate']:.3f} | acc={b['cheap_acc']:.3f}->{b['full_acc']:.3f}")
