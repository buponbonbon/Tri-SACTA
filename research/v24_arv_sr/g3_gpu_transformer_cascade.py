"""
research/v24_arv_sr/g3_gpu_transformer_cascade.py

Gate G3: Real Open-Weights GPU Transformer Cascade & Batch-Size Phase Transition.
- Proxy model:  distilbert/distilbert-base-uncased-finetuned-sst-2-english (66M params)
- Oracle model: siebert/sentiment-roberta-large-english (355M params, 5.4x larger)
- Hardware:     Local NVIDIA GeForce RTX 2050 (FP16 CUDA) with per-item synchronized timing
- Benchmarks:   Real SST-2, IMDB (variable 30-512 tokens), Yelp Polarity (variable tokens)
                + Natural Cross-Domain Shift (SST-2 pilot -> IMDB target, SST-2 pilot -> Yelp target)
- Measures:     True end-to-end verified GPU wall-time savings (accounting for proxy pass on all N items
                + oracle pass on audited/escalated items + ARV-SR controller CPU overhead!)
                AND batch-size phase transition across N in {20, 50, 100, 200, 500, 1000, 2000}.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arv_sr import build_pilot_strata, run_arv_sr, run_arv_sr_exact, sharp_ceiling_pct
from baselines_v24 import (
    run_bargain_cascade,
    run_ltt_calibration,
    run_spertus_stark_global,
    run_supg_cascade,
    run_uniform_ppr,
    run_v21_static_ranked,
)
from datasets_v24 import confidence_score

DATA_CACHE = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_data")
PROXY_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
ORACLE_ID = "siebert/sentiment-roberta-large-english"
ORACLE_REVISION = "refs/pr/9"  # Official HF safetensors conversion of Hartmann et al. (2023) SiEBERT


def _measure_model_on_texts(model_id: str, texts: list[str], device: str, max_len: int = 512, revision: str | None = None) -> dict:
    """Runs real GPU inference item-by-item with CUDA synchronization to record exact latency & logits."""
    print(f"Loading {model_id} (rev={revision or 'main'}) on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, dtype=dtype, use_safetensors=True
    ).to(device)
    model.eval()

    # Warmup 10 items
    with torch.inference_mode():
        for txt in texts[:10]:
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=max_len).to(device)
            _ = model(**inp)
        if device == "cuda":
            torch.cuda.synchronize()

    n = len(texts)
    probs = np.zeros((n, 2), dtype=np.float32)
    preds = np.zeros(n, dtype=np.int8)
    lat_ms = np.zeros(n, dtype=np.float64)
    tok_lens = np.zeros(n, dtype=np.int32)

    with torch.inference_mode():
        for i, txt in enumerate(texts):
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)
            tok_lens[i] = int(inp["input_ids"].shape[1])
            inp = {k: v.to(device) for k, v in inp.items()}
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(**inp).logits.float()
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            p = torch.softmax(out, dim=-1).cpu().numpy()[0]
            probs[i] = p
            preds[i] = int(np.argmax(p))
            lat_ms[i] = (t1 - t0) * 1000.0
            if (i + 1) % 500 == 0:
                print(f"  [{model_id.split('/')[-1]}] {i+1}/{n} | mean_ms={np.mean(lat_ms[:i+1]):.2f}", flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {"probs": probs, "preds": preds, "lat_ms": lat_ms, "tok_lens": tok_lens}


def _measure_batched_proxy_ms(model_id: str, texts: list[str], device: str, batch_size: int = 32, max_len: int = 512) -> float:
    """Measures real GPU wall-time (ms) for length-bucketed batched FP16 proxy scoring of a batch."""
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype, use_safetensors=True).to(device)
    model.eval()
    # Sort by character length (standard serving bucketization to avoid wasted padding FLOPs)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[int(i)] for i in order]
    with torch.inference_mode():
        warm = tok(sorted_texts[:batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        _ = model(**warm)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(sorted_texts), batch_size):
            inp = tok(sorted_texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            _ = model(**inp)
        if device == "cuda":
            torch.cuda.synchronize()
        el_ms = (time.perf_counter() - t0) * 1000.0
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return el_ms


def build_or_load_gpu_nlp_cache(cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "gpu_transformer_cascade_v24.npz"
    meta_file = cache_dir / "gpu_transformer_cascade_meta.json"
    if cache_file.exists() and meta_file.exists():
        print(f"Loading cached GPU Transformer cascade from {cache_file}", flush=True)
        z = np.load(cache_file)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        out = {}
        for name in meta["datasets"]:
            out[name] = {k: z[f"{name}__{k}"] for k in ["probs_proxy", "preds_proxy", "lat_proxy_ms", "probs_oracle", "preds_oracle", "lat_oracle_ms", "tok_lens", "labels"]}
        # Measure real batched bs=32 FP16 proxy latency once per dataset if not yet in meta
        if "batched_proxy_ms_per_item" not in meta:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            rng = np.random.default_rng(24042)
            ds_imdb = load_dataset("imdb", split="test")
            ip = np.where(np.array(ds_imdb["label"]) == 1)[0]; ineg = np.where(np.array(ds_imdb["label"]) == 0)[0]
            sel = np.concatenate([rng.choice(ip, 1250, replace=False), rng.choice(ineg, 1250, replace=False)]); rng.shuffle(sel)
            tx_imdb = [ds_imdb[int(i)]["text"] for i in sel]
            ds_yelp = load_dataset("yelp_polarity", split="test")
            ip = np.where(np.array(ds_yelp["label"]) == 1)[0]; ineg = np.where(np.array(ds_yelp["label"]) == 0)[0]
            sel = np.concatenate([rng.choice(ip, 1250, replace=False), rng.choice(ineg, 1250, replace=False)]); rng.shuffle(sel)
            tx_yelp = [ds_yelp[int(i)]["text"] for i in sel]
            ds_sst_val = load_dataset("glue", "sst2", split="validation"); ds_sst_tr = load_dataset("glue", "sst2", split="train")
            sel_tr = rng.choice(len(ds_sst_tr), 628, replace=False)
            tx_sst = list(ds_sst_val["sentence"]) + [ds_sst_tr[int(i)]["sentence"] for i in sel_tr]
            perm_s = rng.permutation(len(tx_sst))
            tx_sst = [tx_sst[int(i)] for i in perm_s]
            bp = {}
            for nm, txs in [("IMDB", tx_imdb), ("Yelp", tx_yelp), ("SST2", tx_sst)]:
                tot_ms = _measure_batched_proxy_ms(PROXY_ID, txs, device=device, batch_size=32, max_len=512)
                bp[nm] = round(tot_ms / len(txs), 4)
                print(f"  [Batched bs=32 DistilBERT] {nm}: {bp[nm]:.3f} ms/item ({tot_ms:.0f} ms / {len(txs)} items)", flush=True)
            meta["batched_proxy_ms_per_item"] = bp
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"data": out, "meta": meta}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running real Transformer cascade profiling on {device} ({gpu_name})...", flush=True)

    rng = np.random.default_rng(24042)
    raw_sets = {}

    # 1. IMDB (2500 stratified reviews: 500 pilot + 2000 target, variable long sequences!)
    ds_imdb = load_dataset("imdb", split="test")
    idx_pos = np.where(np.array(ds_imdb["label"]) == 1)[0]
    idx_neg = np.where(np.array(ds_imdb["label"]) == 0)[0]
    sel = np.concatenate([rng.choice(idx_pos, 1250, replace=False), rng.choice(idx_neg, 1250, replace=False)])
    rng.shuffle(sel)
    raw_sets["IMDB"] = ([ds_imdb[int(i)]["text"] for i in sel], np.array([ds_imdb[int(i)]["label"] for i in sel], dtype=np.int8))

    # 2. Yelp Polarity (2500 stratified business reviews: 500 pilot + 2000 target)
    ds_yelp = load_dataset("yelp_polarity", split="test")
    idx_pos = np.where(np.array(ds_yelp["label"]) == 1)[0]
    idx_neg = np.where(np.array(ds_yelp["label"]) == 0)[0]
    sel = np.concatenate([rng.choice(idx_pos, 1250, replace=False), rng.choice(idx_neg, 1250, replace=False)])
    rng.shuffle(sel)
    raw_sets["Yelp"] = ([ds_yelp[int(i)]["text"] for i in sel], np.array([ds_yelp[int(i)]["label"] for i in sel], dtype=np.int8))

    # 3. SST-2 (1500 short sentences: 872 val + 628 train sample)
    ds_sst_val = load_dataset("glue", "sst2", split="validation")
    ds_sst_tr = load_dataset("glue", "sst2", split="train")
    sel_tr = rng.choice(len(ds_sst_tr), 628, replace=False)
    sst_texts = list(ds_sst_val["sentence"]) + [ds_sst_tr[int(i)]["sentence"] for i in sel_tr]
    sst_labels = np.array(list(ds_sst_val["label"]) + [ds_sst_tr[int(i)]["label"] for i in sel_tr], dtype=np.int8)
    perm_s = rng.permutation(len(sst_texts))
    raw_sets["SST2"] = ([sst_texts[int(i)] for i in perm_s], sst_labels[perm_s])

    # Run proxy once across all datasets, then oracle once (minimal model swap overhead!)
    all_names = list(raw_sets.keys())
    concat_texts = []
    slices = {}
    cursor = 0
    for name in all_names:
        txts, _ = raw_sets[name]
        slices[name] = (cursor, cursor + len(txts))
        concat_texts.extend(txts)
        cursor += len(txts)

    proxy_cache = cache_dir / "gpu_proxy_distilbert_tmp.npz"
    if proxy_cache.exists():
        z_p = np.load(proxy_cache)
        proxy_res = {k: z_p[k] for k in ["probs", "preds", "lat_ms", "tok_lens"]}
        print("Loaded cached proxy pass.", flush=True)
    else:
        proxy_res = _measure_model_on_texts(PROXY_ID, concat_texts, device=device, max_len=512)
        np.savez_compressed(proxy_cache, **proxy_res)

    oracle_res = _measure_model_on_texts(ORACLE_ID, concat_texts, device=device, max_len=512, revision=ORACLE_REVISION)

    save_dict = {}
    out = {}
    for name in all_names:
        a, b = slices[name]
        _, lbls = raw_sets[name]
        d_item = {
            "probs_proxy": proxy_res["probs"][a:b],
            "preds_proxy": proxy_res["preds"][a:b],
            "lat_proxy_ms": proxy_res["lat_ms"][a:b],
            "probs_oracle": oracle_res["probs"][a:b],
            "preds_oracle": oracle_res["preds"][a:b],
            "lat_oracle_ms": oracle_res["lat_ms"][a:b],
            "tok_lens": oracle_res["tok_lens"][a:b],
            "labels": lbls,
        }
        out[name] = d_item
        for k, v in d_item.items():
            save_dict[f"{name}__{k}"] = v

    meta = {
        "proxy_model": PROXY_ID,
        "oracle_model": ORACLE_ID,
        "device": device,
        "gpu_name": gpu_name,
        "datasets": all_names,
    }
    np.savez_compressed(cache_file, **save_dict)
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"data": out, "meta": meta}


def _eval_gpu_scenario(
    name: str,
    pilot_data: dict,
    target_data: dict,
    batched_proxy_ms_item: float,
    eps: float = 0.02,
    alpha: float = 0.05,
    n_trials_fast: int = 1000,
    n_trials_seq: int = 80,
    K: int = 6,
) -> dict:
    p_scores = confidence_score(pilot_data["probs_proxy"])
    p_diffs = (pilot_data["preds_proxy"] != pilot_data["preds_oracle"]).astype(np.int8)
    t_scores = confidence_score(target_data["probs_proxy"])
    t_diffs = (target_data["preds_proxy"] != target_data["preds_oracle"]).astype(np.int8)
    t_w = target_data["lat_oracle_ms"].astype(np.float64)
    # Zero timing leakage: predict observable oracle cost strictly from PILOT (tok_len -> oracle_ms)
    p_lens = pilot_data["tok_lens"].astype(np.float64)
    p_lat = pilot_data["lat_oracle_ms"].astype(np.float64)
    t_lens = target_data["tok_lens"].astype(np.float64)
    if np.std(p_lens) > 1.0:
        coeffs = np.polyfit(p_lens, p_lat, deg=2 if len(np.unique(p_lens)) >= 10 else 1)
        w_hat = np.clip(np.polyval(coeffs, t_lens), 1.0, None)
    else:
        w_hat = np.full(len(t_diffs), float(np.mean(p_lat)), dtype=np.float64)
    proxy_ms_bs1_total = float(np.sum(target_data["lat_proxy_ms"]))
    proxy_ms_batched_total = float(batched_proxy_ms_item * len(t_diffs))
    oracle_ms_total = float(np.sum(t_w))
    N = len(t_diffs)
    m = int(eps * N)
    bstep = max(1, N // 150)

    s_ids, p_rates, _ = build_pilot_strata(p_scores, p_diffs, t_scores, max_strata=K, min_stratum_size=max(20, N // 15))

    seq_methods = ["Uniform_PPR", "SpertusStark_GlobalSM", "ARV_SR_Anytime"]
    fast_methods = ["V21_StaticRanked", "LTT_Calibration", "SUPG_IS", "BARGAIN_Search", "ARV_SR_Exact"]
    methods = ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked", "LTT_Calibration", "SUPG_IS", "BARGAIN_Search", "ARV_SR_Anytime", "ARV_SR_Exact"]
    acc = {k: {"call_sav": [], "cost_sav": [], "wall_sav": [], "wall_bs1": [], "breach": [], "excess": [], "ctrl_ms": []} for k in methods}

    runners = {
        "Uniform_PPR": lambda r: run_uniform_ppr(t_diffs, float(np.mean(p_diffs)), m, alpha, weights=t_w, rng=r, batch_step=bstep),
        "SpertusStark_GlobalSM": lambda r: run_spertus_stark_global(t_diffs, s_ids, p_rates, m, alpha, weights=t_w, rng=r, batch_step=bstep),
        "V21_StaticRanked": lambda r: run_v21_static_ranked(p_scores, p_diffs, t_scores, t_diffs, m, alpha, weights=t_w, rng=r),
        "LTT_Calibration": lambda r: run_ltt_calibration(p_scores, p_diffs, t_scores, t_diffs, m, alpha, weights=t_w),
        "SUPG_IS": lambda r: run_supg_cascade(t_scores, t_diffs, m, alpha, weights=t_w, rng=r),
        "BARGAIN_Search": lambda r: run_bargain_cascade(t_scores, t_diffs, m, alpha, weights=t_w, rng=r),
        "ARV_SR_Anytime": lambda r: run_arv_sr(t_diffs, s_ids, p_rates, m, alpha, weights=w_hat, eval_weights=t_w, mode="sim", rng=r, batch_step=bstep),
        "ARV_SR_Exact": lambda r: run_arv_sr_exact(t_scores, t_diffs, p_scores, p_diffs, m, alpha, weights=w_hat, eval_weights=t_w, rng=r),
    }

    for fn in methods:
        nt = n_trials_seq if fn in seq_methods else (1 if fn == "LTT_Calibration" else n_trials_fast)
        for tr in range(nt):
            sub_rng = np.random.default_rng(30000 + tr * 37 + (abs(hash(fn)) % 997))
            tc0 = time.perf_counter()
            res = runners[fn](sub_rng)
            ctrl_ms = (time.perf_counter() - tc0) * 1000.0
            end2end_batched_ms = proxy_ms_batched_total + (oracle_ms_total - res.saved_cost) + ctrl_ms
            wall_sav_pct = 100.0 * (oracle_ms_total - end2end_batched_ms) / oracle_ms_total
            end2end_bs1_ms = proxy_ms_bs1_total + (oracle_ms_total - res.saved_cost) + ctrl_ms
            wall_bs1_pct = 100.0 * (oracle_ms_total - end2end_bs1_ms) / oracle_ms_total
            acc[fn]["call_sav"].append(res.saved_calls_pct)
            acc[fn]["cost_sav"].append(res.saved_cost_pct)
            acc[fn]["wall_sav"].append(wall_sav_pct)
            acc[fn]["wall_bs1"].append(wall_bs1_pct)
            acc[fn]["breach"].append(1.0 if res.breached else 0.0)
            acc[fn]["excess"].append(float(res.excess))
            acc[fn]["ctrl_ms"].append(ctrl_ms)

    out = {
        "scenario": name,
        "N": N,
        "m": m,
        "n_trials_fast": n_trials_fast,
        "n_trials_seq": n_trials_seq,
        "pilot_diff_rate": round(float(np.mean(p_diffs)), 4),
        "target_diff_rate": round(float(np.mean(t_diffs)), 4),
        "proxy_acc": round(float(np.mean(target_data["preds_proxy"] == target_data["labels"])), 4),
        "oracle_acc": round(float(np.mean(target_data["preds_oracle"] == target_data["labels"])), 4),
        "proxy_ms_batched_mean": round(batched_proxy_ms_item, 3),
        "proxy_ms_mean": round(proxy_ms_bs1_total / N, 3),
        "oracle_ms_mean": round(oracle_ms_total / N, 3),
        "speedup_ratio_batched": round((oracle_ms_total / N) / max(batched_proxy_ms_item, 1e-6), 2),
        "speedup_ratio_bs1": round(oracle_ms_total / max(proxy_ms_bs1_total, 1e-6), 2),
        "ceiling_pct": round(sharp_ceiling_pct(N, m, alpha), 2),
        "methods": {},
    }
    for fn in methods:
        out["methods"][fn] = {
            "saved_calls_pct": round(float(np.mean(acc[fn]["call_sav"])), 2),
            "saved_oracle_ms_pct": round(float(np.mean(acc[fn]["cost_sav"])), 2),
            "end2end_wall_sav_pct": round(float(np.mean(acc[fn]["wall_sav"])), 2),
            "end2end_wall_bs1_pct": round(float(np.mean(acc[fn]["wall_bs1"])), 2),
            "breach_rate": round(float(np.mean(acc[fn]["breach"])), 4),
            "mean_excess": round(float(np.mean(acc[fn]["excess"])), 4),
            "controller_ms": round(float(np.mean(acc[fn]["ctrl_ms"])), 2),
            "n_trials": len(acc[fn]["breach"]),
        }
    return out


def _slice_dict(d: dict, a: int, b: int) -> dict:
    return {k: v[a:b] for k, v in d.items()}


def _filter_dict(d: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in d.items()}


def _sst2_validation_only(sst2_dict: dict) -> dict:
    """
    Strictly extracts ONLY the 872 unseen glue/sst2 validation items (zero train-set leakage
    into DistilBERT-SST2 calibration or evaluation!).
    """
    rng = np.random.default_rng(24042)
    for nm in ("imdb", "yelp_polarity"):
        ds = load_dataset(nm, split="test")
        ip = np.where(np.array(ds["label"]) == 1)[0]
        ineg = np.where(np.array(ds["label"]) == 0)[0]
        sel = np.concatenate([rng.choice(ip, 1250, replace=False), rng.choice(ineg, 1250, replace=False)])
        rng.shuffle(sel)
    ds_sst_tr = load_dataset("glue", "sst2", split="train")
    _ = rng.choice(len(ds_sst_tr), 628, replace=False)
    perm_s = rng.permutation(1500)
    is_val = perm_s < 872
    return _filter_dict(sst2_dict, is_val)


def _eval_gpu_worker(args: tuple) -> dict:
    sname, p_d, t_d, bp_ms, eps, alpha, n_fast, n_seq, K = args
    return _eval_gpu_scenario(sname, p_d, t_d, bp_ms, eps=eps, alpha=alpha, n_trials_fast=n_fast, n_trials_seq=n_seq, K=K)


def main():
    t0 = time.time()
    bundle = build_or_load_gpu_nlp_cache(DATA_CACHE)
    data = bundle["data"]
    bp = bundle["meta"]["batched_proxy_ms_per_item"]

    # Strictly unseen SST-2 validation split only (872 items -> zero DistilBERT train overlap!)
    sst2_val = _sst2_validation_only(data["SST2"])
    print(f"SST-2 strict validation-only slice: n={len(sst2_val['labels'])} (zero train leakage)", flush=True)

    scenarios = [
        ("IMDB_InDomain", _slice_dict(data["IMDB"], 0, 500), _slice_dict(data["IMDB"], 500, 2500), bp["IMDB"], 0.02, 0.05, 1000, 80, 6),
        ("Yelp_InDomain", _slice_dict(data["Yelp"], 0, 500), _slice_dict(data["Yelp"], 500, 2500), bp["Yelp"], 0.02, 0.05, 1000, 80, 6),
        ("SST2_InDomain", _slice_dict(sst2_val, 0, 272), _slice_dict(sst2_val, 272, 872), bp["SST2"], 0.02, 0.05, 1000, 80, 6),
        ("CrossDomain_SST2_to_IMDB", _slice_dict(sst2_val, 0, 500), _slice_dict(data["IMDB"], 500, 2500), bp["IMDB"], 0.02, 0.05, 1000, 80, 6),
        ("CrossDomain_SST2_to_Yelp", _slice_dict(sst2_val, 0, 500), _slice_dict(data["Yelp"], 500, 2500), bp["Yelp"], 0.02, 0.05, 1000, 80, 6),
    ]

    print("\n=== G3: REAL GPU TRANSFORMER CASCADE (1000 FAST / 80 SEQ TRIALS, ZERO SST-2 LEAKAGE) ===", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        scen_results = list(ex.map(_eval_gpu_worker, scenarios))
    for res in scen_results:
        sname = res["scenario"]
        print(f"\n[{sname}] N={res['N']} m={res['m']} | acc: prx={res['proxy_acc']:.3f} orc={res['oracle_acc']:.3f} | diff: pil={res['pilot_diff_rate']:.3f} tgt={res['target_diff_rate']:.3f}", flush=True)
        for mk, mv in res["methods"].items():
            print(f"  {mk:22s} | calls={mv['saved_calls_pct']:6.2f}% | wall(bs32)={mv['end2end_wall_sav_pct']:6.2f}% | breach={mv['breach_rate']:.4f} (n={mv['n_trials']})", flush=True)

    # Phase Transition Sweep across N in {20, 50, 100, 200, 500, 1000, 2000} on IMDB & Yelp (300 fast / 60 seq trials)
    print("\n=== G3.2: REAL GPU BATCH-SIZE PHASE TRANSITION (N = 20 -> 2000) ===", flush=True)
    phase_tasks = []
    phase_meta = []
    for ds_name in ("IMDB", "Yelp"):
        pil_d = _slice_dict(data[ds_name], 0, 500)
        tgt_full = _slice_dict(data[ds_name], 500, 2500)
        for N_sub in [20, 50, 100, 200, 500, 1000, 2000]:
            sub_d = _slice_dict(tgt_full, 0, N_sub)
            K_sub = min(6, max(1, N_sub // 40))
            phase_tasks.append((f"{ds_name}_N{N_sub}", pil_d, sub_d, bp[ds_name], 0.02, 0.05, 300, 60, K_sub))
            phase_meta.append((ds_name, N_sub))

    with ProcessPoolExecutor(max_workers=8) as ex:
        phase_raw = list(ex.map(_eval_gpu_worker, phase_tasks))

    phase_rows = []
    for (ds_name, N_sub), res in zip(phase_meta, phase_raw):
        row = {
            "dataset": ds_name,
            "N": N_sub,
            "m": res["m"],
            "ceiling_pct": res["ceiling_pct"],
            "ARV_SR_Exact_calls": res["methods"]["ARV_SR_Exact"]["saved_calls_pct"],
            "ARV_SR_Exact_wall": res["methods"]["ARV_SR_Exact"]["end2end_wall_sav_pct"],
            "ARV_SR_Exact_breach": res["methods"]["ARV_SR_Exact"]["breach_rate"],
            "ARV_SR_Anytime_calls": res["methods"]["ARV_SR_Anytime"]["saved_calls_pct"],
            "ARV_SR_Anytime_wall": res["methods"]["ARV_SR_Anytime"]["end2end_wall_sav_pct"],
            "Uniform_PPR_calls": res["methods"]["Uniform_PPR"]["saved_calls_pct"],
            "Uniform_PPR_wall": res["methods"]["Uniform_PPR"]["end2end_wall_sav_pct"],
            "SpertusStark_calls": res["methods"]["SpertusStark_GlobalSM"]["saved_calls_pct"],
            "V21_Static_calls": res["methods"]["V21_StaticRanked"]["saved_calls_pct"],
        }
        phase_rows.append(row)
        print(
            f"  {ds_name:4s} N={N_sub:4d} (m={res['m']:2d}, ceil={res['ceiling_pct']:5.2f}%) | "
            f"ARV-Ex: calls={row['ARV_SR_Exact_calls']:5.2f}% wall={row['ARV_SR_Exact_wall']:6.2f}% (br={row['ARV_SR_Exact_breach']:.3f}) | "
            f"ARV-An: calls={row['ARV_SR_Anytime_calls']:5.2f}% | PPR={row['Uniform_PPR_calls']:5.2f}% | V21={row['V21_Static_calls']:5.2f}%",
            flush=True,
        )

    out_p = HERE / "results_g3_gpu_transformer.json"
    out_p.write_text(
        json.dumps({"meta": bundle["meta"], "scenarios": scen_results, "phase_transition": phase_rows, "elapsed_s": round(time.time() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
