"""
research/v24_arv_sr/g3b_vlm_multimodal_cascade.py

Gate G3b: Real Open-Weights Vision-Language Multimodal Cascade on NVIDIA GeForce RTX 2050.
- Proxy VLM:  google/siglip-base-patch16-224   (203M params, 224x224, 196 patches, FP16)
- Oracle VLM: google/siglip-large-patch16-384  (652M params, 384x384, 576 patches, FP16)
- Benchmarks: Zero-shot image-text multimodal classification across:
    1. Oxford-IIIT Pet (37 fine-grained cat/dog breeds, In-Domain)
    2. PACS Photo (7 classes, In-Domain)
    3. PACS Photo -> Art Painting (Real visual domain shift)
    4. PACS Photo -> Cartoon (Real visual domain shift)
    5. PACS Photo -> Sketch (Severe real visual domain shift)
- Measures:   Apples-to-apples batched FP16 CUDA wall-time (bs=32 proxy vs bs=16 oracle)
              with torch.cuda.synchronize(), accounting for full proxy pass + audited/escalated
              oracle pass + ARV-SR controller CPU overhead, across all 8 methods (80 trials).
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
from transformers import AutoModel, AutoProcessor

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
PROXY_VLM = "google/siglip-base-patch16-224"
ORACLE_VLM = "google/siglip-large-patch16-384"
N_WORKERS = min(8, os.cpu_count() or 8)


def _profile_siglip_model(
    model_id: str,
    domain_images: dict[str, list],
    domain_prompts: dict[str, list[str]],
    device: str,
    batch_size: int,
) -> dict[str, dict]:
    """Runs real batched FP16 SigLIP zero-shot image-text inference with CUDA synchronization."""
    print(f"Loading VLM {model_id} on {device} (bs={batch_size})...", flush=True)
    proc = AutoProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dtype, use_safetensors=True).to(device)
    model.eval()

    # Precompute normalized text embeddings per prompt group (once per task)
    text_embeds_by_dom = {}
    with torch.inference_mode():
        for dom, prompts in domain_prompts.items():
            t_inp = proc(text=prompts, padding="max_length", return_tensors="pt").to(device)
            t_out = model.get_text_features(**t_inp)
            if not isinstance(t_out, torch.Tensor):
                t_out = t_out.pooler_output
            t_out = t_out / t_out.norm(dim=-1, keepdim=True)
            text_embeds_by_dom[dom] = t_out.float()

        logit_scale = model.logit_scale.exp().float()
        logit_bias = model.logit_bias.float() if hasattr(model, "logit_bias") and model.logit_bias is not None else 0.0

        # Warmup GPU on first 16 images
        first_dom = next(iter(domain_images))
        warm_imgs = [im.convert("RGB") for im in domain_images[first_dom][: min(batch_size, 16)]]
        v_warm = proc(images=warm_imgs, return_tensors="pt")
        v_warm = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else None) for k, v in v_warm.items()}
        _ = model.get_image_features(**v_warm)
        if device == "cuda":
            torch.cuda.synchronize()

    results = {}
    with torch.inference_mode():
        for dom, imgs in domain_images.items():
            n = len(imgs)
            t_emb = text_embeds_by_dom[dom]
            n_cls = t_emb.shape[0]
            probs = np.zeros((n, n_cls), dtype=np.float32)
            preds = np.zeros(n, dtype=np.int32)
            lat_ms = np.zeros(n, dtype=np.float64)

            for i in range(0, n, batch_size):
                batch_pil = [im.convert("RGB") for im in imgs[i : i + batch_size]]
                bs_cur = len(batch_pil)
                v_inp = proc(images=batch_pil, return_tensors="pt")
                v_inp = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else None) for k, v in v_inp.items()}

                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                v_out = model.get_image_features(**v_inp)
                if not isinstance(v_out, torch.Tensor):
                    v_out = v_out.pooler_output
                v_out = v_out.float()
                v_out = v_out / v_out.norm(dim=-1, keepdim=True)
                logits = v_out @ t_emb.T * logit_scale + logit_bias
                # Multi-class zero-shot softmax probabilities over the class prompt set
                p_batch = torch.softmax(logits, dim=-1).cpu().numpy()
                if device == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0

                probs[i : i + bs_cur] = p_batch
                preds[i : i + bs_cur] = np.argmax(p_batch, axis=-1)
                lat_ms[i : i + bs_cur] = dt_ms / bs_cur

            results[dom] = {"probs": probs, "preds": preds, "lat_ms": lat_ms}
            print(
                f"  [{model_id.split('/')[-1]}] {dom:16s} (n={n:4d}) | mean_ms={np.mean(lat_ms):.2f} ms/img (tot={np.sum(lat_ms)/1000:.1f}s)",
                flush=True,
            )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def build_or_load_vlm_cache(cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "vlm_siglip_cascade_v24.npz"
    meta_file = cache_dir / "vlm_siglip_cascade_meta.json"
    if cache_file.exists() and meta_file.exists():
        print(f"Loading cached VLM SigLIP cascade from {cache_file}", flush=True)
        z = np.load(cache_file)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        out = {}
        for dom in meta["domains"]:
            out[dom] = {k: z[f"{dom}__{k}"] for k in ["probs_proxy", "preds_proxy", "lat_proxy_ms", "probs_oracle", "preds_oracle", "lat_oracle_ms", "labels"]}
        return {"data": out, "meta": meta}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Running real Multimodal VLM cascade profiling on {device} ({gpu_name})...", flush=True)

    rng = np.random.default_rng(24099)

    # 1. Load PACS (4 domains: photo, art_painting, cartoon, sketch; 7 classes)
    ds_pacs = load_dataset("flwrlabs/pacs", split="train")
    pacs_names = ds_pacs.features["label"].names
    pacs_prompts = [f"an image of a {c}" for c in pacs_names]
    dom_col = np.array(ds_pacs["domain"])

    domain_images: dict[str, list] = {}
    domain_labels: dict[str, np.ndarray] = {}
    domain_prompts: dict[str, list[str]] = {}

    for dom_key, cap in [("photo", 1670), ("art_painting", 1500), ("cartoon", 1500), ("sketch", 1500)]:
        idxs = np.where(dom_col == dom_key)[0]
        rng.shuffle(idxs)
        sel = idxs[: min(cap, len(idxs))]
        domain_images[f"PACS_{dom_key}"] = [ds_pacs[int(i)]["image"] for i in sel]
        domain_labels[f"PACS_{dom_key}"] = np.array([ds_pacs[int(i)]["label"] for i in sel], dtype=np.int32)
        domain_prompts[f"PACS_{dom_key}"] = pacs_prompts

    # 2. Load Oxford-IIIT Pet (37 fine-grained breeds, test split: 500 pilot + 1500 target = 2000)
    ds_pet = load_dataset("timm/oxford-iiit-pet", split="test")
    pet_names = ds_pet.features["label"].names
    pet_prompts = [f"a photo of a {nm.replace('_', ' ')}, a type of pet" for nm in pet_names]
    pet_idx = rng.permutation(len(ds_pet))[:2000]
    domain_images["OxfordPets"] = [ds_pet[int(i)]["image"] for i in pet_idx]
    domain_labels["OxfordPets"] = np.array([ds_pet[int(i)]["label"] for i in pet_idx], dtype=np.int32)
    domain_prompts["OxfordPets"] = pet_prompts

    # Profile proxy (SigLIP-Base-224, bs=32) and oracle (SigLIP-Large-384, bs=16)
    proxy_res = _profile_siglip_model(PROXY_VLM, domain_images, domain_prompts, device=device, batch_size=32)
    oracle_res = _profile_siglip_model(ORACLE_VLM, domain_images, domain_prompts, device=device, batch_size=16)

    save_dict = {}
    out = {}
    all_doms = list(domain_images.keys())
    for dom in all_doms:
        d_item = {
            "probs_proxy": proxy_res[dom]["probs"],
            "preds_proxy": proxy_res[dom]["preds"],
            "lat_proxy_ms": proxy_res[dom]["lat_ms"],
            "probs_oracle": oracle_res[dom]["probs"],
            "preds_oracle": oracle_res[dom]["preds"],
            "lat_oracle_ms": oracle_res[dom]["lat_ms"],
            "labels": domain_labels[dom],
        }
        out[dom] = d_item
        for k, v in d_item.items():
            save_dict[f"{dom}__{k}"] = v

    meta = {
        "proxy_model": PROXY_VLM,
        "oracle_model": ORACLE_VLM,
        "proxy_batch_size": 32,
        "oracle_batch_size": 16,
        "device": device,
        "gpu_name": gpu_name,
        "domains": all_doms,
    }
    np.savez_compressed(cache_file, **save_dict)
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"data": out, "meta": meta}


def _slice_dict(d: dict, a: int, b: int) -> dict:
    return {k: v[a:b] for k, v in d.items()}


def _eval_vlm_scenario(args: tuple) -> dict:
    name, pilot_data, target_data, eps, alpha, n_fast, n_seq, K = args
    p_scores = confidence_score(pilot_data["probs_proxy"])
    p_diffs = (pilot_data["preds_proxy"] != pilot_data["preds_oracle"]).astype(np.int8)
    t_scores = confidence_score(target_data["probs_proxy"])
    t_diffs = (target_data["preds_proxy"] != target_data["preds_oracle"]).astype(np.int8)

    t_w = target_data["lat_oracle_ms"].astype(np.float64)
    w_hat = np.full(len(t_diffs), float(np.mean(pilot_data["lat_oracle_ms"])), dtype=np.float64)
    proxy_ms_total = float(np.sum(target_data["lat_proxy_ms"]))
    oracle_ms_total = float(np.sum(t_w))

    N = len(t_diffs)
    m = int(eps * N)
    bstep = max(1, N // 150)

    s_ids, p_rates, _ = build_pilot_strata(p_scores, p_diffs, t_scores, max_strata=K, min_stratum_size=max(20, N // 15))
    seq_methods = {"Uniform_PPR", "SpertusStark_GlobalSM", "ARV_SR_Anytime"}
    methods = ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked", "LTT_Calibration", "SUPG_IS", "BARGAIN_Search", "ARV_SR_Anytime", "ARV_SR_Exact"]
    acc = {k: {"call_sav": [], "cost_sav": [], "wall_sav": [], "breach": [], "excess": [], "ctrl_ms": []} for k in methods}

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
        nt = n_seq if fn in seq_methods else (1 if fn == "LTT_Calibration" else n_fast)
        for tr in range(nt):
            sub_rng = np.random.default_rng(50000 + tr * 41 + (abs(hash(fn)) % 997))
            tc0 = time.perf_counter()
            res = runners[fn](sub_rng)
            ctrl_ms = (time.perf_counter() - tc0) * 1000.0
            end2end_ms = proxy_ms_total + (oracle_ms_total - res.saved_cost) + ctrl_ms
            wall_sav_pct = 100.0 * (oracle_ms_total - end2end_ms) / oracle_ms_total
            acc[fn]["call_sav"].append(res.saved_calls_pct)
            acc[fn]["cost_sav"].append(res.saved_cost_pct)
            acc[fn]["wall_sav"].append(wall_sav_pct)
            acc[fn]["breach"].append(1.0 if res.breached else 0.0)
            acc[fn]["excess"].append(float(res.excess))
            acc[fn]["ctrl_ms"].append(ctrl_ms)

    out = {
        "scenario": name,
        "N": N,
        "m": m,
        "n_trials_fast": n_fast,
        "n_trials_seq": n_seq,
        "pilot_diff_rate": round(float(np.mean(p_diffs)), 4),
        "target_diff_rate": round(float(np.mean(t_diffs)), 4),
        "proxy_acc": round(float(np.mean(target_data["preds_proxy"] == target_data["labels"])), 4),
        "oracle_acc": round(float(np.mean(target_data["preds_oracle"] == target_data["labels"])), 4),
        "proxy_ms_mean": round(proxy_ms_total / N, 3),
        "oracle_ms_mean": round(oracle_ms_total / N, 3),
        "speedup_ratio": round(oracle_ms_total / max(proxy_ms_total, 1e-6), 2),
        "ceiling_pct": round(sharp_ceiling_pct(N, m, alpha), 2),
        "methods": {},
    }
    for fn in methods:
        out["methods"][fn] = {
            "saved_calls_pct": round(float(np.mean(acc[fn]["call_sav"])), 2),
            "saved_oracle_ms_pct": round(float(np.mean(acc[fn]["cost_sav"])), 2),
            "end2end_wall_sav_pct": round(float(np.mean(acc[fn]["wall_sav"])), 2),
            "breach_rate": round(float(np.mean(acc[fn]["breach"])), 4),
            "mean_excess": round(float(np.mean(acc[fn]["excess"])), 4),
            "controller_ms": round(float(np.mean(acc[fn]["ctrl_ms"])), 2),
            "n_trials": len(acc[fn]["breach"]),
        }
    return out


def main():
    t0 = time.time()
    bundle = build_or_load_vlm_cache(DATA_CACHE)
    data = bundle["data"]

    pacs_pilot = _slice_dict(data["PACS_photo"], 0, 500)
    scenarios = [
        ("OxfordPets_37cls_InDomain", _slice_dict(data["OxfordPets"], 0, 500), _slice_dict(data["OxfordPets"], 500, 2000), 0.02, 0.05, 1000, 80, 6),
        ("PACS_Photo_InDomain", pacs_pilot, _slice_dict(data["PACS_photo"], 500, len(data["PACS_photo"]["labels"])), 0.02, 0.05, 1000, 80, 6),
        ("PACS_Photo_to_Art", pacs_pilot, data["PACS_art_painting"], 0.02, 0.05, 1000, 80, 6),
        ("PACS_Photo_to_Cartoon", pacs_pilot, data["PACS_cartoon"], 0.02, 0.05, 1000, 80, 6),
        ("PACS_Photo_to_Sketch", pacs_pilot, data["PACS_sketch"], 0.02, 0.05, 1000, 80, 6),
    ]

    print(f"\n=== G3b: REAL MULTIMODAL VLM CASCADE (1000 FAST / 80 SEQ TRIALS, {N_WORKERS} WORKERS) ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(5, N_WORKERS)) as ex:
        scen_results = list(ex.map(_eval_vlm_scenario, scenarios))

    for res in scen_results:
        sname = res["scenario"]
        print(
            f"\n[{sname}] N={res['N']} m={res['m']} | acc: proxy={res['proxy_acc']:.3f} -> oracle={res['oracle_acc']:.3f} | "
            f"diff: pil={res['pilot_diff_rate']:.3f} tgt={res['target_diff_rate']:.3f} | "
            f"lat: {res['proxy_ms_mean']:.2f}ms vs {res['oracle_ms_mean']:.2f}ms ({res['speedup_ratio']}x)",
            flush=True,
        )
        for mk, mv in res["methods"].items():
            print(
                f"  {mk:22s} | calls={mv['saved_calls_pct']:6.2f}% | wall={mv['end2end_wall_sav_pct']:6.2f}% | "
                f"breach={mv['breach_rate']:.3f} | exc={mv['mean_excess']:.2f} | ctrl={mv['controller_ms']:.1f}ms",
                flush=True,
            )

    out_p = HERE / "results_g3b_vlm_multimodal.json"
    out_p.write_text(
        json.dumps({"meta": bundle["meta"], "scenarios": scen_results, "elapsed_s": round(time.time() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
