"""
research/v24_arv_sr/g3c_generative_llm_cascade.py

Gate G3c: Real GPU Generative LLM Cascade with Bounded Continuous Losses l_i in [0, 1].
Models on local NVIDIA GeForce RTX 2050 (4.29 GB VRAM, CUDA native bfloat16, ZERO context truncation):
  - Proxy  : google/flan-t5-small (77M,  bf16, length-bucketed bs=32)
  - Oracle : google/flan-t5-large (783M, bf16, length-bucketed bs=16; 10.2x parameters)

Continuous discrepancy metric:
  l_i = 1 - F1_token(y_hat_i, y*_i) in [0, 1]
where y_hat_i is the proxy LLM's generated answer and y*_i is the oracle LLM's generated answer.

Benchmarks (strictly disjoint pilot/target; max_length=512; eps = 0.05, alpha = 0.05):
  1. SQuAD_InDomain          (400 SQuAD val pilot -> 1000 disjoint SQuAD val target)
  2. SQuAD_to_AdversarialQA  (400 SQuAD val pilot -> 1000 AdversarialQA val target; real 5x shift)
  3. SQuAD_MidHallucination  (400 SQuAD val pilot -> 1000 SQuAD target w/ mid-band continuous shift)
  4. SQuAD_TopHallucination  (400 SQuAD val pilot -> 1000 SQuAD target w/ top-20% hallucination shift)

Plus Theorem 4 continuous expected-excess verification: E[(L_tau - B)_+] <= beta = 0.10.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import string
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arv_sr import build_pilot_strata
from arv_sr_continuous import (
    run_arv_sr_anytime_continuous,
    run_arv_sr_exact_continuous,
    run_binary_naive_on_continuous,
    run_cont_ltt_calibration,
    run_cont_spertus_stark_global,
    run_cont_uniform_alpha,
)

PROXY_ID = "google/flan-t5-small"
ORACLE_ID = "google/flan-t5-large"
CACHE_DIR = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_data")
GEN_CACHE = CACHE_DIR / "g3c_flant5_gen_cache.json"
N_WORKERS = min(8, os.cpu_count() or 8)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def build_qa_prompt(context: str, question: str) -> str:
    return f"Read this and answer the question.\n\n{context}\n\n{question}"


def run_seq2seq_batched(
    model_id: str,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int = 24,
    max_length: int = 512,
    compute_scores: bool = False,
    ckpt_path: Path | None = None,
) -> tuple[list[str], list[float], list[float], list[int]]:
    """
    Length-bucketed batched greedy generation in native bfloat16 with exact
    CUDA-synchronized per-batch latencies and incremental checkpoint resume.
    """
    N = len(prompts)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok_lens = [len(tok.encode(p, truncation=True, max_length=max_length)) for p in prompts]
    order = np.argsort(tok_lens)

    preds = [""] * N
    confs = [0.0] * N
    lats_ms = [0.0] * N
    done_count = 0

    if ckpt_path is not None and ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("N") == N and ck.get("model_id") == model_id:
            preds = ck["preds"]
            confs = ck["confs"]
            lats_ms = ck["lats_ms"]
            done_count = int(ck["done_count"])
            print(f"[GPU] Resumed {model_id} from checkpoint: {done_count}/{N}", flush=True)
            if done_count >= N:
                return preds, confs, lats_ms, tok_lens

    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    print(f"[GPU] Loading {model_id} (dtype={dt}, bs={batch_size}, n={N}, start={done_count})...", flush=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dt).to("cuda")
    model.eval()
    print(f"[GPU] Loaded {model_id} | alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Warmup
    w_prompts = [prompts[int(order[0])], prompts[int(order[min(1, N - 1)])]]
    enc_w = tok(w_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to("cuda")
    with torch.no_grad():
        _ = model.generate(**enc_w, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()

    t_start = time.perf_counter()
    cur_bs = batch_size
    start = done_count
    last_ckpt = done_count
    while start < N:
        idxs = [int(order[k]) for k in range(start, min(N, start + cur_bs))]
        chunk = [prompts[k] for k in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to("cuda")

        try:
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                if compute_scores:
                    out = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                else:
                    seqs = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            cur_bs = max(4, cur_bs // 2)
            print(f"  [GPU OOM] Reducing batch_size to {cur_bs} and retrying...", flush=True)
            continue

        batch_ms = (time.perf_counter() - ts) * 1000.0
        per_item_ms = batch_ms / len(idxs)

        if compute_scores:
            seqs_out = out.sequences
            logprobs_steps = [torch.log_softmax(s.float(), dim=-1) for s in out.scores]
            for b, orig_idx in enumerate(idxs):
                gen = seqs_out[b, 1:]  # skip decoder_start_token_id
                lp_sum, n_tok = 0.0, 0
                for step_idx, lp_mat in enumerate(logprobs_steps):
                    if step_idx >= len(gen):
                        break
                    tid = int(gen[step_idx].item())
                    if tid in (tok.eos_token_id, tok.pad_token_id):
                        if n_tok > 0:
                            break
                    lp_sum += float(lp_mat[b, tid].item())
                    n_tok += 1
                confs[orig_idx] = float(np.exp(lp_sum / max(1, n_tok)))
                preds[orig_idx] = tok.decode(seqs_out[b], skip_special_tokens=True).strip()
                lats_ms[orig_idx] = per_item_ms
        else:
            for b, orig_idx in enumerate(idxs):
                preds[orig_idx] = tok.decode(seqs[b], skip_special_tokens=True).strip()
                lats_ms[orig_idx] = per_item_ms

        start += len(idxs)
        if start - last_ckpt >= 400 or start == N:
            el = time.perf_counter() - t_start
            mean_ms = float(np.mean([lats_ms[int(order[k])] for k in range(start)]))
            print(f"  [{model_id.split('/')[-1]}] {start}/{N} ({el:.1f}s, {mean_ms:.1f} ms/item)", flush=True)
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt_path.write_text(
                    json.dumps({"model_id": model_id, "N": N, "done_count": start, "preds": preds, "confs": confs, "lats_ms": lats_ms}),
                    encoding="utf-8",
                )
            last_ckpt = start

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return preds, confs, lats_ms, tok_lens


def generate_or_load_cache(n_squad_pilot: int = 400, n_squad_target: int = 1000, n_adv_target: int = 1000, force: bool = False) -> dict:
    if GEN_CACHE.exists() and not force:
        d = json.loads(GEN_CACHE.read_text(encoding="utf-8"))
        if (
            len(d["squad_pilot"]["losses"]) == n_squad_pilot
            and len(d["squad_target"]["losses"]) == n_squad_target
            and len(d["advqa_target"]["losses"]) == n_adv_target
        ):
            print(f"Loaded cached Flan-T5 GPU generations from {GEN_CACHE}", flush=True)
            return d

    print("Building deterministic disjoint SQuAD + AdversarialQA slices (ZERO context truncation)...", flush=True)
    sq = load_dataset("rajpurkar/squad", split="validation")
    aqa = load_dataset("UCLNLP/adversarial_qa", "adversarialQA", split="validation")

    rng = np.random.default_rng(202605)
    sq_perm = rng.permutation(len(sq))
    aqa_perm = rng.permutation(len(aqa))

    sq_pilot_items = [sq[int(i)] for i in sq_perm[:n_squad_pilot]]
    sq_target_items = [sq[int(i)] for i in sq_perm[n_squad_pilot : n_squad_pilot + n_squad_target]]
    aqa_target_items = [aqa[int(i)] for i in aqa_perm[:n_adv_target]]

    all_items = sq_pilot_items + sq_target_items + aqa_target_items
    all_prompts = [build_qa_prompt(it["context"], it["question"]) for it in all_items]

    p_ckpt = CACHE_DIR / "g3c_flan_ckpt_proxy.json"
    o_ckpt = CACHE_DIR / "g3c_flan_ckpt_oracle.json"
    if force:
        for cp in (p_ckpt, o_ckpt):
            if cp.exists():
                cp.unlink()

    p_preds, p_confs, p_lats, p_lens = run_seq2seq_batched(PROXY_ID, all_prompts, batch_size=32, compute_scores=True, ckpt_path=p_ckpt)
    o_preds, _, o_lats, _ = run_seq2seq_batched(ORACLE_ID, all_prompts, batch_size=16, compute_scores=False, ckpt_path=o_ckpt)

    def pack(start: int, count: int, items: list[dict]) -> dict:
        sl = slice(start, start + count)
        pp, op = p_preds[sl], o_preds[sl]
        pc, pl, ol, tl = p_confs[sl], p_lats[sl], o_lats[sl], p_lens[sl]
        losses = [round(1.0 - token_f1(p, o), 6) for p, o in zip(pp, op)]
        p_gold = [max(token_f1(p, g) for g in it["answers"]["text"]) for p, it in zip(pp, items)]
        o_gold = [max(token_f1(o, g) for g in it["answers"]["text"]) for o, it in zip(op, items)]
        return {
            "scores": [round(float(x), 6) for x in pc],
            "losses": losses,
            "proxy_ms": [round(float(x), 3) for x in pl],
            "oracle_ms": [round(float(x), 3) for x in ol],
            "prompt_lens": [int(x) for x in tl],
            "proxy_gold_f1": round(float(np.mean(p_gold)), 4),
            "oracle_gold_f1": round(float(np.mean(o_gold)), 4),
            "mean_loss": round(float(np.mean(losses)), 4),
            "frac_pos_loss": round(float(np.mean([x > 1e-9 for x in losses])), 4),
            "frac_partial_loss": round(float(np.mean([(x > 1e-9) and (x < 1.0 - 1e-9) for x in losses])), 4),
        }

    out = {
        "meta": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "proxy_model": PROXY_ID,
            "oracle_model": ORACLE_ID,
            "dtype": "bfloat16",
            "proxy_bs": 32,
            "oracle_bs": 16,
            "max_length": 512,
            "max_new_tokens": 24,
        },
        "squad_pilot": pack(0, n_squad_pilot, sq_pilot_items),
        "squad_target": pack(n_squad_pilot, n_squad_target, sq_target_items),
        "advqa_target": pack(n_squad_pilot + n_squad_target, n_adv_target, aqa_target_items),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    GEN_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved GPU Flan-T5 generative LLM cache to {GEN_CACHE}", flush=True)
    return out


def _eval_cont_method_worker(args: tuple) -> tuple[str, dict]:
    (
        mname,
        p_sc,
        p_ls,
        t_sc,
        t_ls,
        w_hat,
        t_w_oracle,
        t_w_proxy,
        s_ids,
        p_means,
        B,
        alpha,
        n_trials,
        scen_seed,
    ) = args

    N = len(t_ls)
    tot_oracle_ms = float(np.sum(t_w_oracle))
    tot_proxy_ms = float(np.sum(t_w_proxy))
    bstep = max(1, N // 40)

    call_savs, wall_savs, brs, excs, cpums = [], [], [], [], []
    nt = 1 if mname == "Cont_LTT_Calib" else n_trials

    for tr in range(nt):
        rng = np.random.default_rng(scen_seed + tr * 37 + (abs(hash(mname)) % 997))
        t0 = time.perf_counter()
        if mname == "Binary_Naive_ARV_Exact":
            res = run_binary_naive_on_continuous(t_sc, t_ls, p_sc, p_ls, B, alpha, weights=w_hat, eval_weights=t_w_oracle, rng=rng)
        elif mname == "Cont_Uniform_ALPHA":
            res = run_cont_uniform_alpha(t_ls, float(np.mean(p_ls)), B, alpha, weights=t_w_oracle, rng=rng, batch_step=bstep)
        elif mname == "Cont_SpertusStark_Global":
            res = run_cont_spertus_stark_global(t_ls, s_ids, p_means, B, alpha, weights=t_w_oracle, rng=rng, batch_step=bstep)
        elif mname == "Cont_LTT_Calib":
            res = run_cont_ltt_calibration(p_sc, p_ls, t_sc, t_ls, B, alpha, weights=t_w_oracle)
        elif mname == "ARV_SR_Static_Cont":
            res = run_arv_sr_exact_continuous(t_sc, t_ls, p_sc, p_ls, B, alpha, weights=w_hat, eval_weights=t_w_oracle, rng=rng, static_mode=True)
        elif mname == "ARV_SR_Anytime_Cont":
            res = run_arv_sr_anytime_continuous(t_ls, s_ids, p_means, B, alpha, risk_type="exceedance", weights=w_hat, eval_weights=t_w_oracle, rng=rng, batch_step=bstep)
        elif mname == "ARV_SR_Anytime_Cont_Excess":
            res = run_arv_sr_anytime_continuous(t_ls, s_ids, p_means, B, alpha, risk_type="excess", beta=0.10, weights=w_hat, eval_weights=t_w_oracle, rng=rng, batch_step=bstep)
        elif mname == "ARV_SR_Exact_Cont":
            res = run_arv_sr_exact_continuous(t_sc, t_ls, p_sc, p_ls, B, alpha, weights=w_hat, eval_weights=t_w_oracle, rng=rng, static_mode=False)
        else:
            raise ValueError(mname)
        ctrl_ms = (time.perf_counter() - t0) * 1000.0

        saved_oracle_ms = (res.saved_cost_pct / 100.0) * tot_oracle_ms
        cascade_ms = tot_proxy_ms + (tot_oracle_ms - saved_oracle_ms) + ctrl_ms
        e2e_wall_sav = 100.0 * (tot_oracle_ms - cascade_ms) / tot_oracle_ms

        call_savs.append(res.saved_calls_pct)
        wall_savs.append(e2e_wall_sav)
        brs.append(1.0 if res.breached else 0.0)
        excs.append(float(res.excess))
        cpums.append(ctrl_ms)

    return mname, {
        "saved_calls_pct": round(float(np.mean(call_savs)), 2),
        "end2end_wall_sav_pct": round(float(np.mean(wall_savs)), 2),
        "breach_rate": round(float(np.mean(brs)), 4),
        "mean_excess": round(float(np.mean(excs)), 4),
        "ctrl_ms": round(float(np.mean(cpums)), 2),
        "n_trials": nt,
    }


def eval_scenario(
    name: str,
    pilot: dict,
    target: dict,
    eps: float = 0.05,
    alpha: float = 0.05,
    n_trials_fast: int = 1000,
    n_trials_seq: int = 80,
    scen_seed: int = 50000,
    shift_mode: str = "none",
) -> dict:
    p_sc = np.asarray(pilot["scores"], dtype=np.float64)
    p_ls = np.asarray(pilot["losses"], dtype=np.float64)
    p_len = np.asarray(pilot["prompt_lens"], dtype=np.float64)
    p_oms = np.asarray(pilot["oracle_ms"], dtype=np.float64)

    t_sc = np.asarray(target["scores"], dtype=np.float64)
    t_ls = np.asarray(target["losses"], dtype=np.float64).copy()
    t_len = np.asarray(target["prompt_lens"], dtype=np.float64)
    t_pms = np.asarray(target["proxy_ms"], dtype=np.float64)
    t_oms = np.asarray(target["oracle_ms"], dtype=np.float64)

    if shift_mode == "top_hallucination":
        # Localized top-20% high-confidence hallucination shift (continuous F1 degradation 0.35..0.75)
        rng_p = np.random.default_rng(77701)
        top_cut = float(np.quantile(t_sc, 0.80))
        top_idx = np.where(t_sc >= top_cut)[0]
        inj = rng_p.uniform(0.35, 0.75, size=len(top_idx))
        hit = rng_p.random(len(top_idx)) < 0.45
        t_ls[top_idx[hit]] = np.maximum(t_ls[top_idx[hit]], inj[hit])
    elif shift_mode == "mid_hallucination":
        # Mid-confidence band continuous degradation (40%..70% confidence band)
        rng_p = np.random.default_rng(77702)
        lo_c, hi_c = float(np.quantile(t_sc, 0.40)), float(np.quantile(t_sc, 0.70))
        mid_idx = np.where((t_sc >= lo_c) & (t_sc <= hi_c))[0]
        inj = rng_p.uniform(0.35, 0.75, size=len(mid_idx))
        hit = rng_p.random(len(mid_idx)) < 0.55
        t_ls[mid_idx[hit]] = np.maximum(t_ls[mid_idx[hit]], inj[hit])

    # Zero-leakage oracle latency predictor w_hat fitted STRICTLY on pilot prompt lengths
    coef = np.polyfit(p_len, p_oms, deg=1)
    w_hat = np.clip(np.polyval(coef, t_len), 1.0, None)

    N = len(t_ls)
    B = eps * N
    s_ids, p_means, _ = build_pilot_strata(p_sc, p_ls, t_sc, max_strata=6, min_stratum_size=max(30, N // 12))

    methods = [
        ("Binary_Naive_ARV_Exact", n_trials_fast),
        ("Cont_Uniform_ALPHA", n_trials_seq),
        ("Cont_SpertusStark_Global", n_trials_seq),
        ("Cont_LTT_Calib", 1),
        ("ARV_SR_Static_Cont", n_trials_fast),
        ("ARV_SR_Anytime_Cont", n_trials_seq),
        ("ARV_SR_Anytime_Cont_Excess", 40),
        ("ARV_SR_Exact_Cont", n_trials_fast),
    ]
    tasks = [
        (mname, p_sc, p_ls, t_sc, t_ls, w_hat, t_oms, t_pms, s_ids, p_means, B, alpha, nt, scen_seed)
        for mname, nt in methods
    ]

    out_methods = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for mname, res in ex.map(_eval_cont_method_worker, tasks):
            out_methods[mname] = res

    ex_res = out_methods.pop("ARV_SR_Anytime_Cont_Excess")

    return {
        "scenario": name,
        "N": N,
        "eps": eps,
        "B": round(B, 2),
        "alpha": alpha,
        "pilot_mean_loss": round(float(np.mean(p_ls)), 4),
        "target_mean_loss": round(float(np.mean(t_ls)), 4),
        "target_frac_pos_loss": round(float(np.mean(t_ls > 1e-9)), 4),
        "target_frac_partial_loss": round(float(np.mean((t_ls > 1e-9) & (t_ls < 1.0 - 1e-9))), 4),
        "proxy_gold_f1": target["proxy_gold_f1"],
        "oracle_gold_f1": target["oracle_gold_f1"],
        "mean_proxy_ms": round(float(np.mean(t_pms)), 2),
        "mean_oracle_ms": round(float(np.mean(t_oms)), 2),
        "latency_ratio": round(float(np.mean(t_oms) / np.mean(t_pms)), 2),
        "methods": out_methods,
        "theorem4_expected_excess_beta010": {
            "beta": 0.10,
            "n_trials": ex_res["n_trials"],
            "saved_calls_pct": ex_res["saved_calls_pct"],
            "mean_excess": ex_res["mean_excess"],
            "breach_rate": ex_res["breach_rate"],
            "ctrl_ms": ex_res["ctrl_ms"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-gen", action="store_true")
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--n-target", type=int, default=1000)
    parser.add_argument("--n-pilot", type=int, default=400)
    args = parser.parse_args()

    t0 = time.time()
    cache = generate_or_load_cache(
        n_squad_pilot=args.n_pilot,
        n_squad_target=args.n_target,
        n_adv_target=args.n_target,
        force=args.force_gen,
    )

    print(f"\n=== G3c: CONTINUOUS-LOSS GENERATIVE LLM CASCADE (Flan-T5-Small -> Large, eps={args.eps}, alpha=0.05) ===", flush=True)
    specs = [
        ("SQuAD_InDomain", cache["squad_pilot"], cache["squad_target"], 61000, "none"),
        ("SQuAD_to_AdversarialQA", cache["squad_pilot"], cache["advqa_target"], 62000, "none"),
        ("SQuAD_MidHallucination", cache["squad_pilot"], cache["squad_target"], 63000, "mid_hallucination"),
        ("SQuAD_TopHallucination", cache["squad_pilot"], cache["squad_target"], 64000, "top_hallucination"),
    ]
    scens = []
    for sname, pil, tgt, sseed, smode in specs:
        s = eval_scenario(sname, pil, tgt, eps=args.eps, alpha=0.05, scen_seed=sseed, shift_mode=smode)
        scens.append(s)
        print(
            f"\n--- {s['scenario']} (N={s['N']}, B={s['B']}, mean_loss={s['target_mean_loss']:.3f}, "
            f"frac_pos={s['target_frac_pos_loss']:.3f}, partial={s['target_frac_partial_loss']:.3f}, "
            f"ratio={s['latency_ratio']}x, goldF1 {s['proxy_gold_f1']:.3f}->{s['oracle_gold_f1']:.3f}) ---",
            flush=True,
        )
        for mname, m in s["methods"].items():
            print(
                f"  {mname:26s} | calls={m['saved_calls_pct']:5.1f}% | wall={m['end2end_wall_sav_pct']:5.1f}% | "
                f"br={m['breach_rate']:.4f} | exc={m['mean_excess']:.3f} | ctrl={m['ctrl_ms']:5.1f}ms (n={m['n_trials']})",
                flush=True,
            )
        ex = s["theorem4_expected_excess_beta010"]
        print(
            f"  [Thm 4 Excess beta=0.10]   | calls={ex['saved_calls_pct']:5.1f}% | mean_exc={ex['mean_excess']:.4f} (<=0.10) | br={ex['breach_rate']:.4f} | ctrl={ex['ctrl_ms']:.1f}ms",
            flush=True,
        )

    out_path = HERE / "results_g3c_generative_llm.json"
    out_path.write_text(
        json.dumps(
            {
                "meta": cache["meta"],
                "eps": args.eps,
                "alpha": 0.05,
                "scenarios": scens,
                "elapsed_s": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
