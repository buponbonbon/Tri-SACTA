# Experimental & Verification Protocol (`ARV-SR`)

**Framework:** Adaptive Rectifying Verification with Selective Release (`ARV-SR`, Theorems 1--5)  
**Binary Risk Specification:** $\alpha = 0.05$, batch allowance $m = \lfloor \varepsilon N \rfloor$ with primary $\varepsilon = 0.02$ (sensitivity across $\varepsilon \in \{0.01, 0.02, 0.05\}$, $\alpha \in \{0.01, 0.05, 0.10\}$), binary expected excess $\mathbb{E}[(R_\tau - m)_+] \le \beta = 0.05$.  
**Continuous Risk Specification:** $\ell_i \in [0, 1]$, batch allowance $B = \varepsilon N$ with primary $\varepsilon = 0.05, N = 1000 \implies B = 50.0$, $\alpha = 0.05$, continuous expected excess $\mathbb{E}[(L_\tau - B)_+] \le \beta = 0.10$.

## Verification Checklist (`verify_v24.py --strict`)

1. **Protocol Integrity (`protocol.sha256`):** Verifies SHA-256 checksums of `G0_PRIOR_ART_AND_CLAIMS.md` and `PROTOCOL.md`.
2. **Exhaustive Non-Monte Carlo Mathematical Proofs (`test_g1_exact_enumeration.py`, 12 tests):**
   - Beta-Binomial WoR conjugacy (`< 1e-12`), $O(|S|\cdot C^2)$ min-plus DP vs. brute force (`< 1e-11`), exhaustive Theorem 2 exceedance & expected excess, drag-free weighted prefix e-process, Proposition 1 constructive counterexample (`0.75 > 0.50`), Theorem 1 sharp ceiling, binary Kelly ALPHA-WoR identity (`< 1e-11`), exhaustive Theorem 3 across all $2^{10} = 1{,}024$ adversarial binary tapes.
   - Continuous proofs: Theorem 4 closed-form analytic interval lower envelope (`< 1e-10`, including degenerate $a=b$ intervals), exhaustive $6! = 720$ Continuous ALPHA-WoR permutation martingale identity (`< 1e-11`), exhaustive 576-trajectory Theorem 4 continuous anytime exceedance & expected excess, and exhaustive $\binom{10}{4}=210$ / $\binom{12}{6}=924$ Lemma 2 & Theorem 5 Hinge-Hypergeometric convex-order & rank-crossing proofs.
3. **Zero Target-Label Leakage & Repository Boundary:** Verifies `build_pilot_strata` takes zero target labels, separates pilot-predicted latency weights from CUDA-synchronized target evaluation weights, enforces strictly unseen `SST-2` validation splits ($272$ pilot + $600$ target), and confirms zero `.tex`/`.pdf` manuscript artifacts inside `research/v24_arv_sr/`.
4. **Tabular & Distribution-Shift Benchmarks (`g2_benchmark.py`, `g4_sota_showdown.py`):** 16 UCI corpora (500 fast / 50 sequential trials) + 10 mid-/top-stratum shifted batches + comparator budget sensitivity (`5%/10%/15%`) + 500-trial heterogeneous cost-aware ablation + binary expected-excess scaling.
5. **Real GPU NLP Cascade (`g3_gpu_transformer_cascade.py`):** `DistilBERT-SST2` (66M) $\to$ `SiEBERT-RoBERTa-Large` (355M) on NVIDIA RTX 2050 FP16 across `IMDB`, `Yelp`, strictly unseen `SST-2 Val`, `SST-2 -> IMDB`, and `SST-2 -> Yelp` (1,000 fast / 80 seq trials), plus $N=20 \to 2000$ phase-transition sweep.
6. **Real GPU Multimodal VLM Cascade (`g3b_vlm_multimodal_cascade.py`):** `SigLIP-Base-224` (203M) $\to$ `SigLIP-Large-384` (652M) across 37-class `Oxford-IIIT Pet` and `PACS` (`Photo -> Art/Cartoon/Sketch`, 1,000 fast / 80 seq trials).
7. **Real GPU Generative QA LLM Cascade (`g3c_generative_llm_cascade.py`):** `Flan-T5-Small` (77M) $\to$ `Flan-T5-Large` (783M) in native `bfloat16` (`max_length=512`, continuous loss $\ell_i = 1 - \mathrm{F1}(\hat{y}_i, y_i^\star)$) across `SQuAD` v1.1, `SQuAD Mid-Shift`, `SQuAD Top-Hallucination`, and `SQuAD -> AdversarialQA` (1,000 fast / 80 anytime / 40 expected-excess trials).
8. **Deterministic Seed Replay:** Confirms bit-exact deterministic reproducibility of `ARV-SR-Exact` under fixed random seeds.
