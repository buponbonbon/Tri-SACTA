# V15 R4.1 Reproduction Guide

```powershell
# 1. Synthetic & Verifier CI Tests (CPU-only, no data cache needed)
python -m unittest -v tests/test_v15r4_synthetic.py tests/test_v15r41_synthetic_and_verifier.py

# 2. Run Full R4.1 Pipeline (resumable, uses S0/S1/S2/val/cal caches; checkpoints stored locally in checkpoints/v15_r4_1/)
python -m scripts.v15_r4_1_research.run --stage all --resume

# 3. Independent Strict Verification (must exit 0 for PASS on C01-C16)
python -m scripts.v15_r4_1_research.verify --strict --run-dir results/v15_r4_1
```
