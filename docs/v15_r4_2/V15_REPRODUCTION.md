# V15 R4.2 Reproduction Commands

```powershell
# 1. CPU-Only CI Suite (Mechanism Recovery, Adversarial Mutation, Verifier Tests)
python -m unittest -v tests/test_v15r3_phase_a.py tests/test_v15r4_synthetic.py tests/test_v15r41_synthetic_and_verifier.py tests/test_v15r42_integrity_and_mutations.py

# 2. Full Repository Regression & R4.2 Integrity Suite (14 files, 103 tests)
python -m unittest -v tests/test_v15r3_phase_a.py tests/test_v15r4_synthetic.py tests/test_v15r41_synthetic_and_verifier.py tests/test_v15r42_integrity_and_mutations.py tests/test_v14_3_synthetic_env.py tests/test_v14_1_formal_and_synthetic.py tests/test_v14_2_formal_and_controls.py tests/test_v13_2_evaluator_regression.py tests/test_v13_2_runtime_safety.py tests/test_v13_2_verifier_adversarial.py tests/test_v13_2_phase2_pipeline.py tests/test_phase3_audit_integrity.py tests/test_phase3_network_emulation.py tests/test_phase3_rectified_transport.py

# 3. Full R4.2 Targeted Freeze Pipeline (reuses valid R4.1 checkpoints/banks + E1 nested 5x5 OOF + 60,480-cell replay)
python -m scripts.v15_r4_2_research.run --stage all --workers 8 --resume

# 4. Independent Strict Acceptance Verifier (exits nonzero on any missing/forged local gate C01-C16)
python -m scripts.v15_r4_2_research.verify --strict --run-dir results/v15_r4_2
```
