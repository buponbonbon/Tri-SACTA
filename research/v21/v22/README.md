# V22 sequential audit

Python 3.12, NumPy 2.3.5, SciPy 1.17.0. Inside v22/ run
OPENBLAS_NUM_THREADS=1 python reproduce.py
then python verify.py. The former re-solves all 39 programs from pilot rates and
block histograms. The latter enumerates all binary sequences of lengths 3 to 8
and reports the macro comparison. From v21/ check sha256sum -c v22/lock.sha256.
This local checksum records the analysis plan, not an external preregistration.

To regenerate results.json use python flow.py PATH_TO_ORIGINAL_NPZ PATH_TO_BEAN_LETTER_NPZ
from v22/. Data preparation is documented in ../README.md and ../revision/README.md.
The original folder should contain only the 11 benchmark tapes.
Results fields give saved percentage, max breach probability and max expected
excess over all 51 totals. Policy entries q[t*(t+1)//2+h] specify conditional
release probabilities. For single look draw t from z first. A rejected single
look continues to 49 calls. All methods require a uniform random permutation.
The browser video app is separate and does not use these policies.
