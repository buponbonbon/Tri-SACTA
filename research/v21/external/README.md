# Two external sensor datasets

Reproduce from this directory with CPython 3.10.22, NumPy 1.26.4,
SciPy 1.15.3 and scikit-learn 1.7.2. The script downloads and verifies
the two public UCI archives. Choose empty output and source directories
or provide the original ZIPs named 357.zip and 366.zip. The SHA-256
checks on compressed predictions assume the same runtime and compression
library.

    sha256sum -c plan.sha256
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python prepare.py --sources /tmp/v21src --out /tmp/v21data
    sha256sum_list="$PWD/predictions.sha256"
    (cd /tmp/v21data && sha256sum -c "$sha256sum_list")

Each NPZ has cheap features x, cheap class probabilities prob, full model
class predictions expensive and reference labels truth. The corresponding
pilot_ entries repeat the same pilot partition within each corpus. Fit
one pilot policy per corpus. Use the unlabelled evaluation features for
routing. Read expensive only for queried rows until final evaluation.
The prediction archives simulate access decisions. The features include
rolling history on full channels, so per-row full calls are a proxy for
classification work and do not measure physical sensor acquisition.

## Sources and partition sizes

* [Candanedo, 2016. Occupancy Detection. UCI](https://doi.org/10.24432/C5X01N).
  The chronology-based split gives 8,208 training and 2,600 pilot
  minutes plus four evaluation batches of 2,438 minutes each. Datatest
  precedes datatraining in calendar time. Direct score comparisons with
  the official train/test benchmark would conflate different splits.
* [Palumbo, Gallicchio, Pucci and Micheli, 2016. AReM. UCI](https://doi.org/10.24432/C5SS33).
  Session-based splitting gives 28,799 training rows, 3,360 pilot rows
  and three evaluation batches of 3,360 rows. The archive contains
  42,239 usable rows. The provider lists 42,240, but sitting/dataset8.csv
  contains 479 rows. The activity names bending1 and bending2 remain
  separate classes. TIES.md documents the post-window permutation.

See PROTOCOL.md for the split and classifiers. All four Occupancy batches
have cheap-versus-full disagreement below 2% even on the entire batch.
AReM has appreciable disagreement across all three batches. Validation
therefore tests both low-disagreement and high-disagreement settings.
The seven batches share two fitted model pairs and are temporally
dependent within sessions.
