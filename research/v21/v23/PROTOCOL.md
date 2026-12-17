# V23 locked evaluation
Five UCI sources new to the V22 comparison. Use sat.trn only, white wine
quality as recorded, 21-feature Waveform, Page Blocks and Spambase.
For seeds 23, 42, 101 split stratified 50/20/30 train/pilot/test by first
setting aside 30%, then 2/7 of remainder for pilot. Use each seed for both
splits and both 100-tree ExtraTrees classifiers (first four vs all columns).
Use disjoint consecutive blocks of 50 within each shuffled test partition,
discard tail. Seeds overlap. Average within seed, then seeds, then datasets.
V22 unchanged versus optimized randomized single look. Stronger comparator
uses same LP restricted to t=0,5,...45 plus terminal 49. Common pilot,
uniform order, one disagreement free, worst expected excess <=0.05,
and breach probability <=0.05 over all 51 totals (tolerance 1e-8).
Require replay feasibility and nesting of pilot objectives to 1e-6 calls.
Replication gate: >=1 percentage point macro gain over single and >=4/5
positive dataset deltas (>1e-6 pp). Incremental gate: >=0.25 pp over
grouped and >=4/5 positive. Report per-seed deltas and leave-one-dataset-out
sensitivity, no IID claim for repeated splits. Count savings only.
No replacement of failed datasets or tuning on outcomes.
