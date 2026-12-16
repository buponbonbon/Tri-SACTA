# V21 internal decision plan

Locked before V21 scoring. V20's four benchmarks are development data.
Two additional UCI sets use the separate external plan. Use seven new
evaluation batches with withheld reference labels and a disjoint pilot.
Use an independent tie permutation per batch. No per-outcome exclusions.

## Targets
* Six datasets. For each declared design, <=20% full audit calls, 2% of
  the whole batch allowed to disagree with full, one-sided risk .05 per
  batch. Count unique full calls including audits. Average equally over
  batches of a dataset. Require +5 percentage points vs strongest matched
  control on >=3 datasets. Also test >=70% of new batches gaining >=5
  points against the best matched control with exact conditional risk
  <=.05. Report even if missed. No pooled or future guarantee.
* Compare whole-batch V20 reuse at 5, 10 and 20%, whole-prefix output
  control, entropy, top-two gap, random, learned disagreement (pilot
  extra trees), a fixed half-prefix audit and a pure counting fallback.
  Modern work informs controls, which are local implementations.
* Choose rank (confidence, entropy, margin, learned risk and their ensemble),
  prefix extent and audit count solely from pilot and cheap target data.
  Optimize estimated expected saved calls via hypergeometric order statistics
  on the pilot. Use the residual quota with exact worst-case protection,
  retain paid answers. Validate truth after decisions. Include ablations.
  Compare 512 matched draws per batch, report exact expectations and exact
  risk where possible. Exact mean is the decision metric for residual rules.
* Test exact identities by enumeration, execute real sparse predictions,
  independently reproduce deterministic results. Quantify quota feasibility.
* Video is a separate application test on two tasks, pretrained CLIP, raw
  input web workflow. Seek >=25% median end-to-end reduction on both.
  Record accuracy, disagreements and any quality limitations.
* Cross-check prior art and disclose overlap. Keep the first attempt, flag
  any subsequent designs as exploratory. No outcome-dependent relaxation.
