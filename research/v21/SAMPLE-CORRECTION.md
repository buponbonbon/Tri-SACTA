# Simulation correction

Sample priority keys in the initial replay used 32-bit floats and reused the
ranking seed. The corrected paired replay uses uniform permutations of all
item indices with a separate seed domain. Each policy receives the first
requested number of its own domain in the common permutation. This fixes
priority ties and separates target draws from randomized pilot training
splits and ranking ties. The candidate set, locked targets, selected
designs, exact risk and exact mean of every residual rule are unchanged.
Empirical breach counts, accuracy changes and sparse first draws use the
corrected replay.
