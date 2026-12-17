# Decoder implementation check

The eager implementation decodes the full video through the 90% time point
on all clips before running the gate. A component timing measurement on one
training clip showed that frame decoding takes much of the budget. Before
completing the initial trial, add an alternate lazy decoder with the identical
fixed prompts, models, threshold, windows, frame positions, sample sizes,
timing rules and endpoints. Decode to 50% of the clip, retaining earlier
candidate frames, and resume to 90% only when needed. Require exact output
and call-count parity with eager execution on all held-out clips. Report both
timings, including the eager reference. Use the lazy implementation online.
