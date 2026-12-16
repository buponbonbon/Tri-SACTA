# V21 video deployment protocol

Locked locally after checking input file formats, before scoring. This is an
engineering test on the train and validation splits of nateraw/kinetics-mini
(revision 9f4ed38128a355c352527209101be3e326471816). Use the four categories
below, in filename order. Exclude only clips with missing/undecodable streams,
record every exclusion and test for duplicate source IDs across splits.

* Two separate binary retrieval decisions, archery versus bowling, and high
  jump versus marching. Use 10 training and 10 held-out clips per class if
  decodable. The unit of evaluation is one clip of up to 10 seconds. Web
  uploads are cut into windows of up to ten seconds.
* Use CLIP ViT-B/32 (Xenova quantized export, single-thread CPU) with fixed
  prompts. Fit a regularized linear model on audio features of training clips.
  Use audio first, then CLIP on the central frame, then a five-frame CLIP
  average plus audio for escalations. Retain the preview frame in that average.
  The reference always computes all five visual embeddings. Escalate when
  the absolute preview margin is below the training 20th percentile per
  task. Report the audio-only classifier's accuracy as a diagnostic. No
  target labels or reference predictions enter routing. This threshold is
  heuristic. The separate finite-batch guarantee does not cover this test.
* Primary endpoint per task is at least 25% reduction in the median elapsed
  time for a complete held-out batch, from compressed bytes in memory to
  decisions, including FFmpeg audio and video decode and feature extraction.
  Compare three paired warm passes, alternating order. Report separate
  initialization costs, first-pass time and an amortization sensitivity for
  cold starts. Include held-out accuracy and output disagreement, required
  calls and paired per-clip outcomes. No quality-based adjustment or retuning.
  Report whether agreement reaches 95% and accuracy loss is at most 5 points.
* CPU measurements exclude download, browser rendering and upload. Tabulate
  both tasks separately. Report when the same clip provides multiple
  observations across timing repetitions. Labels represent clip activities
  and give no ground truth about within-clip boundaries.
