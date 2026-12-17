# Video lab

Use the local demo for videos with sound depicting one of the activities
in the selected pair. Each 10-second window is a forced binary decision.
The viewer shows an audio vote, the final prediction, visual calls and wall
time. Seek by selecting a window. Run the five-frame reference separately
to check agreement and export the results in JSON. The local server handles
one job at a time, processes compressed clips in memory and writes no uploads.

## Run

From this directory on Linux with Python 3.12, use a dedicated environment.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    python fetch.py --root data
    python server.py --root data

Open http://127.0.0.1:8121 and choose an MP4, MOV or WebM clip with audio,
0.5–60 seconds, up to 1080p and 64 MiB. Browser playback depends on codec
support. A final fragment under half a second is ignored. To try an example,
run the optional clip download below, then select a file in data/val/archery
and choose the archery versus bowling task. The app always predicts one of
the two activities. It cannot identify unknown activity classes.

## Data and model

[CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32)
supplies matching pretrained vision and text encoders. The quantized ONNX
export and tokenizer are downloaded with SHA-256 verification. A separate
ridge model uses the mean and standard deviation of 32 log spectral bands
from 8 kHz mono audio. Its weights and training thresholds are in audio.json.
Each activity has a fixed text prompt in engine.py. The visual score is
100 times the difference between CLIP cosine similarities to the second
and first prompts. We add the audio score to either the middle-frame
visual score or the mean visual score at 10, 30, 50, 70 and 90% of the
window. If the absolute preview margin is below the training 20th percentile
the gate escalates. The lazy decoder retains the earlier frames and stops
decoding at the midpoint on early exits. Both routes start with one audio
evaluation per clip. Every reference and routed clip uses vision.

The four selected classes from
[Kinetics-mini](https://huggingface.co/datasets/nateraw/kinetics-mini)
provide 40 training and 40 validation clips in total. All 80 source IDs are
distinct. The original clips and pretrained weights remain at the providers.
See inputs.json for the exact names and digests, fetch.py for revisions.
Follow the providers' terms for the model and each video. The validation
splits are small and the labels refer to entire clips. The observed agreement
is descriptive and the gate has no finite-batch guarantee.

## Reproduction

    sha256sum -c protocol.sha256 decoder.sha256
    python verify.py
    python fetch.py --root data --clips
    python benchmark.py --root data --out runs/eager --eager
    python benchmark.py --root data --out runs/lazy
    cmp runs/lazy/audio.json audio.json

The first two commands run offline. Each benchmark invocation refits
audio.json and writes timing.json under its output directory. The saved
eager and lazy reports are timing.json and lazy.json respectively. For
optional browser smoke tests install Playwright with Chromium available at
/usr/bin/chromium. Run python check_web.py --root data while serving locally.

PROTOCOL.md fixed the two tasks and the timing and quality targets.
DECODER.md specifies the follow-up implementation after component profiling
on a training clip. Each test replays the same held-out files in four
paired passes with alternating method order. Timings count compressed
in-memory bytes through CPU decoding, feature extraction, routing and
classification. Each summary uses the median of the last three whole-batch
times for each method. The first pass and model initialization are reported
separately. The cold estimate adds the same measured initialization to both
medians. Disk reads, web upload, playback, downloads and training are outside
the timer. Both benchmarks ran concurrently on a shared AMD EPYC 9V74 host
with one thread per inference model and per video decoder. Wall times can
vary with load. Logs retain first-pass per-clip predictions and all batch
times. The local interface reports single-run times, including window setup.

## Measured results

| Validation task | Audio accuracy | Five-frame / routed accuracy | Frames scored | Eager saving | Lazy reference / route | Lazy saving |
|---|---:|---:|---:|---:|---:|---:|
| Archery or bowling | 90% | 100% / 100% | 44 / 100 | 14.80% | 15.086 / 9.367 s | 37.91% |
| High jump or marching | 50% | 85% / 85% | 44 / 100 | 17.61% | 13.461 / 8.590 s | 36.18% |

Both implementations matched the five-frame decisions on all 40 validation
clips. This still leaves three classification errors on the second task. The
eager implementation missed the 25% timing criterion on both tasks. The lazy
implementation cleared it on both, including in the cold-start sensitivity
(35.78% and 33.92%). The two tasks use the same dataset. No conclusions
about a third task or an unfamiliar upload follow from these timings.

## Audited playback

With the same models, config, clips and thread limits as above, run
python audit_batch.py data followed by python check_audit.py here.
The batch runner checks the pinned files and uses audio.json. It checks
19 uniformly selected clips against the preview gate before releasing
the last one. Any hit forces the five-frame reference on the last clip.
The agreement assertions are regression checks specific to the saved data.
The web demo itself is an unaudited stream. Timing includes one warmup
reference pass excluded from medians, then three alternating paired passes.
The fixed seed supports reproduction. A deployment must use fresh private
randomness independent of the batch. Times depend on the host.
