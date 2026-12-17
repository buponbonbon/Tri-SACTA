"""CPU audiovisual classifier. The gate never observes the held-out labels."""

import io
from time import perf_counter

import av
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


TASKS = {
    "target": ("archery", "bowling"),
    "movement": ("high_jump", "marching"),
}
PROMPTS = {
    "archery": "a photo of a person practicing archery with a bow and arrow",
    "bowling": "a photo of a person bowling a ball in a bowling alley",
    "high_jump": "a photo of an athlete performing the high jump over a bar",
    "marching": "a photo of a group of people marching in a parade",
}
MAX_SECONDS = 60
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def open_media(blob):
    if len(blob) > 64 * 1024 * 1024:
        raise ValueError("Choose a file under 64 MiB.")
    container = av.open(
        io.BytesIO(blob), options={"protocol_whitelist": "file-disabled"}
    )
    if container.format.name.split(",")[0] not in {"mov", "matroska"}:
        container.close()
        raise ValueError("Use MP4, MOV or WebM.")
    if not container.streams.audio or not container.streams.video:
        container.close()
        raise ValueError("This demo needs both audio and video.")
    video = container.streams.video[0]
    video.thread_count = 1
    if video.width * video.height > 1920 * 1080:
        container.close()
        raise ValueError("Maximum resolution is 1080p.")
    return container


def duration(blob):
    with open_media(blob) as media:
        if not media.duration:
            raise ValueError("The video must have a known duration.")
        seconds = media.duration / av.time_base
        if seconds < 0.5 or seconds > MAX_SECONDS + 0.1:
            raise ValueError("Choose a clip between 0.5 and 60 seconds.")
        return seconds


def waveform(blob, start, stop):
    with open_media(blob) as media:
        if start:
            media.seek(int(start * av.time_base))
        samples = []
        resample = av.AudioResampler(format="flt", layout="mono", rate=8000)
        for frame in media.decode(audio=0):
            if frame.time is None or frame.time < start:
                continue
            if frame.time >= stop:
                break
            for out in resample.resample(frame):
                samples.append(out.to_ndarray().ravel())
    if not samples:
        raise ValueError("No decodable audio in this window.")
    return np.concatenate(samples)


def audio_features(blob, start, stop):
    x = waveform(blob, start, stop)
    x = np.pad(x, (0, max(256 - len(x), 0)))
    windows = np.lib.stride_tricks.sliding_window_view(x, 256)[::128]
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(256)))[:, 1:]
    bands = np.log1p(spectrum.reshape(-1, 32, 4).mean(axis=2))
    return np.r_[bands.mean(0), bands.std(0)]


def frame_stream(blob, start, stop):
    points = start + (stop - start) * np.arange(0.1, 1, 0.2)
    selected = 0
    with open_media(blob) as media:
        if start:
            media.seek(int(start * av.time_base))
        for i, frame in enumerate(media.decode(video=0)):
            if i > 2500:
                raise ValueError("Unsupported frame rate.")
            if frame.time is None or frame.time < points[selected]:
                continue
            while selected < 5 and frame.time >= points[selected]:
                selected += 1
                yield frame
            if selected == 5:
                break
    if selected != 5:
        raise ValueError("Incomplete video track.")


class Clip:
    def __init__(self, root):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1

        def session(name):
            return ort.InferenceSession(
                str(root / (name + "_model_quantized.onnx")),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        self.vision = session("vision")
        text = session("text")
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.embedding = {}
        for k, prompt in PROMPTS.items():
            ids = np.array([tok.encode(prompt).ids], dtype=np.int64)
            self.embedding[k] = unit(text.run(None, {"input_ids": ids})[0])[0]

    def visual_score(self, frame, task):
        scale = 224 / min(frame.width, frame.height)
        resized = frame.to_ndarray(
            width=round(frame.width * scale),
            height=round(frame.height * scale),
            format="rgb24",
        )
        y, x = [(s - 224) // 2 for s in resized.shape[:2]]
        image = (
            resized[y : y + 224, x : x + 224].astype(np.float32) / 255 - MEAN
        ) / STD
        inputs = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        vec = unit(self.vision.run(None, {"pixel_values": inputs})[0])[0]
        first, second = TASKS[task]
        return float(100 * (vec @ (self.embedding[second] - self.embedding[first])))


def fit(clip, data, task):
    rows = []
    for label, name in enumerate(TASKS[task]):
        for path in sorted((data / "train" / name).glob("*.mp4")):
            blob = path.read_bytes()
            stop = min(10, duration(blob))
            x = audio_features(blob, 0, stop)
            center = clip.visual_score(list(frame_stream(blob, 0, stop))[2], task)
            rows.append((x, center, 2 * label - 1))
    x, center, signs = map(np.array, zip(*rows))
    mean = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - mean) / scale
    weights = np.linalg.solve(z.T @ z + 64 * np.eye(z.shape[1]), z.T @ signs)
    threshold = np.quantile(np.abs(center + z @ weights), 0.20)
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
        threshold=float(threshold),
    )


def predict(clip, config, task, blob, start, stop, full=False, eager=False, audit=False):
    before = perf_counter()
    settings = config[task]
    features = audio_features(blob, start, stop)
    audio = float(
        ((features - settings["mean"]) / settings["scale"]) @ settings["weights"]
    )
    stream = frame_stream(blob, start, stop)
    try:
        images = list(stream) if eager or full else [next(stream) for _ in range(3)]
        preview = clip.visual_score(images[2], task)
        scores = [preview]
        if full or abs(preview + audio) < settings["threshold"]:
            if len(images) == 3:
                images.extend(stream)
            scores.extend(clip.visual_score(images[i], task) for i in (0, 1, 3, 4))
    finally:
        stream.close()
    elapsed = round(1000 * (perf_counter() - before), 2)
    return dict(
        start=round(start, 2),
        stop=round(stop, 2),
        ms=elapsed,
        audio=int(audio > 0),
        label=int(np.mean(scores) + audio > 0),
        calls=len(scores),
        margin=round(abs(preview + audio), 3),
        **({"proxy": int(np.mean(scores) + audio > 0)
             if abs(preview + audio) < settings["threshold"]
             else int(preview + audio > 0)} if audit else {}),
    )
