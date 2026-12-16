"""Fetch and checksum the exact public model exports and optional test inputs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import argparse
import json


MODEL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
DATA = "https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/9f4ed38128a355c352527209101be3e326471816/"


def fetch(root, key, digest):
    path = root / key
    if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
        return
    if key.endswith(".mp4"):
        url = DATA + key
    else:
        url = MODEL + ("onnx/" if key.endswith(".onnx") else "") + key
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA256 for {key}")
    path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--clips", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("inputs.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        tasks = [
            pool.submit(fetch, args.root, k, v)
            for k, v in manifest.items()
            if args.clips or not k.endswith(".mp4")
        ]
        for future in tasks:
            future.result()
    print(len(tasks), "inputs verified")
