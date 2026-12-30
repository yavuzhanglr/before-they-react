"""Raw video inference. No feature cache or labels are needed to score a file."""

import argparse
import json
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

import torch

from btr.cli import predict_arrays
from btr.media import Encoder, Reader
from btr.model import restore

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "results" / "audited"
lock = threading.Lock()
torch.set_num_threads(min(3, os.cpu_count() or 1))


@lru_cache(maxsize=1)
def encoder():
    return Encoder(
        str(ROOT / "encoder")
        if (ROOT / "encoder" / "model.safetensors").exists()
        else None
    )


@torch.inference_mode()
def score(path, event=2.8, fold=None, progress=print):
    """Only network weights persist across calls. Re-read and encode each window."""
    if not 2.8 <= event < float("inf"):
        raise ValueError("Select an action at least 2.8 seconds into the file.")
    with lock:
        start = time.monotonic()
        progress("Decoding MP4…")
        with Reader(path) as media:
            av = media.a is not None
            if fold and not av:
                raise ValueError("Use the bundled clip with its audio track.")
            checkpoint = fold or ("predictor.pt" if av else "video.pt")
            net, stats, meta = restore(MODELS / checkpoint)
            progress(
                "Loading VideoMAE…"
                if not encoder.cache_info().currsize
                else "Encoding frames…"
            )
            enc = encoder()
            progress(
                "Processing 16 frames and audio…" if av else "Processing 16 frames…"
            )
            v, a, pts = enc.extract(media, event + 0.2, 3.0, with_audio=av)
        assert max(pts) < event + 0.2
        progress("Running GRU…")
        r = predict_arrays(v, a, pts, event, net, stats, meta)
        r.update(model=checkpoint, compute_s=round(time.monotonic() - start, 2))
        return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--event", type=float, default=2.8)
    args = p.parse_args()
    print(json.dumps(score(args.file, args.event), indent=2))


@torch.inference_mode()
def compare(path, event, fold, progress, inputs=lambda *args: None):
    from btr.media import logmel
    import numpy as np

    with lock:
        start = time.monotonic()
        progress("Decoding the input window…")
        with Reader(path) as media:
            end = event + 0.2
            images, pts = media.frames(end)
            assert max(pts) < end
            wave = media.waveform(end) if media.a is not None else None
            inputs(images, pts - event + 2.8, wave)
            progress(
                "Extracting log-mel features…"
                if wave is not None
                else "Silent file • video only"
            )
            a = logmel(wave) if wave is not None else np.zeros((8, 80), np.float32)
        progress("Loading VideoMAE…")
        enc = encoder()
        progress("Encoding 16 RGB frames…")
        v = enc.encode(images)
        results = {}
        for m in ["video", "audio", "av"] if wave is not None else ["video"]:
            progress(
                "Running "
                + dict(video="video", audio="audio", av="combined")[m]
                + " GRU…"
            )
            name = (
                (m + "_" if m != "av" else "") + fold
                if fold
                else ("predictor" if m == "av" else m) + ".pt"
            )
            net, stats, meta = restore(MODELS / name)
            assert net.mode == m
            results[m] = predict_arrays(v, a, pts, event, net, stats, meta)

        return results, time.monotonic() - start
