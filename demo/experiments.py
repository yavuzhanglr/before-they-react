"""Counterfactual inputs and spatial occlusion using the original model."""

import numpy as np


def analyse(path, event, fold, progress, alive=lambda: True):
    from direct import Reader, encoder, lock, restore, MODELS, predict_arrays
    from btr.media import logmel

    with lock:
        with Reader(path) as reader:
            x, pts = reader.frames(event + 0.2)
            y = reader.waveform(event + 0.2) if reader.a is not None else None
        enc = encoder()
        name = fold or ("predictor.pt" if y is not None else "video.pt")
        net, stats, meta = restore(MODELS / name)

        def score(v, a):
            return predict_arrays(v, a, pts, event, net, stats, meta)["scores"][
                "response"
            ]

        v = enc.encode(x)
        audio = logmel(y) if y is not None else np.zeros((8, 80), np.float32)
        base = score(v, audio)
        progress("Original", base)
        if y is not None:
            progress("Muted", score(v, logmel(np.zeros_like(y))))
            noise = np.random.default_rng(17).normal(0, 0.03, y.shape)
            progress("White noise", score(v, logmel(np.clip(y + noise, -1, 1))))
        if not alive():
            return
        progress("Black frames", score(enc.encode(np.zeros_like(x)), audio))
        if not alive():
            return
        progress(
            "Shuffled frames",
            score(enc.encode(x[np.random.default_rng(17).permutation(len(x))]), audio),
        )
        drops = []
        for j in range(9):
            if not alive():
                return
            r, c = divmod(j, 3)
            z = x.copy()
            z[
                :, r * 224 // 3 : (r + 1) * 224 // 3, c * 224 // 3 : (c + 1) * 224 // 3
            ] = [124, 116, 104]
            drops.append(base - score(enc.encode(z), audio))
            progress("map", drops.copy())
        return drops
