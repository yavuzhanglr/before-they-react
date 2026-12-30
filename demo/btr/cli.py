"""Command line entry points for training, feature extraction and inference."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import data, model
from .media import Encoder, Reader


def extract(rows, root, dest, length, backbone=None):
    videos, audios, times = [], [], []
    encoder = Encoder(backbone)
    stream = None
    try:
        for j, r in enumerate(rows):
            path = str(Path(root) / r["file"])
            if stream is None or stream.path != path:
                if stream:
                    stream.close()
                stream = Reader(path)
            v, a, t = encoder.extract(stream, float(r["event_s"]) + data.OFFSET, length)
            videos.append(v)
            audios.append(a)
            times.append(t)
            print(
                f"{j + 1:3}/{len(rows)}  {r['id']}  last input frame {max(t):.3f}s",
                flush=True,
            )
    finally:
        if stream:
            stream.close()
    data.save_cache(dest, rows, videos, audios, times, length)


def predict_file(path, event, net, stats, meta, encoder):
    t = float(event)
    if not np.isfinite(t) or t + data.OFFSET < meta["length"] - 1e-7:
        raise ValueError("Supply a timestamp with enough preceding context.")
    with Reader(path) as stream:
        v, a, pts = encoder.extract(
            stream, t + data.OFFSET, meta["length"], with_audio=net.mode != "video"
        )
    return predict_arrays(v, a, pts, t, net, stats, meta)


def predict_arrays(v, a, pts, t, net, stats, meta):
    p, d = model.infer(net, stats, v[None], a[None])
    return dict(
        task=meta["task"],
        mode=net.mode,
        prediction=meta["labels"][int(p[0].argmax())],
        scores=dict(zip(meta["labels"], map(float, p[0]))),
        delay_if_response_s=round(float(d[0]), 3),
        window_start_s=round(t + data.OFFSET - meta["length"], 4),
        cutoff_s=round(t + data.OFFSET, 4),
        last_frame_s=round(float(pts[-1]), 4),
    )


def heldout_model(rows, j, folder="results/reply"):
    root = Path(folder)
    report = json.loads((root / "metrics.json").read_text())
    if data.digest(rows) != report["manifest"]:
        raise ValueError("Experiment does not match the CSV.")
    group = report["group"]
    name = rows[j][group]
    fold = next(q for q in report["folds"] if q["name"] == name)
    net, stats, meta = model.restore(root / fold["checkpoint"])
    tr = next(train for tag, train, test in data.folds(rows, group) if tag == name)
    if meta["manifest"] != data.digest([rows[i] for i in tr]):
        raise ValueError("Training rows and checkpoint do not match.")
    return net, stats, meta


def demo(tag, remote=False, backbone=None):
    rows = data.read("data/encounters.csv")
    j = next((i for i, r in enumerate(rows) if r["id"] == tag), None)
    if j is None:
        raise ValueError("Unknown example. Check data/encounters.csv")
    net, stats, meta = heldout_model(rows, j)
    row = rows[j]
    t = float(row["event_s"])
    features = "data/features.npz"
    v, a, length = data.load_cache(features, rows)
    x, b = v[j], a[j]
    with np.load(features, allow_pickle=False) as z:
        pts = z["pts"][j]
    if remote:
        from .source import Blocks, Source

        blocks = Blocks(row["source"])
        enc = Encoder(backbone)
        with Reader("remote", opener=lambda: Source(blocks)) as reader:
            x, b, pts = enc.extract(reader, t + data.OFFSET, length)
        print("Transferred MB:", round(sum(map(len, blocks.blocks.values())) / 1e6, 2))
        print(
            "Max absolute feature differences",
            float(abs(x - v[j]).max()),
            float(abs(b - a[j]).max()),
        )
    result = predict_arrays(x, b, pts, t, net, stats, meta)
    result.update(id=tag, held_out=row["session"], observed=row["response"])
    if row["onset_s"]:
        result["observed_delay_s"] = round(float(row["onset_s"]) - t, 3)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Before They React | GTA VI response forecasting"
    )
    cmds = parser.add_subparsers(dest="cmd", required=True)
    for name, desc in [
        ("check", "Validate labels and split independence"),
        ("extract", "Encode labeled clips"),
        ("train", "Run grouped cross-validation and full refit"),
    ]:
        p = cmds.add_parser(name, help=desc)
        p.add_argument("--task", choices=list(data.TASKS), default="reply")
        p.add_argument("--csv", default="data/encounters.csv")
        if name != "extract":
            p.add_argument(
                "--group", choices=["session", "location"], default="session"
            )
        if name == "extract":
            p.add_argument("--root", required=True)
            p.add_argument("--dest", required=True)
            p.add_argument("--length", type=float, choices=(1.0, 2.0, 3.0), default=3.0)
            p.add_argument("--backbone")
        if name == "train":
            p.add_argument("--features", default="data/features.npz")
            p.add_argument("--out", default="runs/new")
            p.add_argument("--epochs", type=int, default=16)
            p.add_argument("--seed", type=int, default=17)
    for name, desc in [
        ("predict", "Score a new gameplay video"),
        ("studio", "Local clip player, forecasting and annotation"),
        ("demo", "Held-out inference on an included example"),
    ]:
        p = cmds.add_parser(name, help=desc)
        p.add_argument("--backbone")
        if name != "demo":
            p.add_argument("--model", default="results/reply/predictor.pt")
        if name == "demo":
            p.add_argument("--id", default="P015-38")
            p.add_argument(
                "--remote", action="store_true", help="Re-encode from the public source"
            )
        if name == "predict":
            p.add_argument("video")
            p.add_argument("--event", type=float, required=True)
        if name == "studio":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    if args.cmd == "studio":
        from .studio import serve

        return serve(args)
    if args.cmd == "demo":
        print(json.dumps(demo(args.id, args.remote, args.backbone), indent=2))
        return
    if args.cmd == "predict":
        ret = predict_file(
            args.video, args.event, *model.restore(args.model), Encoder(args.backbone)
        )
        print(json.dumps(ret, indent=2))
        return
    rows = data.read(args.csv, args.task)
    if args.cmd == "extract":
        extract(rows, args.root, args.dest, args.length, args.backbone)
    elif args.cmd == "check":
        from collections import Counter

        print("Targets", Counter(r["response"] for r in rows))
        for name, tr, te in data.folds(rows, args.group):
            print(f"{name}: {len(tr)} train, {len(te)} held out")
    else:
        from .experiment import evaluate

        v, a, length = data.load_cache(args.features, rows)
        evaluate(
            rows, v, a, length, args.task, args.out, args.group, args.epochs, args.seed
        )
