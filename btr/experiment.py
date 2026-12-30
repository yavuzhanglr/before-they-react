"""Pooled out-of-fold metrics, train-only normalization and separate full-data refits."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data, model


def metrics(y, p, delay, t, labels):
    ids = np.arange(len(labels))
    pr, re, f, n = precision_recall_fscore_support(y, p, labels=ids, zero_division=0)
    seen = n > 0
    timed = np.isfinite(delay) & np.isfinite(t)
    return dict(
        n=len(y),
        accuracy=float(np.mean(y == p)),
        macro_f1=float(f[seen].mean()),
        balanced_accuracy=float(re[seen].mean()),
        timed=int(timed.sum()),
        mae_s=float(np.abs(delay[timed] - t[timed]).mean()) if timed.any() else None,
        confusion=confusion_matrix(y, p, labels=ids).tolist(),
        per_class={
            label: dict(
                precision=float(pr[i]),
                recall=float(re[i]),
                f1=float(f[i]),
                support=int(n[i]),
            )
            for i, label in enumerate(labels)
        },
    )


@threadpool_limits.wrap(limits=1)
def evaluate(
    rows, v, a, length, task, out, group="session", epochs=16, seed=17, final=True
):
    if epochs < 1:
        raise ValueError("Need at least one training epoch.")
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    labels = data.TASKS[task]
    k = len(labels)
    y, delay = data.targets(rows, task)
    n = len(rows)
    if len(np.unique(y)) != k:
        raise ValueError("Supply examples of every class before training.")
    events = np.array([r["event"] for r in rows])
    methods = ["majority", "event", "visual_lr", "video", "audio", "av"]
    pred = {m: np.full(n, -1, int) for m in methods}
    time = {m: np.full(n, np.nan) for m in methods}
    probs = np.zeros((n, k))
    cv = list(data.folds(rows, group))
    logs = []
    for name, tr, te in cv:
        if len(np.unique(y[tr])) < k:
            raise ValueError(
                "Some classes are missing from training for "
                + name
                + ". Collect independent examples."
            )
        print("Holding out", name, "training", len(tr), "testing", len(te), flush=True)
        logs.append(
            dict(
                name=name,
                train_n=len(tr),
                test_n=len(te),
                train_counts=np.bincount(y[tr], minlength=k).tolist(),
            )
        )

        def majority(ind):
            return np.bincount(y[ind], minlength=k).argmax()

        med = np.nanmedian(delay[tr])
        pred["majority"][te] = majority(tr)
        for m in ("majority", "visual_lr"):
            time[m][te] = med
        for j in te:
            subset = tr[events[tr] == events[j]]
            pred["event"][j] = majority(subset if len(subset) else tr)
            ds = delay[subset]
            time["event"][j] = np.nanmedian(ds) if np.isfinite(ds).any() else med
        lr = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.02, max_iter=500, class_weight="balanced"),
        )
        lr.fit(v[tr].mean(1), y[tr])
        pred["visual_lr"][te] = lr.predict(v[te].mean(1))
        for mode in ["video", "audio", "av"]:
            net, stats = model.fit(
                v[tr], a[tr], y[tr], delay[tr], k, mode, epochs, seed
            )
            p, t = model.infer(net, stats, v[te], a[te])
            pred[mode][te] = p.argmax(1)
            time[mode][te] = t
            if final and mode!="av":
                model.save(out/f"{mode}_fold_{len(logs):02}.pt",net,stats,task,labels,length,seed,epochs,data.digest([rows[j] for j in tr]))
            if mode == "av":
                probs[te] = p
                if final:
                    checkpoint = f"fold_{len(logs):02}.pt"
                    logs[-1]["checkpoint"] = checkpoint
                    model.save(
                        out / checkpoint,
                        net,
                        stats,
                        task,
                        labels,
                        length,
                        seed,
                        epochs,
                        data.digest([rows[j] for j in tr]),
                    )
    assert np.allclose(probs.sum(1), 1.0) and all((x >= 0).all() for x in pred.values())

    def scores(m, idx):
        return metrics(y[idx], pred[m][idx], delay[idx], time[m][idx], labels)

    report = dict(
        task=task,
        labels=list(labels),
        group=group,
        seed=seed,
        epochs=epochs,
        history=length,
        manifest=data.digest(rows),
        folds=logs,
        metrics={m: scores(m, np.arange(n)) for m in methods},
        by_group={name: {m: scores(m, te) for m in methods} for name, tr, te in cv},
        by_event={e: scores("av", events == e) for e in sorted(set(events.tolist()))},
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out / "predictions.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["id", "holdout", "truth", "delay_s"]
            + methods
            + ["av_delay_if_positive_s"]
            + ["p_" + x for x in labels]
        )
        for j, r in enumerate(rows):
            w.writerow(
                [
                    r["id"],
                    r[group],
                    r["response"],
                    round(float(delay[j]), 3) if y[j] else "",
                ]
                + [labels[pred[m][j]] for m in methods]
                + [round(float(time["av"][j]), 3)]
                + [round(float(x), 6) for x in probs[j]]
            )
    print("Model       Macro-F1    Balanced accuracy    Delay MAE")
    for m, q in report["metrics"].items():
        print(
            f"{m:10}   {q['macro_f1']:.3f}            {q['balanced_accuracy']:.3f}         {q['mae_s']:.3f} s"
        )
    if final:
        for mode, filename in [("audio","audio.pt"),("av", "predictor.pt"), ("video", "video.pt")]:
            net, stats = model.fit(v, a, y, delay, k, mode, epochs, seed)
            model.save(
                out / filename,
                net,
                stats,
                task,
                labels,
                length,
                seed,
                epochs,
                data.digest(rows),
            )
    return report
