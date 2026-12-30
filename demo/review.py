import csv
from pathlib import Path


def load():
    with (Path(__file__).parent / "results/audited/predictions.csv").open(
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def evaluate(rows, t):
    cm = [0] * 4
    queue = []
    for r in rows:
        y = int(r["truth"] == "response")
        p = float(r["p_response"])
        guess = int(p >= t)
        cm[2 * y + guess] += 1
        if guess != y:
            queue.append((abs(y - p), r["id"], p, guess, y))
    tn, fp, fn, tp = cm
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f = 2 * tp / max(1, 2 * tp + fp + fn)
    macro = (f + 2 * tn / max(1, 2 * tn + fp + fn)) / 2
    return cm, (precision, recall, f, macro), sorted(queue, reverse=True)
