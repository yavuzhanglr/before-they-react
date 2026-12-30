"""Encounter contract and recording-disjoint cross validation. All times use file seconds."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

TASKS = {
    "reply": ("no_line", "response"),
    "types": ("no_line", "protest", "warning"),
    "binary": ("ignore", "react"),
    "behavior": ("ignore", "observe", "flee", "approach", "intervene"),
}
FIELDS = (
    "id",
    "file",
    "session",
    "location",
    "event",
    "event_s",
    "response",
    "onset_s",
    "source",
    "notes",
)
OBS, OFFSET, GAP, END = 3.0, 0.20, 0.10, 3.20


def read(path, task="reply"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    validate(rows, task)
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def validate(rows, task):
    labels = TASKS[task]
    if not rows:
        raise ValueError("Empty labels")
    seen = set()
    windows = {}
    for r in rows:
        if not all(k in r for k in FIELDS) or not all(
            (r.get(k) or "").strip()
            for k in FIELDS
            if k not in ("onset_s", "notes", "location")
        ):
            raise ValueError("Missing fields in " + str(r))
        tag = r["id"]
        if tag in seen:
            raise ValueError("Duplicate id " + tag)
        seen.add(tag)
        if (
            Path(r["file"]).name != r["file"]
            or "/" in r["file"]
            or chr(92) in r["file"]
            or ":" in r["file"]
            or r["file"] == ".."
        ):
            raise ValueError("Use a filename without a path")
        if r["response"] not in labels:
            raise ValueError(f"{tag} expected one of {labels}")
        t = float(r["event_s"])
        if not np.isfinite(t) or t + OFFSET < OBS - 1e-8:
            raise ValueError(tag + " insufficient history")
        if r["response"] == labels[0]:
            if r["onset_s"]:
                raise ValueError(tag + " no onset for negative examples")
        elif (
            not r["onset_s"]
            or not OFFSET + GAP - 1e-7 <= float(r["onset_s"]) - t <= END + 1e-7
        ):
            raise ValueError(tag + " invalid or missing onset")
        windows.setdefault(r["file"], []).append(
            (t + OFFSET - OBS, t + END, tag, r["session"])
        )
    for file, w in windows.items():
        if len({x[3] for x in w}) > 1:
            raise ValueError(file + " spans session IDs")
        w.sort()
        for a, b in zip(w, w[1:]):
            if a[1] > b[0] + 1e-7:
                raise ValueError(f"overlapping examples {a[2]}, {b[2]}")


def targets(rows, task):
    return (
        np.array([TASKS[task].index(r["response"]) for r in rows]),
        np.array(
            [
                float(r["onset_s"]) - float(r["event_s"]) if r["onset_s"] else np.nan
                for r in rows
            ],
            np.float32,
        ),
    )


def folds(rows, group="session"):
    groups = np.array([r[group].strip() for r in rows])
    if "" in groups or len(set(groups)) < 2:
        raise ValueError("Need at least two known groups for " + group + " evaluation.")
    sessions = np.array([r["session"].strip() for r in rows])
    for name in sorted(set(groups)):
        test = np.where(groups == name)[0]
        train = np.where((groups != name) & ~np.isin(sessions, sessions[test]))[0]
        if not len(train):
            raise ValueError("No independent training recordings for " + name)
        yield name, train, test


def save_cache(path, rows, v, a, pts, length):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        V=np.asarray(v, np.float32),
        A=np.asarray(a, np.float32),
        pts=np.asarray(pts),
        manifest=digest(rows),
        length=length,
    )


def load_cache(path, rows):
    with np.load(path, allow_pickle=False) as z:
        if str(z["manifest"]) != digest(rows):
            raise ValueError("CSV and cache differ. Extract again.")
        v, a, pts, length = z["V"], z["A"], z["pts"], float(z["length"])
    if (
        v.shape != (len(rows), 8, 768)
        or a.shape != (len(rows), 8, 80)
        or pts.shape != (len(rows), 16)
    ):
        raise ValueError("Wrong feature dimensions")
    stop = np.array([float(r["event_s"]) + OFFSET for r in rows])[:, None]
    if not (
        np.isfinite(v).all()
        and np.isfinite(a).all()
        and length in (1, 2, 3)
        and np.all(np.diff(pts, axis=1) > 0)
        and np.all(pts < stop)
        and np.all(pts >= stop - length - 1e-6)
    ):
        raise ValueError("Bad features or out-of-window frame")
    return v, a, length
