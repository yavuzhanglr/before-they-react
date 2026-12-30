"""Run from project root with python -m unittest discover -s tests."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from btr import data, model
from btr.checkpoints import heldout_model
from btr.experiment import metrics
from btr.media import logmel


def table(path):
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = data.read("data/encounters.csv")
        cls.v, cls.a, cls.length = data.load_cache("data/features.npz", cls.rows)
        cls.pred = table("results/reply/predictions.csv")

    def test_screening(self):
        screen = table("data/screening.csv")
        self.assertEqual(len(screen), 322)
        ids = [r["id"] for r in self.rows]
        self.assertEqual([r["id"] for r in screen if r["screen"] == "keep"], ids)
        self.assertEqual([r["id"] for r in self.pred], ids)
        self.assertEqual(sum(r["response"] == "response" for r in self.rows), 29)
        self.assertEqual(len(ids), 228)

    def test_caches_and_targets(self):
        self.assertEqual(self.length, 3)
        with self.assertRaises(ValueError):
            data.load_cache("data/features.npz", self.rows[::-1])
        with np.load("data/features.npz") as cache:
            for i, r in enumerate(self.rows):
                pts = cache["pts"][i]
                self.assertLess(pts.max(), float(r["event_s"]) + 0.20)
                if r["onset_s"]:
                    self.assertLess(pts.max() + 0.10, float(r["onset_s"]))

    def test_illegal_labels_and_overlap(self):
        row = self.rows[0].copy()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            data.validate(
                [row, dict(row, id="later", event_s=str(float(row["event_s"]) + 0.5))],
                "reply",
            )
        for delay in [0.2, 3.5]:
            with self.assertRaisesRegex(ValueError, "onset"):
                data.validate(
                    [
                        dict(
                            row,
                            response="response",
                            onset_s=str(float(row["event_s"]) + delay),
                        )
                    ],
                    "reply",
                )
        with self.assertRaises(ValueError):
            data.validate([dict(row, onset_s="30")], "reply")

    def test_grouping(self):
        all_test = []
        for _, tr, te in data.folds(self.rows):
            self.assertFalse(
                set(self.rows[i]["session"] for i in te)
                & set(self.rows[i]["session"] for i in tr)
            )
            all_test.extend(list(te))
        self.assertEqual(sorted(all_test), list(range(len(self.rows))))
        with self.assertRaises(ValueError):
            list(data.folds(self.rows, "location"))
        groups = [
            dict(session=s, location=loc)
            for s, loc in [("a", "west"), ("b", "west"), ("b", "east"), ("c", "east")]
        ]
        self.assertEqual(
            [list(tr) for _, tr, _ in data.folds(groups, "location")], [[0], [3]]
        )

    def test_all_heldout_predictions(self):
        for name, tr, te in data.folds(self.rows):
            net, stats, meta = heldout_model(self.rows, te[0])
            self.assertEqual(meta["manifest"], data.digest([self.rows[i] for i in tr]))
            p, t = model.infer(net, stats, self.v[te], self.a[te])
            self.assertTrue(all(self.pred[i]["holdout"] == name for i in te))
            np.testing.assert_allclose(
                p[:, 1], [float(self.pred[i]["p_response"]) for i in te], atol=3e-6
            )
            np.testing.assert_allclose(
                t,
                [float(self.pred[i]["av_delay_if_positive_s"]) for i in te],
                atol=5.1e-4,
            )

    def test_recompute_scores(self):
        for folder in ["reply", "audited", "strict"]:
            base = Path("results") / folder
            report = json.loads((base / "metrics.json").read_text())
            labels = report["labels"]
            rows = table(base / "predictions.csv")
            y = np.array([labels.index(r["truth"]) for r in rows])
            dt = np.array([float(r["delay_s"] or "nan") for r in rows])
            ts = np.array([float(r["av_delay_if_positive_s"]) for r in rows])
            for mode, reported in report["metrics"].items():
                pred = np.array([labels.index(r[mode]) for r in rows])
                q = metrics(y, pred, dt, ts, labels)
                for k in [
                    "accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                    "confusion",
                    "timed",
                ]:
                    self.assertEqual(q[k], reported[k])
                if mode == "av":
                    self.assertAlmostEqual(q["mae_s"], reported["mae_s"], delta=0.00051)

    def test_branch_isolation_and_audio(self):
        self.assertEqual(logmel(np.zeros(48000, dtype=np.float32)).shape, (8, 80))
        v = torch.from_numpy(self.v[:3])
        a = torch.from_numpy(self.a[:3])
        for mode in ["audio", "video"]:
            net = model.Anticipator(2, mode).eval()
            p = net(v, a)
            q = net(v if mode == "video" else v * 0, a if mode == "audio" else a * 0)
            for x, y in zip(p, q):
                torch.testing.assert_close(x, y)

    def test_custom_schemas_roundtrip(self):
        # Artificial labels solely for a software test of the optional training paths.
        for task in ["binary", "behavior"]:
            labels = data.TASKS[task]
            y = np.arange(15) % len(labels)
            dt = np.where(y > 0, 1.5, np.nan)
            net, stats = model.fit(
                self.v[:15], self.a[:15], y, dt, len(labels), epochs=1
            )
            with tempfile.TemporaryDirectory() as folder:
                f = Path(folder) / "model.pt"
                model.save(f, net, stats, task, labels, 3.0, 17, 1, "unit-test")
                restored, s, m = model.restore(f)
                p, d = model.infer(restored, s, self.v[:4], self.a[:4])
                self.assertEqual(p.shape, (4, len(labels)))
                self.assertEqual(m["task"], task)
                self.assertTrue(((d >= 0.3) & (d <= 3.2)).all())
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
