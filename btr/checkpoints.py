import json
from pathlib import Path
from . import data,model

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


