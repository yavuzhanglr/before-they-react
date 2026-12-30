"""Optional regeneration from the original 100 paired study excerpts."""
import csv
import numpy as np
import torch
from networks import audio
from flow_baseline import flow
from reactions import ROOT

if __name__ == '__main__':
    torch.set_num_threads(1)
    with (ROOT/'npc_labels.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    sound=np.stack([audio(ROOT/'npc'/(r['clip']+'.mp4'),3.) for r in rows])
    optical=np.stack([flow(r) for r in rows])
    ids=[f"{r['clip']}:{r['x']}:{r['y']}" for r in rows]
    np.savez_compressed(ROOT/'data/motion.npz', sound=sound, optical=optical, ids=ids)
