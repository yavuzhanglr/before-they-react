import unittest,json,wave,csv
import numpy as np
import torch
from collections import Counter
from pathlib import Path
from part_results import read
from networks import Head
from reactions import NAMES
from sklearn.metrics import f1_score,confusion_matrix

class Expansion(unittest.TestCase):
    def test_media(self):
        rows=read('npc_labels.csv')
        keys=Counter(r['clip'] for r in rows)
        self.assertEqual((len(rows),len(keys),len(set(k[:2] for k in keys))),(105,100,11))
        self.assertEqual(keys,Counter({r['clip']:int(r['targets']) for r in read('data/motion_sources.csv')}))
        with np.load("data/motion.npz") as c:
            self.assertEqual(c["sound"].shape,(105,8,80))
            self.assertEqual(c["optical"].shape,(105,384))
            self.assertEqual(c["ids"].tolist(),[f"{r['clip']}:{r['x']}:{r['y']}" for r in rows])
            self.assertTrue(np.isfinite(c["sound"]).all() and np.isfinite(c["optical"]).all())
    def test_reports(self):
        rows=read('npc_labels.csv')
        for file in ('benchmark.json','results/without_disputed.json'):
            y=[r['outcome'] for i,r in enumerate(rows,1) if file=='benchmark.json' or i not in (8,16)]
            for report in json.loads(Path(file).read_text()).values():
                for d in report.values():
                    p=d['predictions']
                    self.assertAlmostEqual(d['macro'],f1_score(y,p,average='macro'))
                    self.assertEqual(d['matrix'],confusion_matrix(y,p,labels=NAMES).tolist())
                    self.assertEqual(d['correct'],sum(a==b for a,b in zip(y,p)))
    def test_whole_parts(self):
        rows=read('npc_labels.csv')
        report=json.loads(Path('benchmark.json').read_text())['9999']
        x=torch.tensor(np.concatenate([np.load('npc_visual.npy'),np.load('data/motion.npz')['sound']],2)).float()
        for part in set(r['clip'][:2] for r in rows):
            state=torch.load('folds/part-'+part+'.pt',weights_only=True,map_location='cpu')
            test=np.array([r['clip'][:2]==part for r in rows])
            torch.testing.assert_close(x[~test].mean((0,1)),state['mean'])
            torch.testing.assert_close(x[~test].std((0,1)).clamp_min(.0001),state['scale'])
            for m in ['Visual','Audio','GRU','Transformer']:
                model=Head(m)
                model.load_state_dict(state[m])
                logits=model.eval()((x[test]-state['mean'])/state['scale'])
                self.assertEqual([NAMES[i] for i in logits.argmax(1)],np.array(report[m]['predictions'])[test].tolist())
