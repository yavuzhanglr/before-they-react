import json,unittest,csv
from pathlib import Path
import numpy as np
import torch
from btr import data,model
from networks import Head
from reactions import NAMES
torch.set_num_threads(1)
class Integrity(unittest.TestCase):
    def test_heads(self):
        rows=list(csv.DictReader(Path("npc_labels.csv").read_text().splitlines()))
        db=json.loads(Path('benchmark.json').read_text())['5']
        visual=np.load('npc_visual.npy')
        sound=np.load("data/motion.npz")["sound"]
        for i,r in enumerate(rows):
            k=r['clip']
            state=torch.load('folds/'+k+'.pt',weights_only=True)
            x=torch.from_numpy(np.hstack([visual[i],sound[i]]))
            for mode in ['Visual','Audio','GRU','Transformer']:
                net=Head(mode)
                net.load_state_dict(state[mode])
                x1=((x-state['mean'])/state['scale'])[None]
                logits=net.eval()(x1)
                self.assertEqual(NAMES[logits.argmax().item()],db[mode]['predictions'][i])
                if mode in ['Visual','Audio']:
                    x2=x1.clone()
                    x2[:,:,slice(768,None) if mode=='Visual' else slice(0,768)]=0
                    torch.testing.assert_close(net(x2),logits)
    def test_folds(self):
        rows=data.read('data/encounters.csv')
        v,a,_=data.load_cache('data/features.npz',rows)
        strict={r['id'] for r in csv.DictReader(Path('data/speech.csv').read_text().splitlines()) if r['earlier_speech']=='no_detected'}
        for name in ['reply','audited','strict']:
            folder=Path('results',name)
            pred={r['id']:r for r in csv.DictReader((folder/'predictions.csv').read_text().splitlines())}
            sub=[r for r in (rows if name=='reply' else data.read('data/audited.csv')) if name!='strict' or r['id'] in strict]
            self.assertEqual(set(pred),{r['id'] for r in sub})
            for i,(g,tr,te) in enumerate(data.folds(sub),1):
                ix=[next(idx for idx,r in enumerate(rows) if r['id']==sub[j]['id']) for j in te]
                for m in ['video','audio','av']:
                    n,s,meta=model.restore(folder/(('' if m=='av' else m+'_')+f'fold_{i:02}.pt'))
                    self.assertEqual(meta['manifest'],data.digest([sub[j] for j in tr]))
                    p,t=model.infer(n,s,v[ix],a[ix])
                    for j,index in enumerate(ix):
                        row=pred[rows[index]['id']]
                        self.assertEqual(meta['labels'][p[j].argmax()],row[m])
                        if m=='av':self.assertAlmostEqual(p[j,1].item(),float(row['p_response']),delta=.0000006)
