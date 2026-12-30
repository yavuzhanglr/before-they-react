"""One set of splits, seven models, one report. python benchmark.py"""
import csv,json,sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,f1_score
from threadpoolctl import threadpool_limits
from networks import Head
from reactions import ROOT,NAMES


def fit(kind,x,y):
    torch.manual_seed(17)
    model=Head(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    loss=torch.nn.CrossEntropyLoss(weight=1/y.bincount(minlength=4).float().clamp_min(1))
    for _ in range(15):
        opt.zero_grad()
        loss(model(x),y).backward()
        opt.step()
    return model.eval()

def run():
    torch.set_num_threads(1)
    rows=list(csv.DictReader((ROOT/'npc_labels.csv').open()))
    visual=np.load(ROOT/'npc_visual.npy')
    with np.load(ROOT/'data/motion.npz',allow_pickle=False) as cache:
        ids=[f"{r['clip']}:{r['x']}:{r['y']}" for r in rows]
        if cache['ids'].tolist()!=ids:
            raise ValueError('Movement cache and targets are misaligned')
        sound, optical=cache['sound'],cache['optical']
        assert optical.shape==(len(rows),384)
        assert all(np.isfinite(x).all() for x in (visual,sound,optical))
    (ROOT/'results').mkdir(exist_ok=True)
    for sensitivity in ([True] if '--sensitivity' in sys.argv else [False] if '--main' in sys.argv else [False,True]):
        keep=[i for i in range(len(rows)) if not sensitivity or i+1 not in (8,16)]
        print('Target IDs', [i+1 for i in keep],flush=True)
        evaluate([rows[i] for i in keep],visual[keep],sound[keep],optical[keep],sensitivity)

def evaluate(rows,v,a,optical,sensitivity):
    clips=np.array([r['clip'] for r in rows])
    y=np.array([NAMES.index(r['outcome']) for r in rows])

    assert v.shape==(len(y),8,768) and a.shape==(len(y),8,80)
    raw=torch.from_numpy(np.concatenate([v,a],2)).float()
    z=np.hstack([v.mean(1),v[:,-2:].mean(1)-v[:,:2].mean(1)])
    base={'Flow':optical,'Linear':z/np.linalg.norm(z,axis=1,keepdims=True)}
    heads=['Visual','Audio','GRU','Transformer']
    report={}
    (ROOT/'folds').mkdir(exist_ok=True)
    for gap in [5,15,30,9999]:
        pred={m:np.full_like(y,-1) for m in ['Majority',*base,*heads]}
        keys=list(np.unique(clips))
        if gap==9999:keys=list({k[:2]:k for k in keys}.values())
        if gap==5 and not sensitivity:keys.append('custom')
        for k in keys:
            train=np.array([k=='custom' or c[:2]!=k[:2] or abs(int(c[3:])-int(k[3:]))>=gap for c in clips])
            test=~train if gap==9999 else clips==k
            assert not (train & test).any()
            if test.any():
                pred["Majority"][test]=np.bincount(y[train]).argmax()
                for m,b in base.items():
                    clf=LogisticRegression(C=10,class_weight='balanced',max_iter=500).fit(b[train],y[train])
                    pred[m][test]=clf.predict(b[test])
            mean=raw[train].mean((0,1))
            scale=raw[train].std((0,1)).clamp_min(.0001)
            x=(raw-mean)/scale
            state=dict(mean=mean,scale=scale)
            for m in heads:
                model=fit(m,x[train],torch.tensor(y[train],dtype=torch.long))
                state[m]=model.state_dict()
                if test.any():
                    with torch.no_grad():
                        logits=model(x[test])
                        logits[:,np.setdiff1d(np.arange(4),y[train])]=-torch.inf
                        pred[m][test]=logits.argmax(1).numpy()
            if gap==5 and not sensitivity:torch.save(state,ROOT/'folds'/(k+'.pt'))
            if gap==9999 and not sensitivity:torch.save(state,ROOT/'folds'/('part-'+k[:2]+'.pt'))
        report[gap]={}
        for m,p in pred.items():
            assert min(p)>=0
            report[gap][m]=dict(correct=int(sum(p==y)),macro=float(f1_score(y,p,average='macro')),matrix=confusion_matrix(y,p).tolist(),predictions=[NAMES[i] for i in p])
            from btr.experiment import metrics
            report[gap][m].update(metrics(y,p,np.full(len(y),np.nan),np.full(len(y),np.nan),NAMES))
            print(gap,m,sum(p==y),round(report[gap][m]['macro'],3),flush=True)
    (ROOT/('results/without_disputed.json' if sensitivity else 'benchmark.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
