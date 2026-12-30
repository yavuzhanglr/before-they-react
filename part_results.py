"""Whole-part accuracy by recording part and class distribution, without refitting."""
import json,csv
from collections import Counter
from pathlib import Path
def read(path):
    with open(path,encoding='utf8') as f:
        return list(csv.DictReader(f))

def summarize():
    rows=read('npc_labels.csv')
    data=json.loads(Path('benchmark.json').read_text())['9999']
    classes=['Approach','Ignore','Look','Retreat']
    with open('results/part_breakdown.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['part','clips','targets',*classes,*[m+'_hits' for m in data]])
        for part in sorted({r['clip'][:2] for r in rows}):
            ix=[i for i,r in enumerate(rows) if r['clip'][:2]==part]
            counts=Counter(rows[i]['outcome'] for i in ix)
            hits=[sum(d['predictions'][i]==rows[i]['outcome'] for i in ix) for d in data.values()]
            w.writerow([part,len(set(rows[i]['clip'] for i in ix)),len(ix),*[counts[c] for c in classes],*hits])
if __name__=='__main__':summarize()
