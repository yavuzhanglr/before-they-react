"""Check live forecasts against the pooled report for the recording."""
import csv,json,wave
import numpy as np
from networks import ROOT,predict
rows=list(csv.DictReader((ROOT/'npc_labels.csv').open()))
data=json.loads((ROOT/'benchmark.json').read_text())['5']
for f in (ROOT/'npc').glob('*.wav'):
    with wave.open(str(f)) as w:
        assert w.getnframes()>=79900 and np.std(np.frombuffer(w.readframes(48000),'<i2'))>0
for n in [8,16,30,45,80,97]:
    r=rows[n-1]
    k=r['clip']
    d=predict(ROOT/'npc'/(k+'.mp4'),3,int(r['x']),int(r['y']),k)
    for name,a in d.items():
        print(n,name,max(a,key=a.get),max(a.values()),flush=True)
        assert max(a,key=a.get)==data[name]['predictions'][n-1]
