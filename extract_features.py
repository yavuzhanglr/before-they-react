"""Optional extraction with the study's pinned VideoMAE model and original media."""
import argparse
from pathlib import Path

import numpy as np
from btr import data
from btr.media import Encoder, Reader
from part_results import read
from reactions import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['movement','dialogue'])
    p.add_argument('media',type=Path)
    args=p.parse_args()
    enc=Encoder(device='cpu')
    out=ROOT/'runs'/'extracted'
    out.mkdir(parents=True,exist_ok=True)
    if args.task=='movement':
        features=[]
        for r in read(ROOT/'npc_labels.csv'):
            with Reader(args.media/(r['clip']+'.mp4')) as reader:
                rgb, stamps=reader.frames(3,3,size=(640,360))
            assert max(stamps)<3
            left=int(np.clip(2*int(r['x'])-112,0,416))
            top=int(np.clip(2*int(r['y'])-112,0,136))
            features.append(enc.encode(rgb[:,top:top+224,left:left+224].copy()))
        np.save(out/'npc_visual.npy',np.stack(features))
    else:
        rows=data.read(ROOT/'data/encounters.csv')
        v,a,t=[],[],[]
        for r in rows:
            with Reader(args.media/r['file']) as reader:
                x,y,pts=enc.extract(reader,float(r['event_s'])+data.OFFSET,3.)
            v.append(x)
            a.append(y)
            t.append(pts)
        data.save_cache(out/'features.npz',rows,v,a,t,3.)
    print('Saved in', out)
if __name__=='__main__':
    main()
