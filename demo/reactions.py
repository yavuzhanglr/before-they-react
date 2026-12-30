"""NPC experiment. Cutoff coordinates are given in 320 x 180 preview space."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
NAMES=['Approach','Ignore','Look','Retreat']
def sequence(path,end,x,y):
    from direct import encoder,Reader,lock
    with lock,Reader(path) as r:
        rgb,t=r.frames(end,3.,size=(640,360))
        assert t[-1]<end
        left=int(np.clip(2*x-112,0,416))
        top=int(np.clip(2*y-112,0,136))
        crop=rgb[:,top:top+224,left:left+224].copy()
        v=encoder().encode(crop)
        return v
