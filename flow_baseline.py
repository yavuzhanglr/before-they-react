"""Local constant flow with ridge-stabilized least squares and a linear classifier."""
import numpy as np
from reactions import ROOT
from btr.media import Reader

def flow(row):
    x,y=int(row['x']),int(row['y'])
    left=int(np.clip(2*x-112,0,416));top=int(np.clip(2*y-112,0,136))
    with Reader(ROOT/'npc'/(row['clip']+'.mp4')) as reader:
        rgb,_=reader.frames(3,3,size=(640,360))
    gray=rgb[:,top:top+224,left:left+224].mean(-1)/255.
    dy,dx=np.gradient((gray[1:]+gray[:-1])*.5,axis=(1,2))
    dt=np.diff(gray,axis=0)
    def sums(z):return z.reshape(15,8,28,8,28).sum((2,4))
    a=sums(dx*dx)+.01;b=sums(dx*dy);c=sums(dy*dy)+.01
    d=-sums(dx*dt);e=-sums(dy*dt)
    u=(c*d-b*e)/(a*c-b*b);v=(a*e-b*d)/(a*c-b*b)
    f=np.stack([u,v,np.hypot(u,v)])
    z=np.stack([f.mean(1),f.std(1)]).ravel()
    return z/max(1e-8,np.linalg.norm(z))
