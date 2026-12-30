"""Shared temporal heads for the physical pilot. Input shape B x 8 x 848."""
import wave
from pathlib import Path
import torch
from torch import nn
import numpy as np
from btr.media import Reader,logmel
from reactions import ROOT,NAMES,sequence

def audio(path,end):
    path=Path(path)
    if path.resolve().parent==(ROOT/'npc').resolve() and path.with_suffix('.wav').exists():
        with wave.open(str(path.with_suffix('.wav'))) as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            f.setpos(round((end-3)*16000))
            samples=np.frombuffer(f.readframes(48000),'<i2').astype('float32')/32768
            assert len(samples)==48000
    else:
        with Reader(path) as reader:
            if reader.a is None:return None
            samples=reader.waveform(end,3)
    return logmel(samples)

class Head(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.visual=nn.Linear(768,12)
        self.sound=nn.Linear(80,4)
        if kind=='Transformer':
            self.position=nn.Parameter(torch.randn(1,8,16)*.02)
            self.block=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True)
        else:
            self.block=nn.GRU(16,16,batch_first=True)
        self.out=nn.Linear(16,4)

    def forward(self,x):
        v=self.visual(x[:,:,:768])
        a=self.sound(x[:,:,768:])
        if self.kind=='Audio':v=torch.zeros_like(v)
        if self.kind=='Visual':a=torch.zeros_like(a)
        z=torch.cat([v,a],-1).tanh()
        h=self.block(z+self.position) if self.kind=='Transformer' else self.block(z)[0]
        return self.out(h.mean(1))

@torch.no_grad()
def predict(path,end,x,y,clip='custom'):
    v=sequence(path,end,x,y)
    a=audio(path,end)
    kinds=['Visual','Audio','GRU','Transformer'] if a is not None else ['Visual']
    raw=torch.from_numpy(np.hstack([v,a if a is not None else np.zeros((8,80),'f')])).float()
    state=torch.load(ROOT/'folds'/(clip+'.pt'),map_location='cpu',weights_only=True)
    features=((raw-state['mean'])/state['scale'])[None]
    result={}
    for k in kinds:
        model=Head(k)
        model.load_state_dict(state[k])
        scores=model.eval()(features)[0].softmax(0)
        result[k]=dict(zip(NAMES,scores.tolist()))
    return result
