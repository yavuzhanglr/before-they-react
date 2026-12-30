"""Screen original observation audio and save subtitle strips for review."""
from pathlib import Path
from btr.media import Reader
import numpy as np,csv,sys,torch,hashlib,av
from PIL import Image
root=Path(sys.argv[1])
torch.set_num_threads(1)
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()=="07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a"
net=torch.jit.load(sys.argv[2],map_location="cpu").eval()
@torch.no_grad()
def detect(x):
    net.reset_states()
    return max(net(torch.from_numpy(x[i:i+512]),16000).item() for i in range(0,len(x)-511,512))
out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
for r in reversed(list(csv.DictReader(open('data/encounters.csv')))):
    if len(sys.argv)>4 and r["session"]!=sys.argv[4]:continue
    dest=out/(r['id']+'.txt')

    t=float(r['event_s']);f=root/r['file']
    if not f.exists():continue
    try:
        with Reader(f) as c:
            x=c.waveform(t,2.8)
            if not np.std(x):continue
            peak=detect(x)

        with av.open(str(f)) as c:
            c.streams.video[0].thread_count=2
            c.seek(int((t-2.85)*1e6))
            ts=np.arange(-2.7,3.2,.3)
            tiles=[]
            for frame in c.decode(video=0):
                if frame.time<t+ts[len(tiles)]:continue
                if frame.time>t+ts[len(tiles)]+.15:break
                a=np.frombuffer(frame.planes[0],np.uint8).reshape(-1,frame.planes[0].line_size)[:frame.height,:frame.width]
                h,w=a.shape
                tiles.append(np.asarray(Image.fromarray(a[int(h*.795):int(h*.94),int(w*.24):int(w*.76)]).resize((320,48))))
                if len(tiles)==len(ts):break
            if len(tiles)!=len(ts):continue
        np.save(out/(r['id']+'.npy'),np.stack(tiles))
        dest.write_text(str(peak))
    except Exception as e:print(r['id'],str(e)[:80],flush=True)
