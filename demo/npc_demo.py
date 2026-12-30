"""Tk desktop demonstration of NPC-specific forecasts."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
import time,threading,csv,json,queue
from pathlib import Path
from PIL import ImageTk
import av
from reactions import ROOT,NAMES
from networks import predict
import sys,wave,tempfile
BG='#0b1320';PANEL='#16253a';FG='#f1f5ff';MINT='#63ebc5';DIM='#aac0d7';GOLD='#ffc565'

def video(path,end,after=False):
    with av.open(str(path)) as c:
        origin=(c.start_time or 0)/1e6
        start=end if after else end-3
        c.seek(max(0,int((origin+start)*1e6)))
        next_time=start
        for frame in c.decode(video=0):
            t=frame.time-origin
            if t>=end+(2 if after else 0):break
            if t<next_time-1e-7:continue
            next_time+=1/15
            yield frame.reformat(width=640,height=360).to_image()

def launch(root):
    win=tk.Toplevel(root) if root else tk.Tk()
    win.title("Before They React  |  NPC movement")
    win.config(bg=BG)
    win.resizable(False,False)
    rows=list(csv.DictReader((ROOT/'npc_labels.csv').open()))
    def text(parent,s,size=11,color=FG,**kw):
        return tk.Label(parent,text=s,bg=BG,fg=color,font=('Segoe UI',size),**kw)
    def button(parent,s,cmd,primary=False):
        return tk.Button(parent,text=s,command=cmd,bg=MINT if primary else PANEL,fg=BG if primary else FG,relief='flat',cursor='hand2',font=('Segoe UI',11,'bold'),padx=10,pady=6)
    text(win,'What will this NPC do next?',19,MINT).pack(anchor='w',padx=16,pady=(12,2))
    text(win,'3 seconds observed    /    2 seconds hidden    /    Video, Audio and Fusion use GRUs   /   Transformer also uses both inputs',11,DIM).pack(anchor='w',padx=16)
    top=tk.Frame(win,bg=BG);top.pack(fill='x',padx=16,pady=10)
    choices=[f"{i+1:02d}    {r['clip']}    {r['target']}" for i,r in enumerate(rows)]
    pick=ttk.Combobox(top,values=choices,state='readonly',width=54,font=('Segoe UI',11))
    pick.pack(side='left',padx=(0,8))
    body=tk.Frame(win,bg=BG);body.pack(padx=16)
    screen=tk.Canvas(body,width=640,height=360,highlightthickness=0,bg=PANEL,cursor='crosshair')
    screen.pack(side='left')
    panel=tk.Frame(body,bg=BG,width=480,height=360);panel.pack_propagate(False);panel.pack(side='left',padx=(12,0))
    text(panel,'Next visible reaction',14,MINT).pack(anchor='w')
    bars=tk.Canvas(panel,width=480,height=202,bg=BG,highlightthickness=0);bars.pack()
    result=text(panel,'',11,GOLD,wraplength=470,justify='left');result.pack(anchor='w')
    timeline=tk.Canvas(win,width=1120,height=30,bg=BG,highlightthickness=0)
    timeline.pack(pady=(8,0))
    def phase(revealed=False):
        timeline.delete('all')
        timeline.create_rectangle(0,0,670,30,fill='#16483f',width=0)
        timeline.create_rectangle(672,0,1120,30,fill='#644923' if revealed else PANEL,width=0)
        for x,msg in [(230,'0 – 3 s    Observation'),(668,'3 s   |   Predict'),(917,'3 – 5 s    '+('Outcome' if revealed else 'Hidden'))]:
            timeline.create_text(x,15,text=msg,fill=FG,font=('Segoe UI',10,'bold'))
    controls=tk.Frame(win,bg=BG);controls.pack(fill='x',padx=16,pady=9)
    status=text(win,'',11,DIM);status.pack(anchor='w',padx=16,pady=(0,10))
    class State:pass
    state=State();state.rev=0;state.play=0;state.custom=None
    temp=tempfile.TemporaryDirectory()
    def stop():
        if sys.platform=='win32':
            import winsound
            winsound.PlaySound(None,0)
    def sound(after):
        stop()
        wav=state.path.with_suffix('.wav')
        if sys.platform!='win32' or wav.parent!=ROOT/'npc' or not wav.exists():return
        import winsound
        try:
            dest=Path(temp.name)/'segment.wav'
            with wave.open(str(wav)) as src,wave.open(str(dest),'wb') as f:
                f.setparams(src.getparams())
                src.setpos(48000 if after else 0)
                f.writeframes(src.readframes(32000 if after else 48000))
            winsound.PlaySound(str(dest),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
        except (OSError,RuntimeError):
            status.config(text='Playback audio unavailable. Predictions still use the source track.')
    def close():
        stop();temp.cleanup();win.destroy()
    win.protocol('WM_DELETE_WINDOW',close)
    def draw(probs=None):
        bars.delete('all')
        keys=list(probs) if probs else ['Visual','Audio','GRU','Transformer']
        def label(x,y,t,c=DIM,anchor='nw'):
            bars.create_text(x,y,text=t,fill=c,font=('Segoe UI',10,'bold'),anchor=anchor)
        for j,k in enumerate(keys):
            label(158+102*j,4,{'Visual':'Video','GRU':'Fusion'}.get(k,k),MINT,'ne')
        for i,name in enumerate(NAMES):
            y=36+i*41
            label(1,y,name,FG)
            for j,k in enumerate(keys):
                x=158+102*j
                d=probs[k] if probs else None
                val=d[name] if d else 0
                color=MINT if d and name==max(d,key=d.get) else DIM
                label(x,y,f'{val:.1%}' if d else '—',color,'ne')
                bars.create_rectangle(x-68,y+22,x,y+27,width=0,fill=PANEL)
                bars.create_rectangle(x-68,y+22,x-68+68*val,y+27,width=0,fill=color)
    def show(frame,marker=False):
        screen.delete('all')
        state.image=ImageTk.PhotoImage(frame)
        screen.create_image(0,0,image=state.image,anchor='nw')
        if marker and state.point:
            x,y=[2*v for v in state.point]
            screen.create_oval(x-19,y-19,x+19,y+19,outline=GOLD,width=3)
            x0=max(0,min(416,x-112));y0=max(0,min(136,y-112))
            screen.create_rectangle(x0+1,y0+1,x0+223,y0+223,outline=MINT,width=2,dash=(5,4))
    def clear():
        stop()
        state.rev+=1;state.play+=1
        phase();draw();result.config(text='Outcome hidden')
        replay.config(state='disabled');reveal.config(state='disabled');run.config(state='normal' if state.point else 'disabled')
    def select(*args):
        idx=pick.current()
        if idx<0:return
        r=rows[idx];state.row=r;state.key=r['clip'];state.end=3.
        state.path=ROOT/'npc'/(state.key+'.mp4')
        state.point=(int(r['x']),int(r['y']))
        load()
    def load():
        screen.config(cursor="crosshair")
        clear()
        frames=list(video(state.path,state.end))
        if not frames:raise ValueError('Cannot read the observation window.')
        state.frames=frames
        show(frames[-1],True)
        status.config(text='Gold ring = selected NPC. Dashed square = fixed crop. Click another NPC for an ungraded forecast.')
    def play(after=False,slow=False):
        state.play+=1;token=state.play
        phase(after)
        frames=list(video(state.path,state.end,True)) if after else state.frames
        if not frames:return
        if slow:
            stop()
            status.config(text='Half speed, muted. The time shown is relative to the observation cutoff.')
        else:
            sound(after)
            status.config(text='Outcome playback' if after else 'Observation only. Predictions use the first three seconds.')
        speed=7.5 if slow else 15
        start=time.monotonic()
        def tick():
            if token!=state.play:return
            i=min(len(frames)-1,int((time.monotonic()-start)*speed))
            show(frames[i],not after and i==len(frames)-1)
            if after:
                screen.create_rectangle(6,6,128,34,fill=BG,width=0)
                screen.create_text(66,20,text=f'+{i/15:.2f} s   '+('0.5x' if slow else '1x'),fill=GOLD,font=('Segoe UI',11,'bold'))
            if i<len(frames)-1:win.after(25,tick)
            else:screen.config(cursor='arrow' if after else 'crosshair')
        screen.config(cursor='watch')
        tick()
    def point(e):
        if str(screen.cget('cursor'))!='crosshair':return
        state.point=(e.x//2,e.y//2);state.row=None
        clear();show(state.frames[-1],True)
        status.config(text='Manual target. No verified label. Reselect a menu item to restore its original mark.')
    def score():
        stop()
        state.play+=1
        show(state.frames[-1],True);screen.config(cursor='crosshair')
        args=(state.path,state.end,*state.point,state.key)
        token=state.rev;out=queue.Queue()
        run.config(state='disabled');result.config(text='Encoding the crop…')
        def work():
            try:out.put(predict(*args))
            except Exception as e:out.put(e)
        def check():
            if token!=state.rev:return
            if out.empty():win.after(80,check);return
            p=out.get()
            if isinstance(p,Exception):
                run.config(state='normal');result.config(text=str(p));return
            draw(p);state.guess={k:max(d,key=d.get) for k,d in p.items()}
            result.config(text='Top choices in green. Scores are uncalibrated.')
            reveal.config(state='normal')
        threading.Thread(target=work,daemon=True).start();check()
    def outcome():
        phase(True)
        replay.config(state='normal')
        r=state.row
        if r:result.config(text='Reference label: '+r['outcome']+'\n'+'   '.join({'Visual':'Video','GRU':'Fusion'}.get(k,k)+(' hit' if v==r['outcome'] else ' miss') for k,v in state.guess.items())+'\n'+r['evidence'])
        else:result.config(text='Watch the selected person. No reference label.')
        status.config(text='Replay the observation before selecting another target. Markers are hidden during motion.')
        play(True)
    def custom():
        p=filedialog.askopenfilename(parent=win,filetypes=[('Video','*.mp4 *.mov *.mkv')])
        if not p:return
        end=simpledialog.askfloat('Cutoff','Last observed time in seconds. Allow 2 seconds after it.',parent=win,minvalue=3,initialvalue=3)
        if end is None:return
        try:
            with av.open(p) as c:
                if not c.streams.video or (c.duration or 0)<(end+2)*1e6:raise ValueError('Choose a longer video or earlier cutoff.')
            state.path=Path(p);state.end=end;state.row=state.point=None
            state.key=state.path.stem if state.path.resolve().parent==(ROOT/'npc').resolve() and state.path.stem in {r['clip'] for r in rows} else 'custom'
            pick.set(state.path.name);load();screen.config(cursor='crosshair');status.config(text='Click the NPC on this final observed frame.')
        except Exception as err:messagebox.showerror('Video error',str(err),parent=win);pick.current(0);select()
    def metrics():
        data=json.loads((ROOT/'benchmark.json').read_text())
        w=tk.Toplevel(win);w.title('Pilot results');w.config(bg=BG)
        text(w,'Macro F1   /   105 targets  /  100 clips  /  11 recording parts',15,MINT).pack(padx=18,pady=12)
        graph=tk.Canvas(w,width=660,height=172,bg=PANEL,highlightthickness=0)
        graph.pack(padx=18,pady=6)
        lines=['Model                   Hits    Macro F1     15 s     30 s    Whole part']
        for k,name in [('Majority','Fold majority'),('Flow','Optical flow'),('Linear','Video + linear'),('Visual','Video GRU'),('Audio','Audio GRU'),('GRU','Video + audio GRU'),('Transformer','Video + audio Transf.')]:
            scores=[data[g][k]['macro'] for g in ('5','15','30','9999')]
            y=12+(len(lines)-1)*24
            graph.create_text(12,y,text=name,fill=FG,anchor='w')
            graph.create_rectangle(192,y-6,192+390*scores[0],y+6,width=0,fill=MINT if k=='GRU' else '#8daee8')
            graph.create_text(590,y,text=f'{scores[0]:.3f}',anchor='w',fill=FG)
            lines.append(f"{name:<22}{data['5'][k]['correct']:>3}/105   "+'    '.join(f'{v:5.3f}' for v in scores))
        tk.Label(w,text='\n'.join(lines),justify='left',font=('Consolas',11),bg=PANEL,fg=FG,padx=12,pady=12).pack(padx=18)
        text(w,'Hits and first F1 exclude overlaps (5 s). Other columns widen the gap.',10,DIM).pack(pady=8)
        text(w,'Observed rows  /  predicted columns',12,MINT).pack()
        models=['Visual','Audio','GRU','Transformer']
        line=[' '*9+'   '.join(f'{k:^16}' for k in ('Video GRU','Audio GRU','Fusion GRU','Transformer')),
              ' '*9+'   '.join(['   A   I   L   R']*4)]
        for i,n in enumerate(NAMES):
            line.append(f'{n:<9}'+'   '.join(''.join(f'{q:4}' for q in data['5'][m]['matrix'][i]) for m in models))
        tk.Label(w,text='\n'.join(line),justify='left',font=('Consolas',11),bg=BG,fg=FG).pack(pady=8)
        text(w,'A Approach     I Ignore     L Look     R Retreat',10,DIM).pack()
        button(w,'Close',w.destroy).pack(pady=12)
    button(top,'Open MP4',custom).pack(side='left')
    button(top,'Pilot results',metrics).pack(side='right')
    button(controls,'1   Play observation',play).pack(side='left')
    run=button(controls,'2   Predict',score,True);run.pack(side='left',padx=8)
    reveal=button(controls,'3   Reveal 2 seconds',outcome);reveal.pack(side='left')
    replay=button(controls,'Replay 0.5x',lambda:play(True,True));replay.pack(side='left',padx=8)
    button(controls,'Reset target',lambda:select() if pick.current()>=0 else load()).pack(side='right')
    screen.bind('<Button-1>',point)
    pick.bind('<<ComboboxSelected>>',select)
    pick.current(0);select()
    if not root:win.mainloop()

if __name__=='__main__':launch(None)
