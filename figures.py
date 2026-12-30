from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json
def font(n):
    for face in ['DejaVuSans.ttf','arial.ttf']:
        try:return ImageFont.truetype(face,n)
        except OSError: pass
    return ImageFont.load_default(size=n)
def chart(title,groups,name):
    pic=Image.new('RGB',(1140,150+len(groups)*224),'#101923')
    d=ImageDraw.Draw(pic)
    def label(x,y,t,c='#f0f5fa',n=24):d.text((x,y),t,fill=c,font=font(n))
    label(40,23,title,n=32)
    label(40,75,'Macro F1    /    0 to 1    /    higher is better','#90aac4')
    for j,(legend,values) in enumerate(groups):
        y=138+j*224
        label(40,y,legend,'#86e2cd',25)
        for k,(m,v) in enumerate(values.items()):
            row=y+45+k*39
            label(40,row,m)
            d.rectangle((290,row+5,990,row+23),fill='#28394f')
            d.rectangle((290,row+5,290+700*v,row+23),fill='#63ebc5' if k==3 else '#8caee8')
            label(1012,row,f'{v:.3f}')
    pic.save('results/'+name+'.png')
def group(data,keys):return dict(zip(['Majority','Video GRU','Audio GRU','Fusion GRU'],[data[k]['macro_f1'] for k in keys]))
db=json.loads(Path('benchmark.json').read_text())
chart('Visible reaction   /   105 targets',[(title,group(db[g],['Majority','Visual','Audio','GRU'])) for title,g in [('Exclude overlaps','5'),('Exclude recording part','9999')]],'movement')
tables=[]
for k,label in [('reply','Original'),('audited','Corrected'),('strict','Earlier speech screen')]:
    q=json.loads(Path('results',k,'metrics.json').read_text())['metrics']
    tables.append((label+'   /   '+str(q['av']['n'])+' actions',group(q,['majority','video','audio','av'])))
chart('Dialogue   /   held-out recording parts',tables,'dialogue')
from part_results import summarize
summarize()
