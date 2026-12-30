"""Keep the original manifest immutable. Apply verified subtitle corrections here."""
from btr import data,experiment
from threadpoolctl import threadpool_limits
def corrected():
    rows=data.read('data/encounters.csv')
    v,a,length=data.load_cache('data/features.npz',rows)
    for r in rows:
        if r['id']=='P029-45':
            r.update(response='response',onset_s='3022.599',notes='Police issue a new order to get down at +1.584 s after an earlier line.')
    data.validate(rows,'reply')
    data.write('data/audited.csv',rows)
    return rows,v,a,length
if __name__=='__main__':
    with threadpool_limits(limits=1):
        rows,v,a,length=corrected()
        experiment.evaluate(rows,v,a,length,'reply','results/audited')
