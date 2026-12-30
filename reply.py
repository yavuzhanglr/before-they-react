from btr import data, experiment
if __name__ == '__main__':
    rows=data.read('data/encounters.csv')
    v,a,length=data.load_cache('data/features.npz',rows)
    experiment.evaluate(rows,v,a,length,'reply','results/reply')
