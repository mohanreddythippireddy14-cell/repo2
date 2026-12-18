"""Independent replay of fitted linear and CatBoost checkpoints. Never retrains."""
import json,hashlib,csv,sys
import numpy as np
from pathlib import Path
import catboost
from scipy.stats import rankdata

def read(path):
    return json.loads(Path(path).read_bytes())

def replay(n,final=False):
    root=Path('private_data')
    folder=Path(f'run{n}')
    cfg=read(f'spec{n}.json')['cfg']
    archive=read(f'verified{n}.json')
    for name,digest in archive['hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    src=''.join(read(f'R{n}.ipynb')['cells'][0]['source'])
    assert src.replace("Path('/kaggle/input')","Path('../private_data')")== (folder/'train.py').read_text()
    env={}
    exec(src.split('root, = [')[0],env)
    def table(p):
        with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    part='train' if final else 'test'
    items=table(root/(part+'.csv'))
    if final:
        folds=env['split'](items)
        items=[r for r in items if folds[r['USUBJID']]<0]
        assert len(items)==172
    env['history'](root,part,items)
    env['enrich'](root,part,items)
    model=read(folder/'model.json')
    assert model['ridge']['categories']==model['trees']['categories']
    cols=[]
    for spec in model['ridge']['categories']:
        key=spec[0]
        if len(spec)==2: col=[float(r[key]==spec[1]) for r in items]
        else:
            _,center,scale=spec
            col=[.5*np.clip((float(r[key])-center)/scale,-3,3) if r[key]!='' else 0. for r in items]
        cols.append(col)
    x=np.asarray(cols).T.copy()
    linear=x@np.asarray(model['ridge']['coefficients'])
    predictions=[]
    for name in model['trees']['files']:
        reg=catboost.CatBoostRegressor()
        reg.load_model(str(folder/name))
        predictions.append(reg.predict(x,prediction_type='RawFormulaVal',thread_count=2))
    tree=np.mean(predictions,axis=0)
    groups=np.array([r['STUDYTYPE'] for r in items])
    a=cfg.get('linear',.5)
    risk=np.zeros(len(items))
    for g in np.unique(groups):
        ix=groups==g
        risk[ix]=a*((rankdata(linear[ix])-.5)/ix.sum())+(1-a)*((rankdata(tree[ix])-.5)/ix.sum())
    if final:
        assert set(groups)=={'2'}
        return env['concordance']([(float(r['PROGRESSDAY']),int(r['PROGRESS']),p) for r,p in zip(items,risk)])
    saved=table(folder/'submission.csv')
    assert [r['USUBJID'] for r in saved]==[r['USUBJID'] for r in items]
    np.testing.assert_allclose(risk,[float(r['prediction']) for r in saved],rtol=0,atol=1e-12)
    return len(items)

if __name__=='__main__':
    for n in map(int,sys.argv[1:]): print(n,replay(n))
