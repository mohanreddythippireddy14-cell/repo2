"""Fixed landmark signal diagnostics. No fitting. Requires timing.py and the original R06 CSV."""
import csv, hashlib, json, statistics, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def signal(root,part,patients,kind):
    name,day,key={'ecog':('ECOG','ECOGDAY','ECOG'),'weight':('VS','VSTESTDAY','WEIGHT')}[kind]
    groups={r['USUBJID']:[] for r in patients}
    for r in rows(root/part/(name+'.csv')):
        uid=r['USUBJID']
        if uid in groups and r[day] and float(r[day])<=99 and r[key]:
            value=float(r[key])
            if (kind=='ecog' and value in range(5)) or (kind=='weight' and value>0):
                groups[uid].append((float(r[day]),value))
    values=[]
    for v in groups.values():
        v.sort()
        if kind=='ecog':
            values.append(v[-1][1] if v else np.nan)
        else:
            values.append(1-v[-1][1]/v[0][1] if v and v[-1][0]-v[0][0]>=21 else np.nan)
    return np.array(values)

def centered(v):
    mask=np.isfinite(v)
    out=np.zeros(len(v))
    if mask.any():
        out[mask]=(rankdata(v[mask])-.5)/mask.sum()-.5
    return out

def run(kind,out):
    root=Path('private_data')
    assert sha(root/'train.csv')=='8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56'
    source=Path('timing.py')
    assert sha(source)==json.loads(Path('review06.json').read_text())['sha256']
    env={}
    exec(source.read_text().split('root, = [')[0],env)
    train=rows(root/'train.csv')
    folds=env['split'](train)
    assert hashlib.sha256(json.dumps(folds,sort_keys=True).encode()).hexdigest()=='d30e6e5745c564e5b610a5a9e499e4a4aa87bc8fe0887ad73317c8ab33527ca7'
    dev=[r for r in train if folds[r['USUBJID']]>=0]
    env['history'](root,'train',dev)
    report=[]
    for f in range(5):
        val=[r for r in dev if folds[r['USUBJID']]==f]
        v=signal(root,'train',val,kind)
        multi=np.array([r['MULTI']=='1' for r in val])
        t=np.array([float(r['PROGRESSDAY']) for r in val])
        e=np.array([int(r['PROGRESS']) for r in val],bool)
        pair=e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e))
        control=np.array([int(r['SITES'])+int(r['PD'])+int(r['RECENT']) for r in val])
        def score(x):
            credit=(x[:,None]>x)+.5*(x[:,None]==x)
            return [float(credit[pair & m[:,None]].mean()) for m in (t>=-np.inf,~multi,multi,t>365)]
        report.append(dict(control=score(control),added=score(control+centered(v)),alone=score(centered(v)),coverage=float(np.isfinite(v).mean())))
    ref=Path('run06/submission.csv')
    assert sha(ref)=='e223783fad0099fc538662a5b3b562d61d44a6ba0de7b71f10cfd3b37ab4dc83'
    baseline={r['USUBJID']:float(r['prediction']) for r in rows(ref)}
    test=rows(root/'test.csv')
    ids=[r['USUBJID'] for r in test]
    sample=rows(root/'sample_submission.csv')
    assert set(ids)==set(baseline)=={r['USUBJID'] for r in sample} and len(ids)==len(sample)==len(baseline)
    v=signal(root,'test',test,kind)
    groups=np.array([r['STUDYTYPE'] for r in test])
    risk=np.array([baseline[i] for i in ids])
    for g in np.unique(groups):
        m=groups==g
        risk[m]=.95*risk[m]+.05*(.5+centered(v[m]))
    assert np.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1
    out.mkdir()
    with (out/'submission.csv').open('x',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['USUBJID','prediction'])
        writer.writerows(zip(ids,risk))
    assert [r['USUBJID'] for r in rows(out/'submission.csv')]==ids
    (out/'diagnostics.json').write_text(json.dumps(dict(signal=kind,folds=report,scope='Study 2 proxy tie break only. R06 blend OOF unavailable.'),allow_nan=False))
    print(len(ids),sha(out/'submission.csv'))

if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
