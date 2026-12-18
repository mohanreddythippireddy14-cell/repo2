"""Pairwise logistic replacement for the R06 ridge branch. Run directly for self-tests."""
import numpy as np


def pair_loss(x, days, events, multi, penalty, emphasis=1.0):
    n = len(days)
    if x.shape[0] != n or events.shape != (n,) or multi.shape != (n,):
        raise ValueError('Inconsistent dimensions')
    if emphasis <= 0 or not np.isfinite(days).all() or not np.isin(events, [0,1]).all():
        raise ValueError('Invalid risk set')
    observed = events.astype(bool)
    i, j = np.nonzero(observed[:, None] & ((days[:, None] < days) |
                      ((days[:, None] == days) & ~observed)))
    if not len(i):
        raise ValueError('No comparable pairs')
    w = np.where(multi[i], 1., float(emphasis))
    w /= w.sum()

    def evaluate(beta):
        eta = x @ beta
        margin = eta[j] - eta[i]
        value = w @ np.logaddexp(0., margin)
        slope = w * np.exp(-np.logaddexp(0., -margin))
        grad = np.bincount(j, slope, minlength=n) - np.bincount(i, slope, minlength=n)
        return value + penalty*(beta @ beta)/2, x.T @ grad + penalty*beta
    return evaluate


"""Read verified training bytes on stdin. Persist only aggregate development statistics."""
import collections
import csv
import hashlib
import io
import json
import pathlib
import sys

def split(rows):
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[row["PROGRESS"]].append(row["USUBJID"])
    folds = {}
    for group in buckets.values():
        group.sort(key=lambda uid: hashlib.sha256(("42:" + uid).encode()).digest())
        cutoff = round(len(group)*0.15)
        for i, uid in enumerate(group):
            folds[uid] = -1 if i < cutoff else (i-cutoff) % 5
    return folds

"""Synthetic diagnostic based on the published Novartis evaluation definition."""
from math import isfinite
from random import Random


def concordance(rows):
    """Rows are (day, observed event, predicted risk). O(n log n)."""
    if any(e not in (0, 1) or not isfinite(t) or not isfinite(r)
           for t, e, r in rows):
        raise ValueError("Invalid survival observation")
    ranks = {v: i for i, v in enumerate(sorted({r for _, _, r in rows}), 1)}
    tree = [0] * (len(ranks) + 1)

    def count(i):
        total = 0
        while i:
            total += tree[i]
            i -= i & -i
        return total

    pairs = points = seen = 0
    # Later observations first. Same-day censored rows precede all events.
    pending = []
    last = None
    for day, event, risk in sorted(rows, key=lambda row: (-row[0], row[1])):
        if day != last:
            for i in pending:
                while i < len(tree):
                    tree[i] += 1
                    i += i & -i
            seen += len(pending)
            pending.clear()
            last = day
        i = ranks[risk]
        if event:
            points += count(i - 1) + count(i)
            pairs += seen
            pending.append(i)
        else:
            seen += 1
            while i < len(tree):
                tree[i] += 1
                i += i & -i
    if not pairs:
        raise ValueError("No comparable pairs")
    return points / (2 * pairs)


def score(studies):
    if set(studies) != {1, 2}:
        raise ValueError("Official score requires both studies")
    return (concordance(studies[1]) + concordance(studies[2])) / 2


"""Offline Kaggle CPU workload. Uses a fixed development split and excludes the holdout."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize



BASE = ("AGEGROUP HISTGRAD MENOSTAT META METALOC1 METALOC2 METALOC3 METALOC4 "
        "METALOC5 METALOC6 RECSTATUS1 RECSTATUS2 RECSTATUS3 STAGEBSL STAGEINIT "
        "THERAPY1 THERAPY2 THERAPY3 THERAPY4").split()


NUMERIC = ['stage_age', 'last_med']

def encode(train, other):
    # Train-only dummy categories. Unseen categories receive zero coefficients.
    categories = [(k,v) for k in BASE for v in sorted({r[k] for r in train})
                  if 5 <= sum(r[k] == v for r in train) <= len(train)-5]
    def matrix(rows):
        return np.array([[r[k] == v for k,v in categories] for r in rows], dtype=float)

    # Fit scales only on the fit partition. Unknown values receive the fit median.
    x, z = matrix(train), matrix(other)
    for key in NUMERIC:
        def col(rows):
            return np.asarray([float(r[key]) if r.get(key) not in ('',None) else np.nan for r in rows])
        a, b = col(train), col(other)
        if np.isfinite(a).sum()<10:
            continue
        center = np.nanmedian(a)
        scale = np.nanstd(a)
        if scale<1e-8:
            continue
        def normalize(c):
            return np.clip(np.nan_to_num((c-center)/scale),-3,3)*0.5
        x = np.column_stack((x,normalize(a)))
        z = np.column_stack((z,normalize(b)))
        categories.append((key,float(center),float(scale)))
    return x,z,categories



def objective(x, days, events, penalty):
    # Breslow ties: include the entire tied risk set at each event time.
    order = np.argsort(-days)
    x, days, events = x[order], days[order], events[order]
    ends = np.flatnonzero(np.r_[days[:-1] != days[1:], True])
    starts = np.r_[0, ends[:-1]+1]
    deaths = np.add.reduceat(events, starts)
    n = events.sum()
    if not n:
        raise ValueError("No events")
    def loss(beta):
        eta = x @ beta
        hazards = np.exp(eta - eta.max())
        denom = hazards.cumsum()[ends]
        loglik = events @ eta - deaths @ (np.log(denom) + eta.max())
        scale = np.cumsum((deaths / denom)[::-1])[::-1]
        grad = x.T @ (hazards * np.repeat(scale, ends-starts+1) - events)
        return -loglik/n + penalty*(beta @ beta)/2, grad/n + penalty*beta
    return loss


def ridge(train, valid, penalty):
    x, z, categories = encode(train, valid)
    days = np.array([float(r['PROGRESSDAY']) for r in train])
    events = np.array([int(r['PROGRESS']) for r in train])
    multi = np.array([r['MULTI']=='1' for r in train])
    opt = minimize(pair_loss(x,days,events,multi,penalty,1.0),np.zeros(x.shape[1]),
                   method='L-BFGS-B',jac=True,options={'maxiter':200})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(opt.message)
    return z @ opt.x, dict(categories=categories, coefficients=opt.x.tolist())


import catboost

def boosted(train, valid, save=False):
    x,z,categories=encode(train,valid)
    y=np.array([float(r['PROGRESSDAY']) * (1 if int(r['PROGRESS']) else -1) for r in train])
    scores=[]
    paths=[]
    for seed in (42,123,777):
        tree=catboost.CatBoostRegressor(loss_function='Cox',iterations=160,depth=4,
              learning_rate=0.04,l2_leaf_reg=5,random_seed=seed,thread_count=2,
              verbose=False,allow_writing_files=False)
        tree.fit(x,y)
        scores.append(tree.predict(z,prediction_type='RawFormulaVal'))
        if save:
            name='tree_'+str(seed)+'.cbm'
            tree.save_model(name)
            paths.append(name)
    return np.mean(scores,axis=0),dict(categories=categories,files=paths)

"""Fixed within-study percentile ranks and validation-only pair diagnostics."""
import numpy as np
from scipy.stats import rankdata


def ranked(values, rows):
    result = np.zeros(len(rows))
    groups = np.asarray([r['STUDYTYPE'] for r in rows])
    for group in np.unique(groups):
        idx = groups == group
        result[idx] = (rankdata(values[idx], method='average') - .5) / idx.sum()
    return result


def predict(train, valid, save=False):
    linear, coeff = ridge(train, valid, 0.05)
    nonlinear, trees = boosted(train, valid, save)
    x = ranked(linear, valid)
    y = ranked(nonlinear, valid)
    prediction = 0.5*x + 0.5*y
    if not save:
        day = np.array([float(r['PROGRESSDAY']) for r in valid])
        observed = np.array([int(r['PROGRESS']) for r in valid], bool)
        pairs = observed[:,None] & ((day[:,None] < day) |
                  ((day[:,None] == day) & ~observed))
        def credit(scores):
            delta = scores[:,None]-scores
            return (delta > 0) + .5*(delta == 0)
        a,b,c = map(credit, (x,y,prediction))
        slices = {}
        for key,flag in [('early',day<=365), ('later',day>365),
                         ('other',np.array([v['MULTI']!='1' for v in valid])),
                       ('multisite',np.array([v['MULTI']=='1' for v in valid]))]:
            mask = pairs & flag[:,None]
            slices[key] = [int(mask.sum()),float((1-c[mask]).sum())]
        checks.append(dict(pairs=int(pairs.sum()), disagreement=int(((a!=b)&pairs).sum()),
                           corrected=float(np.maximum(c-b,0)[pairs].sum()),
                           lost=float(np.maximum(b-c,0)[pairs].sum()),slices=slices,
                           ridge=float(a[pairs].mean()),tree=float(b[pairs].mean())))
    return prediction, dict(ridge=coeff, trees=trees)


checks = []

def history(root, part, patients):
    # Only exposure and response observed by the landmark are used.
    subset = {r['USUBJID'] for r in patients}
    prior = collections.defaultdict(list)
    with (root/part/'PriorMED.csv').open(encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            if r['USUBJID'] not in subset:
                continue
            if r['PTMEDSTARTDAY'] and float(r['PTMEDSTARTDAY'])<=99:
                prior[r['USUBJID']].append(r)
    fields = ['SITES','MULTI','DURATION','PRIOR','PD','RECENT','SERIOUS','DOSE']
    for r in patients:
        meds = prior[r['USUBJID']]
        complete = [m for m in meds if m['PTMEDENDDAY'] and float(m['PTMEDENDDAY'])<=99]
        pd = [m for m in complete if m['PTMEDBRESP'] in ('4','4.0') or m['PTMEDREAS'] in ('1','1.0')]
        sites = sum(r['METALOC'+str(i)] in ('1','1.0') for i in range(1,7))
        day = r['STAGEINITDAY']
        duration = sum(-float(day)>x for x in (90,365,1095,1825)) if day else 'NA'
        recent = any(float(m['PTMEDENDDAY'])>=-180 for m in pd)
        vals = [min(sites,3),int(sites>=2),duration,min(3,len(meds)),min(2,len(pd)),
                int(recent),int(float(r['SAECOUNT'] or 0)>0),r['AEACNRIB']]
        r.update(zip(fields,map(str,vals)))
        r['stage_age']=np.log1p(max(0,99-float(day))) if day else ''
        r['last_med']=np.log1p(99-max(float(m['PTMEDENDDAY']) for m in complete)) if complete else ''
    return fields


features={'latest': ('ECOG', 'ECOGDAY', 'ECOG', 'last'), 'change': ('ECOG', 'ECOGDAY', 'ECOG', 'delta'), 'weight': ('VS', 'VSTESTDAY', 'WEIGHT', 'relative'), 'q4': ('QS2', 'QSDAY', 'SCORE4', 'mean'), 'q5': ('QS2', 'QSDAY', 'SCORE5', 'mean')}

def enrich(root,part,people):
    for key,(name,day,field,mode) in features.items():
        grouped={r['USUBJID']:[] for r in people}
        with (root/part/(name+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                uid=r['USUBJID']
                if uid not in grouped or not r[day] or not r[field] or float(r[day])>99:
                    continue
                v=float(r[field])
                if name=='ECOG' and v not in range(5): continue
                if np.isfinite(v): grouped[uid].append((float(r[day]),v))
        for r in people:
            seq=sorted(grouped[r['USUBJID']])
            r[key]=''
            if not seq: continue
            a,b=seq[0],seq[-1]
            if mode=='first': v=a[1]
            elif mode=='last': v=b[1]
            elif mode=='mean': v=float(np.mean([x[1] for x in seq]))
            elif b[0]-a[0]<21: continue
            elif mode=='delta': v=b[1]-a[1]
            elif a[1]>0: v=b[1]/a[1]-1
            else: continue
            r[key]=str(v)

def run(root, expected_split):
    raw = (root/'train.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56':
        raise ValueError('Dataset changed')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    folds = split(rows)
    assert len(rows) == len(folds)
    assert hashlib.sha256(json.dumps(folds, sort_keys=True).encode()).hexdigest() == expected_split
    dev = [r for r in rows if folds[r['USUBJID']] >= 0]
    enrich(root,'train',dev)
    NUMERIC.extend(features)
    BASE.extend(history(root,'train',dev))
    scores = []
    oof=[]
    for i in range(5):
        tr = [r for r in dev if folds[r['USUBJID']] != i]
        va = [r for r in dev if folds[r['USUBJID']] == i]
        pred, _ = predict(tr,va)
        oof.extend((i,r['USUBJID'],float(p)) for r,p in zip(va,pred))
        scores.append(float(concordance([(float(r['PROGRESSDAY']),int(r['PROGRESS']),v)
                                         for r,v in zip(va,pred)])))
    test = list(csv.DictReader((root/'test.csv').open(encoding='utf-8-sig')))
    sample = list(csv.DictReader((root/'sample_submission.csv').open(encoding='utf-8-sig')))
    ids = [r['USUBJID'] for r in test]
    assert len(set(ids)) == len(ids) == len(sample) > 0
    assert set(ids) == {r['USUBJID'] for r in sample}
    history(root,'test',test)
    enrich(root,'test',test)
    risks, model = predict(dev,test,True)
    assert np.isfinite(risks).all()
    with open('submission.csv','w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['USUBJID','prediction'])
        writer.writerows(zip(ids,risks))
    report = dict(checks=checks,registry_fold_c=scores,mean=float(np.mean(scores)),split=expected_split,
                  catboost=catboost.__version__,numpy=np.__version__,scipy=scipy.__version__)
    Path('diagnostics.json').write_text(json.dumps(report))
    Path('model.json').write_text(json.dumps(model))
    if Path('local.flag').exists():
        Path('oof.json').write_text(json.dumps(oof,allow_nan=False))
    print('Completed five folds and development refit')

root, = [p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'test.csv').is_file()]
run(root, 'd30e6e5745c564e5b610a5a9e499e4a4aa87bc8fe0887ad73317c8ab33527ca7')
