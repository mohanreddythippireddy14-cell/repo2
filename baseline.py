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


def encode(train, other):
    # Train-only dummy categories. Unseen categories receive zero coefficients.
    categories = [(k,v) for k in BASE for v in sorted({r[k] for r in train})
                  if 5 <= sum(r[k] == v for r in train) <= len(train)-5]
    def matrix(rows):
        return np.array([[r[k] == v for k,v in categories] for r in rows], dtype=float)
    return matrix(train), matrix(other), categories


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


def predict(train, valid, penalty):
    x, z, categories = encode(train, valid)
    days = np.array([float(r['PROGRESSDAY']) for r in train])
    events = np.array([int(r['PROGRESS']) for r in train])
    opt = minimize(objective(x,days,events,penalty),np.zeros(x.shape[1]),
                   method='L-BFGS-B',jac=True,options={'maxiter':200})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(opt.message)
    return z @ opt.x, dict(categories=categories, coefficients=opt.x.tolist())


def run(root, expected_split, penalty=0.05):
    raw = (root/'train.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56':
        raise ValueError('Dataset changed')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    folds = split(rows)
    assert len(rows) == len(folds)
    assert hashlib.sha256(json.dumps(folds, sort_keys=True).encode()).hexdigest() == expected_split
    dev = [r for r in rows if folds[r['USUBJID']] >= 0]
    scores = []
    for i in range(5):
        tr = [r for r in dev if folds[r['USUBJID']] != i]
        va = [r for r in dev if folds[r['USUBJID']] == i]
        pred, _ = predict(tr,va,penalty)
        scores.append(float(concordance([(float(r['PROGRESSDAY']),int(r['PROGRESS']),v)
                                         for r,v in zip(va,pred)])))
    test = list(csv.DictReader((root/'test.csv').open(encoding='utf-8-sig')))
    sample = list(csv.DictReader((root/'sample_submission.csv').open(encoding='utf-8-sig')))
    ids = [r['USUBJID'] for r in test]
    assert len(set(ids)) == len(ids) == len(sample) > 0
    assert set(ids) == {r['USUBJID'] for r in sample}
    risks, model = predict(dev,test,penalty)
    assert np.isfinite(risks).all()
    with open('submission.csv','w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['USUBJID','prediction'])
        writer.writerows(zip(ids,risks))
    report = dict(registry_fold_c=scores,mean=float(np.mean(scores)),split=expected_split,
                  penalty=penalty,numpy=np.__version__,scipy=scipy.__version__)
    Path('diagnostics.json').write_text(json.dumps(report))
    Path('model.json').write_text(json.dumps(model))
    print(json.dumps(report))

root, = [p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'test.csv').is_file()]
run(root, 'd30e6e5745c564e5b610a5a9e499e4a4aa87bc8fe0887ad73317c8ab33527ca7')
