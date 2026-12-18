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


def build(source, emphasis=1.0):
    """Keep R06 splits, encoding, tree branch and rank blend unchanged."""
    from pathlib import Path
    from hashlib import sha256
    if sha256(source).hexdigest() != 'f5fdc5bd9cce95988f31acb63eb40befbe154a714175324fda8ec01077f8eb20':
        raise ValueError('Expected frozen timing.py')
    code = source.decode()
    helper = Path(__file__).read_text().split('def build(')[0]
    old = 'opt = minimize(objective(x,days,events,penalty),'
    new = """multi = np.array([r['MULTI']=='1' for r in train])
    opt = minimize(pair_loss(x,days,events,multi,penalty,%r),""" % float(emphasis)
    assert code.count(old) == 1
    code = helper + code.replace(old, new).replace("('multisite',np.array", """('other',np.array([v['MULTI']!='1' for v in valid])),
                       ('multisite',np.array""")
    compile(code, 'candidate', 'exec')
    return code


def test():
    x = np.array([[1.,2.],[3.,1.],[0.,2.],[1.,0.],[2.,0.]])
    t = np.array([1,1,1,2,3])
    e = np.array([1,0,1,0,1])
    m = np.array([False,False,True,True,False])
    for weight in (1.,1.5):
        f = pair_loss(x,t,e,m,.05,weight)
        b = np.array([.3,-.7])
        v,g = f(b)
        a = [np.logaddexp(0.,(x[j]-x[i]) @ b) for i in (0,2) for j in (1,3,4)]
        expected = (weight*sum(a[:3])+sum(a[3:]))/(3*(weight+1))+.025*(b@b)
        np.testing.assert_allclose(v,expected)
        numeric = [(f(b+h)[0]-f(b-h)[0])/2e-6 for h in np.eye(2)*1e-6]
        np.testing.assert_allclose(g,numeric,atol=1e-8)
        assert np.isfinite(f(b*10000)[0])
    try:
        pair_loss(x,t,e*0,m,.05)
    except ValueError:
        return
    raise AssertionError('No-event case accepted')


if __name__ == '__main__':
    test()
