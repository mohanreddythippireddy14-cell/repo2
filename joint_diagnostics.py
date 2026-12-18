"""Add validation-only error attribution to a frozen candidate. No fitting or submission."""
import numpy as np


def breakdown(pairs, day, multi, a, b, c):
    result = {}
    for period, t in [('early',day<=365), ('later',day>365)]:
        for sites, s in [('multi',multi), ('other',~multi)]:
            m = pairs & (t & s)[:,None]
            result[period+'_'+sites] = dict(
                pairs=int(m.sum()), shared_loss=float((1-c[m & (a==b)]).sum()),
                linear_loss=float((1-a[m]).sum()), tree_loss=float((1-b[m]).sum()),
                blend_loss=float((1-c[m]).sum()))
    if sum(r['pairs'] for r in result.values()) != int(pairs.sum()):
        raise ValueError('Incomplete partition')
    if sum(r['blend_loss'] for r in result.values()) != float((1-c[pairs]).sum()):
        raise ValueError('Inconsistent credit')
    return result


def instrument(source):
    import inspect
    anchor = 'checks.append(dict(pairs=int(pairs.sum()),'
    if source.count(anchor)!=1:
        raise ValueError('Unknown diagnostics layout')
    line = "joint = breakdown(pairs,day,np.array([v['MULTI']=='1' for v in valid]),a,b,c)"
    out = inspect.getsource(breakdown) + '\n' + source.replace(anchor,line+'\n        '+anchor+'joint=joint,')
    compile(out,'diagnostic_candidate','exec')
    return out


if __name__ == '__main__':
    from pathlib import Path
    from pair_rank import build
    p = np.triu(np.ones((4,4),dtype=bool),1)
    a = np.zeros((4,4))
    b = a.copy()
    b[1,2] = 1
    r = breakdown(p,np.array([365,366,367,368]),np.array([False,True,False,True]),a,b,(a+b)/2)
    assert r['early_other']['shared_loss']==3 and r['later_multi']['blend_loss']==1.5
    assert r['later_multi']['shared_loss']==1 and r['early_multi']['pairs']==0
    for weight in (1,1.5):
        base = build(Path('timing.py').read_bytes(),weight)
        code = instrument(base)
        assert code.split('return prediction, dict')[-1]==base.split('return prediction, dict')[-1]
        Path(f'joint_candidate_{weight}.py').write_bytes(code.encode())
