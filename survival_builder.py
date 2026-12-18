"""Generate standalone offline notebooks from the frozen timing baseline."""
import json, hashlib
from pathlib import Path
FEATURES = {
 'first':('ECOG','ECOGDAY','ECOG','first'), 'latest':('ECOG','ECOGDAY','ECOG','last'),
 'change':('ECOG','ECOGDAY','ECOG','delta'), 'weight':('VS','VSTESTDAY','WEIGHT','relative'),
 'pulse':('VS','VSTESTDAY','HRTRATE','mean'), 'ecg':('ECG','ECGDAY','EGHEARTRAT','mean'),
 **{f'q{i}':('QS1' if i<=3 else 'QS2','QSDAY',f'SCORE{i}','mean') for i in range(1,6)}}

EXTRA = """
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
"""

def build(cfg):
    path=Path('timing.py')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='f5fdc5bd9cce95988f31acb63eb40befbe154a714175324fda8ec01077f8eb20'
    src=path.read_text()
    if cfg.get('pair'):
        from pair_rank import build as pair
        src=pair(path.read_bytes(),cfg['pair'])
    src=src.replace('\r\n','\n')
    feat={k:FEATURES[k] for k in cfg['fields']}
    src=src.replace('def run(root, expected_split):','features='+repr(feat)+'\n'+EXTRA+'\ndef run(root, expected_split):')
    src=src.replace("    BASE.extend(history", "    enrich(root,'train',dev)\n    NUMERIC.extend(features)\n    BASE.extend(history")
    src=src.replace('    risks, model', "    enrich(root,'test',test)\n    risks, model")
    src=src.replace('    scores = []\n    for i in range(5):','    scores = []\n    oof=[]\n    for i in range(5):')
    src=src.replace('        scores.append(float(concordance',"""        oof.extend((i,r['USUBJID'],float(p)) for r,p in zip(va,pred))
        scores.append(float(concordance""")
    src=src.replace('    print(json.dumps(report))',"""    if Path('local.flag').exists():
        Path('oof.json').write_text(json.dumps(oof,allow_nan=False))
    print('Completed five folds and development refit')""")
    for old,new in [('iterations=160','iterations='+str(cfg.get('iterations',160))),('depth=4','depth='+str(cfg.get('depth',4))),('ridge(train, valid, 0.05)','ridge(train, valid, '+str(cfg.get('penalty',.05))+')'),('prediction = .5*x + .5*y','prediction = '+str(cfg.get('linear',.5))+'*x + '+str(1-cfg.get('linear',.5))+'*y')]:
        assert old in src
        src=src.replace(old,new)
    if cfg.get('drop'):
        src=src.replace('    NUMERIC.extend(features)','    NUMERIC.remove('+repr(cfg['drop'])+')\n    NUMERIC.extend(features)')
    assert src.count('oof=[]')==1
    compile(src,'candidate','exec')
    return src
