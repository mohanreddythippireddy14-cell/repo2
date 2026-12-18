from pathlib import Path
import json,hashlib
base=Path('timing.py').read_text()
helpers=Path('landmark_signals.py').read_text().split('def run(kind')[0]
assert hashlib.sha256(Path('timing.py').read_bytes()).hexdigest()==json.load(open('review06.json'))['sha256']
for tag,kind in [('08','ecog'),('09','weight')]:
    src=helpers+"""
def adjust(root,part,patients,pred):
    v=signal(root,part,patients,KIND)
    groups=np.array([r['STUDYTYPE'] for r in patients])
    risk=pred.copy()
    for g in np.unique(groups):
        m=groups==g
        risk[m]=.95*pred[m]+.05*(.5+centered(v[m]))
    return risk
""".replace('KIND',repr(kind))+base
    src=src.replace('scores = []\n    for i in range(5):','baseline_scores = []\n    scores = []\n    for i in range(5):').replace('pred, _ = predict(tr,va)',"""pred, _ = predict(tr,va)
        baseline_scores.append(float(concordance([(float(r['PROGRESSDAY']),int(r['PROGRESS']),v) for r,v in zip(va,pred)])))
        pred = adjust(root,'train',va,pred)""").replace('risks, model = predict(dev,test,True)',"""risks, model = predict(dev,test,True)
    risks = adjust(root,'test',test,risks)""").replace('report = dict(checks=checks','report = dict(baseline_scores=baseline_scores,baseline_checks=checks')
    assert 'baseline_scores = []' in src
    compile(src,'offline','exec')
    env={}
    exec(src.split('root, = [')[0],env)
    rows=env['rows']
    test=rows(Path('private_data/test.csv'))
    pred=env['np'].array([float(r['prediction']) for r in rows(Path('run06/submission.csv'))])
    assert [r['USUBJID'] for r in test]==[r['USUBJID'] for r in rows(Path('run06/submission.csv'))]
    risk=env['adjust'](Path('private_data'),'test',test,pred)
    assert list(risk)==[float(r['prediction']) for r in rows(Path('run'+tag+'/submission.csv'))]
    nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=src.splitlines(True))])
    Path('R'+tag+'.ipynb').write_text(json.dumps(nb),encoding='utf8')
    print(tag,hashlib.sha256(Path('R'+tag+'.ipynb').read_bytes()).hexdigest())
