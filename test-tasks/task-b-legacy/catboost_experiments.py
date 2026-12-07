from experiments import *
from catboost import CatBoostClassifier

def catpredict(a,b,kind,depth=5,iterations=600):
    fa,fb=features(a,b,kind if kind in ['history','encoding'] else 'base')
    cats=[] if kind=='numeric' else [c for c in fa if c.startswith('cat_')]
    if kind=='ids':
        for c in ['entity_id','group_id']:
            fa[c]=a[c].to_numpy();fb[c]=b[c].to_numpy();cats.append(c)
    for c in cats:
        fa[c]=fa[c].astype(str);fb[c]=fb[c].astype(str)
    fa=fa.fillna(-999);fb=fb.fillna(-999)
    w=None if kind!='weighted' else np.exp2((a.event_time-a.event_time.max())/(60*86400))
    m=CatBoostClassifier(iterations=iterations,depth=depth,learning_rate=.035,l2_leaf_reg=10,loss_function='Logloss',verbose=False,thread_count=4,random_seed=42,allow_writing_files=False)
    m.fit(fa,a.target,cat_features=cats,sample_weight=w)
    return m.predict_proba(fb)[:,1]

if __name__=='__main__':
    x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
    reports=json.loads((ROOT/'experiment_results.json').read_text())
    for day,seed in [(90,42),(120,2026)]:
        a,b=split(x,day,seed)
        saved=dict(np.load(ROOT/f'predictions_{day}.npz'))
        for kind,depth in [('base',5),('base',7),('ids',5),('history',5),('encoding',5),('weighted',5)]:
            pr=catpredict(a,b,kind,depth)
            name=f'cat_{kind}_{depth}';saved[name]=pr
            report={'day':day,'model':name,**metrics(a,b,pr)};reports.append(report);print(json.dumps(report),flush=True)
            np.savez_compressed(ROOT/f'predictions_{day}.npz',**saved)
            (ROOT/'experiment_results.json').write_text(json.dumps(reports,indent=2))
