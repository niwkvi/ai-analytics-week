"""Compare invariant structural specialists against the accepted baseline."""
from collections import Counter
import csv,json,math,random
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from solve import ROOT,read_csv,fit,predict,scores,run_lengths
from structure_diagnostics import features,canonical


def expanded(signal,model):
    d=features(signal)
    d.update({f'canonical_{i}':v for i,v in enumerate(canonical(signal))})
    for i in range(len(signal)):
        for j in range(i+1,len(signal)):
            # Symmetric equality features; alphabet renaming and reversal invariant.
            d[f'eq_{i}_{j}']=(int(signal[i]==signal[j])+int(signal[-1-i]==signal[-1-j]))/2
    lengths=sorted(run_lengths(signal),reverse=True)
    d.update({f'top_run_{i}':lengths[i] if i<len(lengths) else 0 for i in range(8)})
    sc=scores(signal,model)
    d.update({f'logp_{i}':max(v,-200) for i,v in enumerate(sc)})
    d['log_odds_2_0']=max(sc[2],-200)-sc[0]
    return d


def folds(rows,seed):
    rng=random.Random(seed);result=[[] for _ in range(5)]
    for source in range(3):
        ids=[i for i,row in enumerate(rows) if int(row['source'])==source];rng.shuffle(ids)
        for j,i in enumerate(ids):result[j%5].append(i)
    return result


def learners():
    return {
        'hist7': HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=7,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=42),
        'trees': ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.8,n_jobs=4,random_state=42),
        'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)),
    }


def main():
    rows=read_csv('train_signals.csv');test=read_csv('test_signals.csv');y=np.array([int(r['source']) for r in rows])
    reports=[];oof={};thresholds=[.5,.8,.95,.99]
    for seed in [42,123,2026]:
        base=np.zeros(len(rows),dtype=int);prob={name:np.zeros(len(rows)) for name in learners()}
        for fold,ids in enumerate(folds(rows,seed)):
            ids=np.array(ids);tr=np.setdiff1d(np.arange(len(rows)),ids)
            model=fit([rows[i] for i in tr]);base[ids]=[predict(rows[i]['string'],model) for i in ids]
            vec=DictVectorizer(sparse=False)
            fa=vec.fit_transform(expanded(rows[i]['string'],model) for i in tr)
            fb=vec.transform(expanded(rows[i]['string'],model) for i in ids)
            mask=y[tr]!=1
            for name,learner in learners().items():
                learner.fit(fa[mask],y[tr][mask]);zero=list(learner.classes_).index(0)
                prob[name][ids]=learner.predict_proba(fb)[:,zero]
            print('seed',seed,'fold',fold+1,'done',flush=True)
        reports.append({'seed':seed,'model':'baseline','errors':int(np.sum(base!=y))})
        for name,p0 in prob.items():
            for threshold in thresholds:
                pr=base.copy();pr[(base==2)&(p0>=threshold)]=0
                report={'seed':seed,'model':name,'threshold':threshold,'errors':int(np.sum(pr!=y)),'corrected':int(np.sum((base!=y)&(pr==y))),'new_errors':int(np.sum((base==y)&(pr!=y))),'changed':np.flatnonzero(pr!=base).tolist()}
                reports.append(report);print(json.dumps(report),flush=True)
            oof[f'{seed}_{name}']=p0
        oof[f'{seed}_baseline']=base
        (ROOT/'improvement_results.json').write_text(json.dumps(reports,indent=2))
        np.savez_compressed(ROOT/'structure_oof.npz',target=y,**oof)
    # Freeze promotion rule before inspecting any test changes: must improve all three seeds.
    eligible=[]
    for name in learners():
        for threshold in thresholds:
            rs=[r for r in reports if r['model']==name and r.get('threshold')==threshold]
            baselines=[r['errors'] for r in reports if r['model']=='baseline']
            if all(r['errors']<b for r,b in zip(rs,baselines)):
                eligible.append((sum(r['errors'] for r in rs),name,threshold))
    summary={'promoted':False,'reason':'No structural specialist improved the baseline on all three repeated splits.'}
    if eligible:
        _,name,threshold=min(eligible);model=fit(rows);vec=DictVectorizer(sparse=False)
        fa=vec.fit_transform(expanded(r['string'],model) for r in rows)
        fb=vec.transform(expanded(r['string'],model) for r in test)
        mask=y!=1;learner=learners()[name];learner.fit(fa[mask],y[mask]);p0=learner.predict_proba(fb)[:,list(learner.classes_).index(0)]
        base=np.array([predict(r['string'],model) for r in test]);pr=base.copy();pr[(base==2)&(p0>=threshold)]=0
        changes=np.flatnonzero(pr!=base).tolist()
        summary={'promoted':True,'model':name,'threshold':threshold,'test_changes':changes}
        if changes:
            with (ROOT/'answers_v2.csv').open('w',newline='') as file:
                writer=csv.DictWriter(file,fieldnames=['string','source']);writer.writeheader()
                writer.writerows({'string':r['string'],'source':int(p)} for r,p in zip(test,pr))
    (ROOT/'improvement_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
