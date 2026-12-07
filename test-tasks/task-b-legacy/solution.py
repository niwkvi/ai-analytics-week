from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
DROP=['row_id','target','entity_id','group_id','f_11','f_18','f_22']
SMALL=['f_20','f_17','f_19','f_16','f_00','f_14','cat_00','cat_01','f_13','f_15']

def predict(a,b):
 preds=[]
 for start,small,seed in [(0,False,42),(.4,False,43),(.4,True,44)]:
  tr=a.iloc[int(len(a)*start):]
  cols=SMALL if small else [c for c in a if c not in DROP]
  m=HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=7,learning_rate=.04,l2_regularization=10,early_stopping=False,random_state=seed)
  m.fit(tr[cols],tr.target)
  preds.append(m.predict_proba(b[cols])[:,1])
 return np.average(preds,axis=0,weights=[.4,.3,.3]),preds

def metric(a,b,p):
 cold=(~b.entity_id.isin(a.entity_id)|~b.group_id.isin(a.group_id)).to_numpy()
 blocks=np.array_split(np.arange(len(b)),3)
 auc=[roc_auc_score(b.target.iloc[i],p[i]) for i in blocks]+[roc_auc_score(b.target[cold],p[cold])]
 return {'auc':auc,'R':.5*np.mean(auc[:3])+.25*auc[3]+.25*min(auc)}

if __name__=='__main__':
 import sys
 x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
 if '--validate' in sys.argv:
  reports=[]
  for frac,seed in [(.60,789),(.75,456)]:
   a=x.iloc[:int(len(x)*frac)].copy();b=x.iloc[int(len(x)*frac):].copy()
   rng=np.random.default_rng(seed)
   es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False)
   a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)]
   pr,pp=predict(a,b)
   report={'fraction':frac,'ensemble':metric(a,b,pr),'individual':[metric(a,b,p) for p in pp]}
   reports.append(report);print(json.dumps(report),flush=True)
  (ROOT/'validation_results.json').write_text(json.dumps(reports,indent=2))
 else:
  t=pd.read_csv(ROOT/'test.csv')
  pr,_=predict(x,t)
  out=pd.DataFrame({'row_id':t.row_id,'prediction':pr})
  assert len(out)==len(t) and out.row_id.is_unique and set(out.row_id)==set(t.row_id)
  assert np.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all()
  out.to_csv(ROOT/'submission.csv',index=False)
  print('Saved',len(out),'rows',flush=True)
