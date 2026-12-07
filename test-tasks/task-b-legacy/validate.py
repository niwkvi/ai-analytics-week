from pathlib import Path
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'train.csv').sort_values('event_time').reset_index(drop=True)

def encode(a,b,seed=42):
 a=a.copy();b=b.copy();kf=KFold(5,shuffle=True,random_state=seed)
 for keys,c,s in [(['group_id'],'f_11',30),(['entity_id'],'f_22',20),(['entity_id','group_id'],'f_18',10)]:
  for i,j in kf.split(a):
   z=a.iloc[i].groupby(keys).target.agg(['sum','count']);mu=a.iloc[i].target.mean();z[c]=(z['sum']+s*mu)/(z['count']+s)
   a.loc[a.index[j],c]=a.iloc[j][keys].merge(z[[c]],on=keys,how='left')[c].fillna(mu).to_numpy()
  z=a.groupby(keys).target.agg(['sum','count']);mu=a.target.mean();z[c]=(z['sum']+s*mu)/(z['count']+s)
  b[c]=b[keys].merge(z[[c]],on=keys,how='left')[c].fillna(mu).to_numpy()
 return a,b

def score(b,pr,a):
 ids=np.array_split(np.arange(len(b)),3);cold=(~b.entity_id.isin(a.entity_id)|~b.group_id.isin(a.group_id)).to_numpy()
 s=[roc_auc_score(b.target.iloc[ii],pr[ii]) for ii in ids]+[roc_auc_score(b.target[cold],pr[cold])]
 return np.round(s,5),round(.5*np.mean(s[:3])+.25*s[3]+.25*min(s),5)

if __name__=='__main__':
 n=int(len(x)*.65);a=x.iloc[:n].copy();b=x.iloc[n:].copy()
 rng=np.random.default_rng(123);es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False)
 a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)].reset_index(drop=True);b=b.reset_index(drop=True)
 a,b=encode(a,b)
 for drop in [[],[17],[16,20],[16,17,20],[11,18,22],[11,18,22,17],[11,18,22,16,17,20]]:
  cols=[c for c in a if c not in ['row_id','target','entity_id','group_id']+['f_%02d'%i for i in drop]]
  m=HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=15,learning_rate=.05,l2_regularization=15,random_state=42)
  m.fit(a[cols],a.target);pr=m.predict_proba(b[cols])[:,1]
  print('DROP',drop,'SCORE',score(b,pr,a),flush=True)
