import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from pathlib import Path
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'train.csv').sort_values('event_time').reset_index(drop=True)
t=pd.read_csv(p/'test.csv')
# Evaluate models on later third, scoring temporal and cold-start slices.
n=int(len(x)*.65);a=x.iloc[:n].copy();b=x.iloc[n:].copy();cold=(~b.entity_id.isin(a.entity_id)|~b.group_id.isin(a.group_id)).to_numpy()
def score(y,pr):
 ids=np.array_split(np.arange(len(y)),3);s=[roc_auc_score(y.iloc[ii],pr[ii]) for ii in ids]+[roc_auc_score(y[cold],pr[cold])];return s,.5*np.mean(s[:3])+.25*s[3]+.25*min(s)
for drop in [[],[18],[11,18,22],[11,16,17,18,20,22],[11,16,17,18,20,22,13,15]]:
 cols=[c for c in x if c not in ['row_id','target']+['f_%02d'%i for i in drop]]
 m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,learning_rate=.06,l2_regularization=20,random_state=42)
 m.fit(a[cols],a.target);pr=m.predict_proba(b[cols])[:,1]
 print('DROP',drop,'SCORE',score(b.target.reset_index(drop=True),pr),flush=True)
