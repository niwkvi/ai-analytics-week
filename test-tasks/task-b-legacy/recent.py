from validate import *
n=int(len(x)*.70);aa=x.iloc[:n].copy();b=x.iloc[n:].copy();rng=np.random.default_rng(123);es=rng.choice(aa.entity_id.unique(),260,False);gs=rng.choice(aa.group_id.unique(),26,False)
aa=aa[~aa.entity_id.isin(es)&~aa.group_id.isin(gs)].reset_index(drop=True);b=b.reset_index(drop=True)
preds=[]
for start in [0,.2,.4]:
 a=aa.iloc[int(len(aa)*start):].copy()
 for feat in [0,1,2]:
  cols=[c for c in a if c not in ['row_id','target','entity_id','group_id','f_11','f_18','f_22']]
  if feat==1:cols=[c for c in cols if c not in ['event_time','f_05','f_21']]
  if feat==2:cols=['f_20','f_17','f_19','f_16','f_00','f_14','cat_00','cat_01','f_13','f_15']
  m=HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=7,learning_rate=.04,l2_regularization=10,random_state=42,early_stopping=False)
  m.fit(a[cols],a.target);pr=m.predict_proba(b[cols])[:,1];preds.append(pr)
  print(start,feat,score(b,pr,aa),flush=True)
print('blend',score(b,np.mean(preds,axis=0),aa),flush=True)
