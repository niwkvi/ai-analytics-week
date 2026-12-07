from validate import *
n=int(len(x)*.70);a=x.iloc[:n].copy();b=x.iloc[n:].copy();rng=np.random.default_rng(123);es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False);a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)].reset_index(drop=True);b=b.reset_index(drop=True)
for d in [a,b]:
 for c in ['cat_00','cat_01','cat_02','cat_03','cat_04']:d[c]=d[c].astype('category')
 for c,cc in [('cat_00','cat_01'),('cat_02','cat_03'),('cat_00','cat_02'),('cat_01','cat_03')]:
  d[c+'_'+cc]=(d[c].astype(int)*16+d[cc].astype(int)).astype('category')
cols=[c for c in a if c not in ['row_id','target','entity_id','group_id','f_11','f_18','f_22']]
preds=[]
for leaf,l2,it in [(7,10,300),(15,20,300),(31,30,400),(15,10,600)]:
 m=HistGradientBoostingClassifier(max_iter=it,max_leaf_nodes=leaf,learning_rate=.04,l2_regularization=l2,random_state=42,categorical_features='from_dtype',early_stopping=False)
 m.fit(a[cols],a.target);pr=m.predict_proba(b[cols])[:,1];preds.append(pr)
 print(leaf,l2,it,score(b,pr,a),flush=True)
print('blend',score(b,np.mean(preds,axis=0),a),flush=True)
