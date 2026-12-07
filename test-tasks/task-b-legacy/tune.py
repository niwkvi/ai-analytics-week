from validate import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.pipeline import make_pipeline

def engineered(z):
 z=z.copy()
 for c in ['f_00','f_14','f_16','f_19']:
  for d in ['f_14','f_19','f_09']:
   if c!=d:z[c+'_div_'+d]=z[c]/(z[d]+1)
 z['age_diff']=z.f_05-z.f_21
 return z
x=engineered(x)
n=int(len(x)*.70);a=x.iloc[:n].copy();b=x.iloc[n:].copy()
rng=np.random.default_rng(123);es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False)
a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)].reset_index(drop=True);b=b.reset_index(drop=True)
a,b=encode(a,b)
for enc in [False,True]:
 cols=[c for c in a if c not in ['row_id','target','entity_id','group_id']+([] if enc else ['f_11','f_18','f_22'])]
 for leaf,l2,it in [(7,10,300),(15,20,300),(31,30,300),(7,30,500),(15,50,500)]:
  m=HistGradientBoostingClassifier(max_iter=it,max_leaf_nodes=leaf,learning_rate=.04,l2_regularization=l2,random_state=42,early_stopping=False)
  m.fit(a[cols],a.target);pr=m.predict_proba(b[cols])[:,1]
  print(enc,leaf,l2,it,score(b,pr,a),flush=True)
