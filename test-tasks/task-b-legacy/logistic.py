from validate import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.pipeline import make_pipeline
x['block']=pd.qcut(x.event_time,6,labels=False)
print(x.groupby(['block','target']).f_17.mean().unstack(),flush=True)
n=int(len(x)*.7);a=x.iloc[:n].copy();b=x.iloc[n:].copy();rng=np.random.default_rng(123);es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False);a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)].reset_index(drop=True);b=b.reset_index(drop=True)
for mode in range(4):
 def prep(d):
  z=pd.DataFrame(index=d.index)
  for c in ['f_00','f_01','f_03','f_04','f_06','f_07','f_08','f_09','f_10','f_12','f_14','f_16','f_19','f_20']:
   z[c]=np.log1p(d[c])
  z['f_17']=d.f_17
  for c in ['f_00','f_16','f_14']:
   z[c+'_ratio']=np.log((d[c]+1)/(d.f_19+1))
  for c in ['cat_00','cat_01','cat_02','cat_03','cat_04']:z[c]=d[c]
  if mode==0:z=z[['f_20','f_17']]
  if mode==1:z=z[['f_20','f_17','f_16_ratio','f_00_ratio']]
  if mode==3:z=z.drop(columns=['f_16','f_16_ratio','f_20','f_17'])
  return z
 for knots in [3,6,10]:
  m=make_pipeline(SplineTransformer(n_knots=knots,degree=3),StandardScaler(),LogisticRegression(C=.1,max_iter=500))
  m.fit(prep(a),a.target);pr=m.predict_proba(prep(b))[:,1];print(mode,knots,score(b,pr,a),flush=True)
