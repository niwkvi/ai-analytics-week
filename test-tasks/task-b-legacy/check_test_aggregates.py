from experiments import *
x=pd.read_csv(ROOT/'train.csv');t=pd.read_csv(ROOT/'test.csv');x['is_test']=False;t['is_test']=True
z=pd.concat([x,t],ignore_index=True).sort_values('event_time').reset_index(drop=True)
for key,col,alpha,beta in [('entity_id','f_15',1,40),('group_id','f_13',2,80)]:
 residual=[];rhs=[];unknownn=[]
 for _,g in z.groupby(key,sort=False):
  ts=g.event_time.to_numpy();ist=g.is_test.to_numpy();yy=g.target.fillna(0).to_numpy();cs=np.r_[0,yy.cumsum()];ct=np.r_[0,ist.cumsum()]
  l=np.searchsorted(ts,ts-30*86400,side='left');r=np.searchsorted(ts,ts-2*86400,side='right');raw=g[col].to_numpy()*(r-l+beta)-alpha
  residual.extend(abs(raw[ist]-np.round(raw[ist])));rhs.extend((np.round(raw)-(cs[r]-cs[l]))[ist]);unknownn.extend((ct[r]-ct[l])[ist])
 residual=np.array(residual);rhs=np.array(rhs);unknownn=np.array(unknownn)
 print(key,'integral',np.mean(residual<1e-8),'max_error',residual.max(),'valid bounds',np.mean((rhs>=0)&(rhs<=unknownn)),'positive_constraints',np.sum(rhs>0),'zero_constraints',np.sum(rhs==0),flush=True)
