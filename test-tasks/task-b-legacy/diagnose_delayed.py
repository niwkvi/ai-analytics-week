from experiments import *
x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
for key,col,alpha,beta in [('entity_id','f_15',1,40),('group_id','f_13',2,80)]:
 best=[]
 for lag in [1,2,3,7]:
  for window in [7,14,28,30,32,60,90,180,1000]:
   val=np.zeros(len(x))
   for _,g in x.groupby(key,sort=False):
    ts=g.event_time.to_numpy();cs=np.r_[0,g.target.cumsum().to_numpy()];r=np.searchsorted(ts,ts-lag*86400,side='right');l=np.searchsorted(ts,ts-window*86400,side='left')
    v=(cs[r]-cs[l]+alpha)/(r-l+beta);val[g.index]=v
   e=abs(val-x[col].to_numpy());best.append((float(np.mean(e<1e-9)),float(e.mean()),lag,window))
 print(key,sorted(best,reverse=True)[:5],flush=True)
