"""Leakage-safe feature ablations and rolling temporal evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
LEAK=['f_11','f_18','f_22']
DROP=['target','row_id','entity_id','group_id']+LEAK

def history(a,b):
    z=pd.concat([a,b],ignore_index=True).sort_values('event_time',kind='stable')
    result=pd.DataFrame(index=z.index)
    for key in ['entity_id','group_id']:
        gb=z.groupby(key,sort=False)
        # Previous observations only; all observations at the current timestamp excluded.
        stats=z.groupby([key,'event_time'],sort=True).agg(n=('row_id','size'),amount=('f_00','sum'),square=('f_00',lambda s:(s*s).sum())).reset_index()
        gs=stats.groupby(key,sort=False)
        for col in ['n','amount','square']:
            stats[col+'_past']=gs[col].cumsum()-stats[col]
        stats['previous_time']=gs.event_time.shift()
        mapped=z[[key,'event_time']].merge(stats,on=[key,'event_time'],how='left',sort=False)
        count=mapped.n_past.to_numpy();amount=mapped.amount_past.to_numpy()
        mean=amount/np.maximum(count,1)
        result[key+'_count']=count
        result[key+'_gap']=(z.event_time.to_numpy()-mapped.previous_time.to_numpy())/86400
        result[key+'_mean']=np.where(count>0,mean,np.nan)
        result[key+'_std']=np.where(count>1,np.sqrt(np.maximum(mapped.square_past.to_numpy()/np.maximum(count,1)-mean**2,0)),np.nan)
        result[key+'_amount_ratio']=z.f_00.to_numpy()/(mean+1)
        # Label-free trailing event counts. Simultaneous events are excluded.
        for days in [7,30]:
            counts=pd.Series(index=z.index,dtype=float)
            for _,g in gb:
                times=g.event_time.to_numpy()
                counts.loc[g.index]=np.searchsorted(times,times,side='left')-np.searchsorted(times,times-days*86400,side='left')
            result[key+f'_count_{days}d']=counts
    return result.loc[:len(a)-1].reset_index(drop=True),result.loc[len(a):].reset_index(drop=True)

def encoding(a,b):
    # Prior fitted on the training period only; validation targets never enter features.
    prior=a.target.mean(); aa=pd.DataFrame(index=a.index);bb=pd.DataFrame(index=b.index)
    for keys,name,s in [(['entity_id'],'entity',20),(['group_id'],'group',50),(['entity_id','group_id'],'pair',10)]:
        stats=a.groupby(keys+['event_time'],sort=True).target.agg(['sum','count']).reset_index()
        gs=stats.groupby(keys,sort=False)
        stats['s']=gs['sum'].cumsum()-stats['sum'];stats['n']=gs['count'].cumsum()-stats['count']
        ma=a[keys+['event_time']].merge(stats,on=keys+['event_time'],how='left',sort=False)
        aa[name+'_te']=(ma.s.to_numpy()+s*prior)/(ma.n.to_numpy()+s)
        aa[name+'_te_count']=ma.n.to_numpy()
        agg=a.groupby(keys).target.agg(['sum','count'])
        mb=b[keys].merge(agg,on=keys,how='left',sort=False).fillna(0)
        bb[name+'_te']=(mb['sum'].to_numpy()+s*prior)/(mb['count'].to_numpy()+s)
        bb[name+'_te_count']=mb['count'].to_numpy()
    return aa,bb

def features(a,b,kind):
    aa=a[[c for c in a if c not in DROP]].copy().reset_index(drop=True)
    bb=b[aa.columns].copy().reset_index(drop=True)
    if kind in ['history','both']:
        ha,hb=history(a,b);aa=pd.concat([aa,ha],axis=1);bb=pd.concat([bb,hb],axis=1)
    if kind in ['encoding','both']:
        ha,hb=encoding(a,b);aa=pd.concat([aa,ha.reset_index(drop=True)],axis=1);bb=pd.concat([bb,hb.reset_index(drop=True)],axis=1)
    remove={'no16':['f_16'],'no17':['f_17'],'no20':['f_20'],'no16_20':['f_16','f_20']}.get(kind,[])
    return aa.drop(columns=remove),bb.drop(columns=remove)

def metrics(a,b,p):
    cold=(~b.entity_id.isin(a.entity_id)|~b.group_id.isin(a.group_id)).to_numpy()
    ids=np.array_split(np.arange(len(b)),3)
    auc=[roc_auc_score(b.target.iloc[i],p[i]) for i in ids]+[roc_auc_score(b.target[cold],p[cold])]
    return {'A':auc,'R':.5*np.mean(auc[:3])+.25*auc[3]+.25*min(auc),'cold_n':int(cold.sum()),'cold_positive':int(b.target[cold].sum())}

def split(x,day,seed):
    a=x[x.event_time<day*86400].copy();b=x[(x.event_time>=day*86400)&(x.event_time<(day+60)*86400)].copy()
    rng=np.random.default_rng(seed);es=rng.choice(a.entity_id.unique(),260,False);gs=rng.choice(a.group_id.unique(),26,False)
    a=a[~a.entity_id.isin(es)&~a.group_id.isin(gs)]
    return a.reset_index(drop=True),b.reset_index(drop=True)

def run():
    x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
    reports=[];saved={}
    for day,seed in [(90,42),(120,2026)]:
        a,b=split(x,day,seed);fold={}
        for kind in ['base','history','encoding','both','no16','no17','no20','no16_20','weighted']:
            fa,fb=features(a,b,'base' if kind=='weighted' else kind)
            w=None if kind!='weighted' else np.exp2((a.event_time-a.event_time.max())/(60*86400))
            m=HistGradientBoostingClassifier(max_iter=300,max_leaf_nodes=7,learning_rate=.04,l2_regularization=10,early_stopping=False,random_state=42)
            m.fit(fa,a.target,sample_weight=w);pr=m.predict_proba(fb)[:,1];fold[kind]=pr
            report={'day':day,'model':'hist_'+kind,**metrics(a,b,pr)};reports.append(report);print(json.dumps(report),flush=True)
        saved[str(day)]={'row_id':b.row_id.to_numpy(),'target':b.target.to_numpy(),**fold}
        np.savez_compressed(ROOT/f'predictions_{day}.npz',**saved[str(day)])
        (ROOT/'experiment_results.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':run()
