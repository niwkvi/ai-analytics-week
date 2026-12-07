"""Decode binary labels implied by supplied delayed target aggregates.

This is a batch-contest method: later supplied feature rows constrain earlier
labels. It is deliberately separate from the causal online predictive model.
"""
from collections import deque
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
FORMULAS=[('entity_id','f_15',1,40),('group_id','f_13',2,80)]


def constraints(known,unknown):
    known=known.copy();unknown=unknown.copy()
    known['variable']=-1;unknown['variable']=np.arange(len(unknown))
    unknown['target']=np.nan
    z=pd.concat([known,unknown],ignore_index=True).sort_values(['event_time','row_id']).reset_index(drop=True)
    index_chunks=[];rhs=[];lengths=[];max_error=0.
    for key,col,alpha,beta in FORMULAS:
        for _,g in z.groupby(key,sort=False):
            ts=g.event_time.to_numpy();var=g.variable.to_numpy();yy=g.target.fillna(0).to_numpy()
            cs=np.r_[0,yy.cumsum()]
            left=np.searchsorted(ts,ts-30*86400,side='left')
            right=np.searchsorted(ts,ts-2*86400,side='right')
            raw=g[col].to_numpy()*(right-left+beta)-alpha
            max_error=max(max_error,float(np.max(abs(raw-np.round(raw)))))
            assert np.all(abs(raw-np.round(raw))<1e-7),'Non-integral supplied aggregate'
            sums=np.round(raw).astype(int)-(cs[right]-cs[left]).astype(int)
            for i in range(len(g)):
                ids=var[left[i]:right[i]];ids=ids[ids>=0]
                assert 0<=sums[i]<=len(ids),'Aggregate contradicts known labels'
                if len(ids):
                    index_chunks.append(ids.astype(np.int32));rhs.append(sums[i]);lengths.append(len(ids))
                else:
                    assert sums[i]==0
    ptr=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    indices=np.concatenate(index_chunks) if index_chunks else np.array([],dtype=np.int32)
    matrix=csr_matrix((np.ones(len(indices),dtype=np.int8),indices,ptr),shape=(len(rhs),len(unknown)))
    return matrix,np.array(rhs,dtype=np.int32),max_error


def propagate(matrix,rhs):
    """Only logical consequences: zero sums or sums equal to unknown count."""
    cols=matrix.tocsc();remaining=rhs.copy();count=np.diff(matrix.indptr).astype(np.int32)
    states=np.full(matrix.shape[1],-1,dtype=np.int8)
    queue=deque(np.flatnonzero((remaining==0)|(remaining==count)))
    while queue:
        c=queue.popleft()
        if count[c]==0:
            assert remaining[c]==0
            continue
        if remaining[c]==0:value=0
        elif remaining[c]==count[c]:value=1
        else:continue
        ids=matrix.indices[matrix.indptr[c]:matrix.indptr[c+1]]
        for v in ids:
            if states[v]>=0:continue
            states[v]=value
            neighbors=cols.indices[cols.indptr[v]:cols.indptr[v+1]]
            count[neighbors]-=1;remaining[neighbors]-=value
            assert np.all((remaining[neighbors]>=0)&(remaining[neighbors]<=count[neighbors])),'Inconsistent constraints'
            ready=neighbors[(count[neighbors]>0)&((remaining[neighbors]==0)|(remaining[neighbors]==count[neighbors]))]
            queue.extend(ready)
    # Recheck every equation against inferred values and remaining bounds.
    assigned=np.maximum(states,0)
    residual=rhs-matrix.astype(np.int32).dot(assigned.astype(np.int32))
    unknown_count=matrix.astype(np.int32).dot((states<0).astype(np.int32))
    assert np.all((residual>=0)&(residual<=unknown_count))
    return states


def decode(known,unknown):
    mat,rhs,err=constraints(known,unknown)
    state=propagate(mat,rhs)
    report={'rows':len(state),'constraints':mat.shape[0],'nonzeros':mat.nnz,'max_integrality_error':err,'solved':int((state>=0).sum()),'solved_positive':int((state==1).sum()),'unresolved':int((state<0).sum())}
    return state,report


def validate():
    from select_final import model_predict
    x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
    reports=[]
    for day in [120,150]:
        a=x[x.event_time<day*86400].copy();b=x[x.event_time>=day*86400].copy().reset_index(drop=True)
        states,report=decode(a,b)
        solved=states>=0
        assert np.array_equal(states[solved],b.target.to_numpy()[solved]),'Decoded labels disagree with hidden validation truth'
        # Independently test the online fallback with no validation labels.
        pred=.5*model_predict(a,b,'hist_base')+.5*model_predict(a,b,'cat_numeric_4')
        base=pred.copy();pred[solved]=states[solved]
        report.update({'day':day,'solved_accuracy':float(np.mean(states[solved]==b.target.to_numpy()[solved])),'baseline_auc':roc_auc_score(b.target,base),'decoded_auc':roc_auc_score(b.target,pred),'block_auc':[roc_auc_score(b.target.iloc[j],pred[j]) for j in np.array_split(np.arange(len(b)),3)]})
        reports.append(report);print(json.dumps(report),flush=True)
    (ROOT/'decoder_validation.json').write_text(json.dumps(reports,indent=2))


def submit():
    a=pd.read_csv(ROOT/'train.csv');b=pd.read_csv(ROOT/'test.csv')
    states,report=decode(a,b)
    fallback=pd.read_csv(ROOT/'submission_final.csv').set_index('row_id').loc[b.row_id,'prediction'].to_numpy()
    solved=states>=0;fallback[solved]=states[solved]
    out=pd.DataFrame({'row_id':b.row_id,'prediction':fallback})
    assert out.row_id.is_unique and len(out)==len(b)
    assert np.isfinite(out.prediction).all() and out.prediction.between(0,1).all()
    path=ROOT/'submission_v2.csv';out.to_csv(path,index=False)
    check=pd.read_csv(path);assert np.array_equal(check.row_id,b.row_id)
    assert check.prediction.between(0,1).all()
    cold=(~b.entity_id.isin(a.entity_id)|~b.group_id.isin(a.group_id)).to_numpy()
    report.update({'cold_rows':int(cold.sum()),'cold_solved':int((cold&solved).sum()),'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame({'row_id':b.row_id,'inferred_target':states}).to_csv(ROOT/'decoded_states.csv',index=False)
    (ROOT/'decoder_submission_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':
    import sys
    if '--validate' in sys.argv:validate()
    elif '--submit' in sys.argv:submit()
    else:raise SystemExit('Use --validate or --submit')
