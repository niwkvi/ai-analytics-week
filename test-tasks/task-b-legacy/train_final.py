"""Fit the frozen configuration and validate the final submission contract."""
from select_final import *
import hashlib

if __name__=='__main__':
 x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
 original=pd.read_csv(ROOT/'test.csv')
 t=original.sort_values('event_time',kind='stable').reset_index(drop=True)
 assert x.event_time.max()<t.event_time.min()
 config=json.loads((ROOT/'final_config.json').read_text());pr=np.zeros(len(t))
 for name,weight in config['weights'].items():
  print('Training',name,flush=True);pr+=weight*model_predict(x,t,name)
 out=pd.DataFrame({'row_id':t.row_id,'prediction':pr})
 out=original[['row_id']].merge(out,on='row_id',how='left',validate='one_to_one')
 assert list(out.columns)==['row_id','prediction']
 assert len(out)==len(original) and out.row_id.is_unique
 assert np.array_equal(out.row_id.to_numpy(),original.row_id.to_numpy())
 assert np.isfinite(out.prediction).all() and out.prediction.between(0,1).all()
 path=ROOT/'submission_final.csv';out.to_csv(path,index=False)
 check=pd.read_csv(path)
 assert np.array_equal(check.row_id,original.row_id)
 assert np.isfinite(check.prediction).all() and check.prediction.between(0,1).all()
 report={'file':path.name,'rows':len(out),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'prediction_min':float(out.prediction.min()),'prediction_max':float(out.prediction.max()),'weights':config['weights']}
 (ROOT/'submission_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
