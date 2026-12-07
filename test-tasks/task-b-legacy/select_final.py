from experiments import *
from catboost_experiments import catpredict

def model_predict(a,b,name):
 if name.startswith('cat_'):
  kind,depth=name[4:].rsplit('_',1)
  return catpredict(a,b,kind,int(depth))
 kind=name.removeprefix('hist_')
 fa,fb=features(a,b,'base' if kind=='weighted' else kind)
 w=None if kind!='weighted' else np.exp2((a.event_time-a.event_time.max())/(60*86400))
 m=HistGradientBoostingClassifier(max_iter=300,max_leaf_nodes=7,learning_rate=.04,l2_regularization=10,early_stopping=False,random_state=42)
 m.fit(fa,a.target,sample_weight=w)
 return m.predict_proba(fb)[:,1]

if __name__=='__main__':
 x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
 data={};frames={}
 for day,seed in [(90,42),(120,2026)]:
  a,b=split(x,day,seed);frames[day]=(a,b);data[day]=dict(np.load(ROOT/f'predictions_{day}.npz'))
  assert np.array_equal(data[day]['row_id'],b.row_id)
  # Previous experiment arrays use concise names for HistGradientBoosting.
  for key in list(data[day]):
   if key not in ['row_id','target'] and not key.startswith('cat_'):data[day]['hist_'+key]=data[day][key]
  for depth in [4,5]:data[day][f'cat_numeric_{depth}']=np.load(ROOT/f'numeric_{day}_{depth}.npy')
 names=['hist_base','hist_history','hist_no16','hist_no20','hist_weighted','cat_base_5','cat_base_7','cat_ids_5','cat_history_5','cat_encoding_5','cat_weighted_5','cat_numeric_4','cat_numeric_5']
 candidates=[{n:1.} for n in names]
 for pair in [('hist_base','hist_history'),('hist_base','hist_no16'),('hist_base','hist_no20'),('hist_base','cat_base_5'),('hist_base','cat_numeric_4'),('hist_base','cat_numeric_5'),('hist_history','cat_history_5')]:
  candidates.append({n:.5 for n in pair})
 candidates.append({n:1/3 for n in ['hist_base','hist_history','hist_no20']})
 reports=[]
 for weights in candidates:
  results=[]
  for day in [90,120]:
   a,b=frames[day];pr=sum(w*data[day][n] for n,w in weights.items());results.append(metrics(a,b,pr))
  r=[r['R'] for r in results];reports.append({'weights':weights,'folds':results,'utility':.5*np.mean(r)+.5*min(r)})
 reports.sort(key=lambda r:r['utility'],reverse=True)
 (ROOT/'selection_results.json').write_text(json.dumps(reports,indent=2))
 best=reports[0];(ROOT/'final_config.json').write_text(json.dumps(best,indent=2))
 print('SELECTED',json.dumps(best),flush=True)
 # Untouched later-period check, after freezing model selection.
 a,b=split(x,150,777)
 pr=sum(w*model_predict(a,b,n) for n,w in best['weights'].items())
 holdout=metrics(a,b,pr)
 baseline=model_predict(a,b,'hist_base');holdout['baseline']=metrics(a,b,baseline)
 (ROOT/'holdout_results.json').write_text(json.dumps(holdout,indent=2))
 print('HOLDOUT',json.dumps(holdout),flush=True)
