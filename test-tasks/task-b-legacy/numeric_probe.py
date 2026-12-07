from catboost_experiments import *
x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
for day,seed in [(90,42),(120,2026)]:
 a,b=split(x,day,seed)
 for depth in [4,5]:
  pr=catpredict(a,b,'numeric',depth=depth)
  np.save(ROOT/f'numeric_{day}_{depth}.npy',pr)
  print(json.dumps({'day':day,'model':f'cat_numeric_{depth}',**metrics(a,b,pr)}),flush=True)
