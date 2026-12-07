from experiments import *
x=pd.read_csv(ROOT/'train.csv').sort_values('event_time').reset_index(drop=True)
z=x.copy();g=z.groupby('entity_id',sort=False)
for n in [1,3,5,10,20]:
 past=g.f_00.transform(lambda s:s.shift().rolling(n,min_periods=1).mean())
 future=g.f_00.transform(lambda s:s.iloc[::-1].shift().rolling(n,min_periods=1).mean().iloc[::-1])
 print(n,'past f19',past.corr(z.f_19),'future f16',future.corr(z.f_16),'mean past',past.mean(),flush=True)
for n in [3,5,10,20]:
 std=g.f_00.transform(lambda s:s.shift().rolling(n,min_periods=2).std())
 print('std',n,std.corr(z.f_14),flush=True)
