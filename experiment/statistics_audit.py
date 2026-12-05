from readout import D,methods
import numpy as np,pandas as pd
from statistics import NormalDist
read=lambda p:pd.read_csv(p,dtype={'id':str},keep_default_na=False)
reg=read(D/'roster-2023.csv.gz');test=read(D/'roster-2024.csv.gz');ix=np.arange(len(test))
prior=read(D/'original-predictions.csv.gz');overlap=read(D/'overlap.csv.gz');tr=reg.gold.value_counts();registered=test.gold.isin(tr.index)
summary=[];contrasts=[];weekly=[];strata=[]
for model in ['bge','mpnet']:
 f=read(D/(model+'-predictions.csv.gz'))
 assert f.id.equals(test.id) and f.gold.equals(test.gold) and f.week.equals(test.week)
 if model=='bge':
  for m in ['G1','Edge','Near3','W11']:assert np.array_equal(f[m],prior[m])
 truth={m:f[m].eq(f.gold).astype(int) for m in f.columns[3:]}
 if model=='bge':
  for m in ['Normalized','AngularFit']:truth[m]=prior[m].eq(f.gold).astype(int)
 for m,h in truth.items():summary.append([model,m,len(h),h.sum(),100*h.mean(),100*h.groupby(f.gold).mean().mean(),100*h[registered].groupby(f.gold[registered]).mean().mean()])
 for name,delta in [('H1',truth['G1']-truth['Near3']),('H2',truth['G1']-truth['Edge']),('selection_edges',truth['Edge']-truth['NearEdge']),('fill_nearest',truth['Near3']-truth['NearEdge']),('interaction',truth['G1']-truth['Edge']-truth['Near3']+truth['NearEdge']),('W11',truth['G1']-truth['W11'])]+([(m,truth['G1']-truth[m]) for m in ['Normalized','AngularFit']] if model=='bge' else []):
  g=delta.groupby(f.week).agg(['size','sum']);weekly.extend([[model,name,w,*r] for w,r in g.iterrows()])
  n=g['size'].to_numpy();s=g['sum'].to_numpy();N=len(n)
  rng=np.random.default_rng(20261204);u=rng.multinomial(N,np.ones(N)/N,10000);ci=lambda x:np.percentile(x,[2.5,97.5]).tolist()
  base=ci(100*(u@s)/(u@n));extra=[]
  for k in [2,4]:
   starts=rng.integers(0,N,(10000,(N+k-1)//k));draw=((starts[:,:,None]+np.arange(k))%N).reshape(10000,-1)[:,:N];extra+=ci(100*s[draw].sum(1)/n[draw].sum(1))
  leave=100*(s.sum()-s)/(n.sum()-n)
  nt=pd.crosstab(f.week,f.gold);dy=pd.crosstab(f.week,f.gold,values=delta,aggfunc='sum').fillna(0)
  weights=rng.exponential(1,(10000,N));macro=ci(100*((weights@dy)/(weights@nt)).mean(axis=1));md=100*delta.groupby(f.gold).mean().mean()
  contrasts.append([model,name,delta.gt(0).sum(),delta.lt(0).sum(),100*delta.mean(),*base,*extra,leave.min(),leave.max(),md,*macro])
  if model=='bge' and name in ['H1','H2','W11']:
   flags={'field':np.where(test.initial.eq(''),'missing',np.where(test.initial.eq(test.gold),'equal','different')) if 'initial' in test else test.field_status,'registration':pd.cut(test.gold.map(tr).fillna(0),[-1,0,10,50,96]),'frequency':pd.cut(test.gold.map(test.gold.value_counts()),[0,10,50,np.inf]),'overlap':np.where(overlap.jaccard>=.8,'near','other')}
   for var,vec in flags.items():
    for cat,sub in delta.groupby(vec,observed=True):strata.append([name,var,str(cat),len(sub),(sub>0).sum(),(sub<0).sum(),100*sub.mean()])
pd.DataFrame(summary,columns='model method n correct accuracy macro registered_macro'.split()).to_csv(D/'anchors.csv',index=False)
ct=pd.DataFrame(contrasts,columns='model contrast fix harm delta lo hi block2lo block2hi block4lo block4hi leave_min leave_max macro macrolo macrohi'.split());ct.to_csv(D/'contrasts.csv',index=False)
pd.DataFrame(weekly,columns=['model','contrast','week','n','sum']).to_csv(D/'weekly.csv',index=False)
pd.DataFrame(strata,columns=['contrast','variable','group','n','fix','harm','delta']).to_csv(D/'strata.csv',index=False)
v=read(D/'timing.csv.gz');f=read(D/'bge-predictions.csv.gz').set_index('id');g=v.groupby(['id','method']).ms.median().unstack();old=read(D/'original-timings.csv.gz').drop_duplicates(['method','id']).pivot(index='id',columns='method',values='pred')
sub=v.drop_duplicates(['id','method']).pivot(index='id',columns='method',values='pred')
assert (old==sub.loc[old.index,old.columns]).all().all()
ids=f.loc[sub.index]
rows=[];rng=np.random.default_rng(20261204);draw=rng.integers(0,len(g),(10000,len(g)));base=np.quantile(g.G1.to_numpy()[draw],.95,axis=1)
for m in sub:
 if m in f:assert (sub[m]==ids[m]).all()
 t=np.quantile(g[m].to_numpy()[draw],.95,axis=1)/base;h=sub[m].eq(ids.gold)
 rows.append([m,h.sum(),100*h.groupby(ids.gold).mean().mean(),sub[m].eq(sub.Exact).sum(),g[m].median(),g[m].quantile(.95),*np.percentile(t,[2.5,97.5]),v[v.method==m].matrix_bytes.max()/2**20])
pd.DataFrame(rows,columns='method hits macro agree_exact p50 p95 rlo rhi MiB'.split()).to_csv(D/'cost.csv',index=False)
sub.assign(gold=ids.gold,week=ids.week).to_csv(D/'exact-subset.csv.gz')
print(ct.round(3).to_string(index=False))

