from readout import *
from geometry_kernels import face,segment
@njit
def exhaust(v,L):
 b=2-2*v
 best=b.min()
 for j in range(len(v)):
  for k in range(j):
   best=min(best,segment(b[j],b[k],L[j,k])[0])
   for h in range(k):best=min(best,face(b,L,j,k,h))
 return best
def run(bank):
 z=np.load(bank);x=z['x'];q=z['q'];r=pd.read_csv(D/'roster-2023.csv.gz');f=pd.read_csv(D/'bge-predictions.csv.gz',dtype={'id':str});e=pd.read_csv(D/'exact-subset.csv.gz',dtype={'id':str});ids=pd.Index(f.id).get_indexer(e.id);assert min(ids)>=0
 labs,ci=np.unique(r.gold,return_inverse=True);off=np.r_[0,np.cumsum(np.bincount(ci))];out=[]
 for a,b in zip(off,off[1:]):
  v=x[a:b];L=np.maximum(0,2-2*v@v.T);np.fill_diagonal(L,0.)
  out.append([exhaust(u,L) for u in q[ids]@v.T])
 exact=np.array(out).T;g=np.load(D/'support-trace.npz')['scores'][ids,:,3];w=exact.argmin(1);idx=np.arange(len(ids));margin=np.partition(exact,1)[:,1]-exact[idx,w];err=g[idx,w]-exact[idx,w];agree=w==g.argmin(1)
 assert np.min(g-exact)>-1e-12, np.min(g-exact)
 assert np.array_equal(labs[w],e.Exact) and np.array_equal(labs[g.argmin(1)],e.G1)
 e.assign(margin=margin,winning_excess=err,margin_holds=margin-err>1e-10,agree=agree).to_csv(D/'exact-geometry.csv.gz',index=False)
 print('n, sufficient, other agree, disagreement',len(ids),sum(margin-err>1e-10),sum((margin-err<=1e-10)&agree),sum(~agree),'median/p95 error, median margin',np.quantile(err,[.5,.95]),np.median(margin))
if __name__=='__main__':
 import sys
 run(sys.argv[1])
