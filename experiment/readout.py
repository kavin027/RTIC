"""Reconstruct every Cambridge decision from frozen vectors and ordered roster IDs."""
from pathlib import Path
import os,time,argparse
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
threadpool_limits(1)
D=Path(__file__).resolve().parent
methods=['NearEdge','Near3','Edge','G1','Point','FW2','FW3','FW4']
@njit
def proj(v,g,ids):
 a=v[ids];h=g[ids][:,ids];wt=np.array([1.,0.,0.]);best=2-2*a[0]
 for i,j in ((0,1),(0,2),(1,2)):
  l=max(0.,2-2*h[i,j]);t=min(1.,max(0.,(2*(a[j]-a[i])+l)/(2*l))) if l>1e-15 else 0.
  val=(1-t)*(2-2*a[i])+t*(2-2*a[j])-t*(1-t)*l
  if val<best:best=val;wt[:]=0;wt[i]=1-t;wt[j]=t
 edge=best;we=wt.copy()
 l=2-2*h[0,1];m=2-2*h[0,2];p=(l+m-2+2*h[1,2])*.5;det=l*m-p*p
 if det>1e-14:
  b=a[1]-a[0]+l*.5;c=a[2]-a[0]+m*.5
  t=(m*b-p*c)/det;r=(l*c-p*b)/det
  if t>=0 and r>=0 and t+r<=1:
   val=2-2*a[0]-t*b-r*c
   if val<best:best=val;wt=np.array([1-t-r,t,r])
 return edge,best,we,wt,det
@njit
def group(v,g,mode=-1):
 n=len(v);idx=np.argsort(-v,kind='mergesort');i=idx[0];near=np.array([i,idx[min(n-1,1)],idx[min(n-1,2)]])
 s=np.zeros(8);meta=np.zeros((2,18))
 if mode in (-1,0,1):
  e,b,we,wt,det=proj(v,g,near);s[0]=e;s[1]=b
  meta[0,0:3]=near;meta[0,3:6]=we;meta[0,6:9]=wt;meta[0,9]=min(3,n);meta[0,10]=det
 if mode in (-1,2,3):
  j=i;best=0.
  for z in range(n):
   h=v[z]-v[i]+1-g[i,z]
   if z!=i and h>best:best=h;j=z
  l=max(0.,2-2*g[i,j]);t=min(1.,max(0.,(2*(v[j]-v[i])+l)/(2*l))) if l>1e-15 else 0.
  vr=(1-t)*v[i]+t*v[j];rr=1-2*t*(1-t)*(1-g[i,j]);k=j;best=0.
  for z in range(n):
   h=v[z]-(1-t)*g[i,z]-t*g[j,z]+rr-vr
   if z!=i and z!=j and h>best:k=z;best=h
  ids=np.array([i,j,k]);e,b,we,wt,det=proj(v,g,ids);s[2]=e;s[3]=b
  meta[1,0:3]=ids;meta[1,3:6]=we;meta[1,6:9]=wt;meta[1,9]=1+int(i!=j)+int(j!=k);meta[1,10]=det
  for slot in range(3):meta[1,11+slot]=1+np.argmax(idx==ids[slot])
 s[4]=2-2*v[i]
 if mode in (-1,5,6,7):
  h=g[i].copy();rr=1.;vr=v[i]
  for step in range(3):
   z=np.argmax(v-h);gap=v[z]-h[z]+rr-vr;t=min(1.,max(0.,gap/max(1e-15,1+rr-2*h[z])));rr=(1-t)**2*rr+t*t+2*t*(1-t)*h[z];vr=(1-t)*vr+t*v[z];h=(1-t)*h+t*g[z];s[5+step]=1+rr-2*vr
   if mode==5+step:break
 return s,meta
@njit
def run_group(V,g):
 S=np.empty((len(V),8));T=np.empty((len(V),2,14))
 for row in range(len(V)):
  s,mt=group(V[row],g);S[row]=s;T[row]=mt[:,:14]
 return S,T
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def centers(x,k=16):
 k=min(k,len(x));mu=unit(x.mean(0))
 if k==1:return mu[None,:]
 sel=[np.argmax(x@mu)];sim=x@x[sel[0]]
 for _ in range(1,k):
  sim[sel]=np.inf;j=np.argmin(sim);sel.append(j);sim=np.maximum(sim,x@x[j])
 cc=x[sel].copy();prev=None
 for _ in range(12):
  y=(x@cc.T).argmax(1)
  if prev is not None and np.array_equal(y,prev):break
  for j in range(k):
   if (y==j).any():cc[j]=unit(x[y==j].mean(0))
  prev=y
 return cc
def vote(s,cl,n):
 cut=np.partition(s,-11)[-11];idx=np.flatnonzero(s>=cut);ix=idx[np.argsort(-s[idx],kind='stable')[:11]]
 return np.bincount(cl[ix],weights=np.exp((s[ix]-s[ix].max())/.03),minlength=n).argmax()
def run(bank,prefix,details):
 z=np.load(bank);x=z['x'];q=z['q'];reg=pd.read_csv(D/'roster-2023.csv.gz',dtype={'id':str});test=pd.read_csv(D/'roster-2024.csv.gz',dtype={'id':str});labs,cl=np.unique(reg.gold,return_inverse=True);off=np.r_[0,np.cumsum(np.bincount(cl))];assert (np.diff(cl)>=0).all() and len(q)==len(test)
 S=[];T=[];grams=[];cents=[];mus=[]
 for a,b in zip(off,off[1:]):
  v=x[a:b];g=v@v.T;np.fill_diagonal(g,1);s,mt=run_group(np.ascontiguousarray(q@v.T),g);S.append(s);grams.append(g);cents.append(centers(v));mus.append(unit(v.mean(0)))
  if details:T.append(mt)
 s=np.stack(S,axis=1);pred=test[['id','gold','week']].copy()
 for i,m in enumerate(methods):pred[m]=labs[s[:,:,i].argmin(1)]
 mux=np.vstack(mus);cx=np.vstack(cents);cids=np.repeat(labs,[len(c) for c in cents]);pred['Mean']=labs[(q@mux.T).argmax(1)];pred['MP16']=cids[(q@cx.T).argmax(1)]
 pred['W11']=[labs[vote(row,cl,len(labs))] for a in range(0,len(q),64) for row in q[a:a+64]@x.T]
 pred.to_csv(D/(prefix+'-predictions.csv.gz'),index=False)
 if details:np.savez_compressed(D/'support-trace.npz',scores=s,meta=np.stack(T,axis=1),labels=labs,off=off)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('prefix');p.add_argument('--details',action='store_true');a=p.parse_args();run(a.bank,a.prefix,a.details)

