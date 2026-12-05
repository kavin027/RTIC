from readout import *
from numba.typed import List
from time import perf_counter_ns
from geometry_kernels import face,segment
@njit
def predict(sim,off,grams,m):
 win=0;lowest=np.inf
 for c in range(len(off)-1):
  v=sim[off[c]:off[c+1]];g=grams[c];n=len(v);d=2-2*v;i=v.argmax();s=d[i]
  if m in [0,1]:
   ix=np.zeros(3,np.int64);val=np.full(3,-np.inf)
   for h in range(n):
    for z in range(3):
     if v[h]>val[z]:
      for j in range(2,z,-1):val[j]=val[j-1];ix[j]=ix[j-1]
      ix[z]=h;val[z]=v[h];break
   i,j,k=ix[0],ix[min(1,n-1)],ix[min(2,n-1)]
   s=face(d,g,i,j,k) if m==1 else min(segment(d[i],d[j],g[i,j])[0],segment(d[j],d[k],g[j,k])[0],segment(d[i],d[k],g[i,k])[0])
  elif m in [2,3,5,6,7]:
   j=i;gain=0.
   for a in range(n):
    h=(d[i]-d[a]+g[i,a])*.5
    if a!=i and h>gain:gain=h;j=a
   s,t=segment(d[i],d[j],g[i,j]);k=j;gain=0.
   if m!=5 and j!=i:
    for a in range(n):
     if a==i or a==j:continue
     l=(1-t)*g[i,a]+t*g[j,a]-t*(1-t)*g[i,j];h=(s+l-d[a])*.5
     if h>gain:k=a;gain=h
    if k!=j:
     if m==3:s=face(d,g,i,j,k)
     elif m==2:s=min(s,segment(d[i],d[k],g[i,k])[0],segment(d[j],d[k],g[j,k])[0])
     else:
      L=(1-t)*g[i,:]+t*g[j,:]-t*(1-t)*g[i,j];Lk=L[k];s,u=segment(s,d[k],Lk)
      if m==7:
       L=(1-u)*L+u*g[k,:]-u*(1-u)*Lk;a=np.argmax(s+L-d);s=segment(s,d[a],L[a])[0]
  elif m>=8:
   for j in range(n):
    for k in range(j):
     s=min(s,segment(d[j],d[k],g[j,k])[0])
     if m==9:
      for h in range(k):s=min(s,face(d,g,j,k,h))
  if s<lowest:lowest=s;win=c
 return win
def run(bank):
 z=np.load(bank);x=z['x'];q=z['q'];reg=pd.read_csv(D/'roster-2023.csv.gz');test=pd.read_csv(D/'roster-2024.csv.gz',dtype={'id':str})
 labs,cl=np.unique(reg.gold,return_inverse=True);off=np.r_[0,np.cumsum(np.bincount(cl))];gg=List();cs=[];mu=[]
 for a,b in zip(off,off[1:]):
  v=x[a:b];l=np.maximum(0.,2-2*v@v.T);np.fill_diagonal(l,0.);gg.append(l);cs.append(centers(v));mu.append(unit(v.mean(0)))
 cen=np.vstack(cs);idx=np.repeat(labs,[len(i) for i in cs]);mu=np.stack(mu)
 names=methods+['Segment','Exact','W11','Mean','MP16']
 def read(i,m):
  if m==11:return labs[(mu@q[i]).argmax()]
  if m==12:return idx[(cen@q[i]).argmax()]
  sim=x@q[i];return labs[vote(sim,cl,len(labs)) if m==10 else predict(sim,off,gg,m)]
 import hashlib
 sub=sorted(range(len(test)),key=lambda i:hashlib.sha256(('cambridge-v1|'+test.id[i]).encode()).hexdigest())[:128]
 for m in range(len(names)):read(sub[0],m)
 rr=[]
 for j,i in enumerate(sub):
  for rep in range(3):
   for m in np.roll(np.arange(len(names)),j+rep):
    start=perf_counter_ns();y=read(i,m);end=perf_counter_ns()
    mem=(cen.nbytes if m==12 else mu.nbytes if m==11 else x.nbytes+off.nbytes+(0 if m in (4,10) else sum(g.nbytes for g in gg)))
    rr.append([test.id[i],names[m],rep,y,(end-start)/1e6,mem])
 pd.DataFrame(rr,columns=['id','method','pass','pred','ms','matrix_bytes']).to_csv(D/'timing.csv.gz',index=False)
if __name__=='__main__':
 import sys
 run(sys.argv[1])

