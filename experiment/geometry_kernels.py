from numba import njit
import numpy as np
@njit
def segment(x,y,l):
    t=min(1.,max(0.,(x-y+l)/(2*l))) if l>1e-15 else 0.
    return (1-t)*x+t*y-t*(1-t)*l,t
@njit
def face(b,L,i,j,k):
    x,y,z=b[i],b[j],b[k];u,v,bc=L[i,j],L[i,k],L[j,k]
    best=min(segment(x,y,u)[0],segment(x,z,v)[0],segment(y,z,bc)[0])
    cross=(u+v-bc)/2.;det=u*v-cross*cross
    if det>1e-14:
        h=(x-y+u)/2.;g=(x-z+v)/2.
        a=(v*h-cross*g)/det;w=(u*g-cross*h)/det
        if a>=0 and w>=0 and a+w<=1:best=min(best,x-a*h-w*g)
    return best
@njit
def top(idx,val,ids,vs):
    for k in range(len(ids)):
        if val<vs[k]:
            for j in range(len(ids)-1,k,-1):ids[j]=ids[j-1];vs[j]=vs[j-1]
            ids[k]=idx;vs[k]=val
            break
@njit
def scores(ds,offset,mat,registered,mode,K):
    out=np.empty(len(offset)-1)
    for c in range(len(out)):
        b=ds[offset[c]:offset[c+1]];L=mat[c];n=len(b)
        if mode==0:
            out[c]=b.min();continue
        if mode==1 or mode==2:
            if mode==1:ids=registered[c]
            else:
                ids=np.zeros(4,np.int64);vs=np.full(4,np.inf)
                for i in range(n):top(i,b[i],ids,vs)
            p,q,r,s=ids
            result=face(b,L,p,q,r)
            if K==4:result=min(result,face(b,L,p,q,s),face(b,L,p,r,s),face(b,L,q,r,s))
            out[c]=result;continue
        i=np.argmin(b);j=-1;best=np.inf;t=0.
        for h in range(n):
            if h==i:continue
            y,mix=segment(b[i],b[h],L[i,h])
            if y<best:j=h;best=y;t=mix
        if mode==3:
            out[c]=best;continue
        ids=np.zeros(K,np.int64);vs=np.full(K,np.inf)
        for h in range(n):
            if h==i or h==j:continue
            val=b[h]
            if mode==5:
                length=(1-t)*L[i,h]+t*L[j,h]-t*(1-t)*L[i,j]
                val=segment(best,b[h],length)[0]
            top(h,val,ids,vs)
        out[c]=min([face(b,L,i,j,h) for h in ids])
    return out


@njit
def greedy(ds,off,mat,k):
    out=np.empty(len(off)-1)
    for c in range(len(out)):
        d=ds[off[c]:off[c+1]];L=mat[c];n=len(d)
        i=d.argmin();j=-1;gain=0.
        for h in range(n):
            val=(d[i]-d[h]+L[i,h])*.5
            if h!=i and val>gain:j=h;gain=val
        if j<0:out[c]=d[i];continue
        s,t=segment(d[i],d[j],L[i,j]);idx=np.full(k,-1,np.int64);vs=np.full(k,np.inf)
        for h in range(n):
            if h==i or h==j:continue
            length=(1-t)*L[i,h]+t*L[j,h]-t*(1-t)*L[i,j]
            g=(s+length-d[h])*.5
            if g>0:top(h,-g,idx,vs)
        best=s
        for h in idx:
            if h>=0:best=min(best,face(d,L,i,j,h))
        out[c]=best
    return out

from numba import prange
@njit
def coeff(g):
    n=len(g);count=n*(n-1)*(n-2)//6
    ia=np.empty(count);ib=np.empty(count);ic=np.empty(count);k=0
    for a in range(n):
        for b in range(a+1,n):
            u=g[b,b]+g[a,a]-2*g[a,b]
            for c in range(b+1,n):
                v=g[c,c]+g[a,a]-2*g[a,c];w=g[b,c]-g[a,b]-g[a,c]+g[a,a]
                det=u*v-w*w
                if det>1e-14:
                    ia[k]=v/det;ib[k]=-w/det;ic[k]=u/det
                else:ia[k]=-1;ib[k]=0;ic[k]=0
                k+=1
    return ia,ib,ic
@njit(parallel=True,fastmath=True)
def exhaustive(g,sim,ia,ib,ic):
    nq,n=sim.shape;out=np.empty(nq)
    for i in prange(nq):
        best=1e30;k=0
        for a in range(n):
            base=1.+g[a,a]-2*sim[i,a];best=min(best,base)
            h=sim[i]-sim[i,a]-g[a]+g[a,a]
            for b in range(a+1,n):
                u=g[b,b]+g[a,a]-2*g[a,b];t=min(1.,max(0.,h[b]/max(u,1e-18)))
                best=min(best,base-2*t*h[b]+t*t*u)
                best_row=best
                for c in range(b+1,n):
                    j=k+c-b-1
                    wb=ia[j]*h[b]+ib[j]*h[c];wc=ib[j]*h[b]+ic[j]*h[c]
                    eligible=ia[j]>=0 and wb>=0 and wc>=0 and wb+wc<=1
                    candidate=base-wb*h[b]-wc*h[c] if eligible else 1e30
                    best_row=min(best_row,candidate)
                best=best_row;k+=n-b-1
        out[i]=best
    return out
