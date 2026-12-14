"""Self-test the same scorer on small public numeric fixtures and optional authorized matrices."""
import sys
from pathlib import Path
import numpy as np
from itertools import combinations
from readouts import choose, evaluate, NAMES
def project(X,q):
    best=np.inf
    for k in range(1,min(3,len(X))+1):
        for ss in combinations(range(len(X)),k):
            z=X[list(ss)]
            E=(z[1:]-z[0]).T
            a=np.linalg.lstsq(E,q-z[0],rcond=None)[0]
            w=np.r_[1-a.sum(),a]
            if w.min()>=-1.e-11:best=min(best,float(np.sum((q-w@z)**2)))
    return best

def test():
    rng=np.random.default_rng(20261214)
    for n in (1,2,3,4,6,7,10,16):
        for iteration in range(9):
            Z=rng.normal(size=(n+1,20));Z/=np.linalg.norm(Z,axis=1,keepdims=True)
            X,q=Z[:-1],Z[-1]
            if iteration==0:X=np.eye(20)[:n];q=np.eye(20)[-1]
            if iteration==1 and n>=2:X[1]=X[0]
            d=2-2*(X@q);L=np.maximum(0,2-2*(X@X.T));np.fill_diagonal(L,0)
            pool=sorted(range(n),key=lambda h:(d[h],h))[:6]
            a=pool[0];extra=pool[1:]
            oracle=project(X[pool],q)
            assert abs(choose(d,L,6)[0]-oracle)<1.e-9
            assert abs(choose(d,L,2,3)[0]-choose(d,L,3)[0])<1.e-9
            assert abs(choose(d,L,2,max(3,n))[0]-choose(d,L,4)[0])<1.e-9
            if n<3:continue
            b=min(extra,key=lambda h:(round(project(X[[a,h]],q),12),h))
            e=X[b]-X[a]
            y=X[a]+(np.clip((q-X[a])@e/(e@e),0,1) if e@e>1.e-14 else 0)*e
            avail=[h for h in extra if h!=b]
            keys=[lambda h:d[h],lambda h:-min(L[h,a],L[h,b]),lambda h:project(np.stack([y,X[h]]),q)]
            for mode,key in enumerate(keys):
                score,i,j,k=choose(d,L,mode)
                assert i==a and j==b and k in avail
                assert abs(key(k)-min(map(key,avail)))<1.e-9
                assert abs(score-project(X[[a,b,k]],q))<1.e-9
                if iteration==0: assert (i,j,k)==(0,1,2)
    print('PASS exact face distances by least squares, ties, small classes, duplicate coordinates, K=3 and K>=n endpoints')
if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        raw=np.load(sys.argv[1],allow_pickle=False)
        pred,diff,_,_=evaluate(np.asarray(raw['x'],float),np.asarray(raw['q'],float),raw['cuts'])
        if 'expected' in raw:np.testing.assert_array_equal(pred,raw['expected'])
        print(' '.join(NAMES))
        np.savetxt(sys.stdout,pred,fmt='%d')
