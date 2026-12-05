"""Reproduce Cambridge selection and filling results from ordinal-week counts."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
with (root/'weekly-counts.csv').open(newline='',encoding='utf8') as handle: raw=list(csv.DictReader(handle))
with (root/'reference.csv').open(newline='',encoding='utf8') as handle: ref=list(csv.DictReader(handle))
for expected in ref:
 group=sorted((r for r in raw if r['condition']==expected['condition'] and r['contrast']==expected['contrast']),key=lambda r:int(r['week']))
 assert [int(r['week']) for r in group]==list(range(1,54))
 n,f,l=np.array([[int(row[k]) for row in group] for k in ['n','fix','loss']])
 assert n.sum()==8000 and (f+l<=n).all()
 rng=np.random.default_rng(20261204);w=rng.multinomial(53,np.full(53,1/53),10000)
 ci=np.quantile(100*(w@(f-l))/(w@n),[.025,.975]);gain=100*(f-l).sum()/n.sum()
 actual=[f.sum(),l.sum(),gain,*ci]
 assert np.allclose(actual,[float(expected[k]) for k in ['fix','loss','delta','lo','hi']],atol=1e-12,rtol=0)
 print(expected['condition'],expected['contrast'],int(actual[0]),int(actual[1]),f'{gain:+.4f}',np.round(ci,2))

