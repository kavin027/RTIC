"""Encode verified roster text (CSV with text) in saved order; see README."""
import argparse,os
from pathlib import Path
import numpy as np,pandas as pd
parser=argparse.ArgumentParser();parser.add_argument('--encoder',choices=['BGE','MPNet'],required=True);parser.add_argument('--weights',required=True);parser.add_argument('--data',type=Path,default=Path('.'));parser.add_argument('--output',required=True);a=parser.parse_args()
import torch
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
device='cuda' if torch.cuda.is_available() else 'cpu'
enc=AutoModel.from_pretrained(a.weights,local_files_only=True).float().eval().to(device);tok=AutoTokenizer.from_pretrained(a.weights,local_files_only=True)
def vec(yr):
 texts=pd.read_json(a.data/f'cambridge-{yr}.jsonl',lines=True,dtype={'id':str}).text.tolist();vecs=[]
 with torch.inference_mode():
  for j in range(0,len(texts),24):
   batch=tok(texts[j:j+24],padding=True,truncation=True,max_length=(512 if a.encoder=='BGE' else 384),return_tensors='pt').to(device)
   h=enc(**batch).last_hidden_state
   if a.encoder=='BGE':out=h[:,0]
   else:
    mask=batch.attention_mask.unsqueeze(-1);out=(h*mask).sum(1)/mask.sum(1)
   z=out.cpu().numpy().astype('float64');vecs.append(z/np.linalg.norm(z,axis=1,keepdims=True))
 return np.vstack(vecs)
np.savez(a.output,x=vec(2023),q=vec(2024))

