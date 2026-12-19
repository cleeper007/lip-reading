"""Usage: python benchmark.py /path/to/first-lrs3-test-shard.parquet"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import engine


def evaluate(path):
    import pyarrow.parquet as pq
    from rapidfuzz.distance.Levenshtein import distance

    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='83ed27da72318d23ac316fcbbdb7834818fe90e095cce036b5c69d3d5a0e71cb':
            raise ValueError('Expected the first mattymchen/lrs3-test shard. See README.')
    model,tokens=engine.model()
    rows=[]
    idx=0
    for batch in pq.ParquetFile(path).iter_batches(10,columns=['video','label']):
        for video,label in zip(batch['video'],batch['label']):
            idx+=1
            if idx<=100:
                continue
            x=video.values.flatten().flatten().to_numpy().reshape(-1,96,96)[:,4:-4,4:-4]
            inp=(x.astype(np.float32)/255-.421)/.165
            pred=model.run(['log_probs'],{'video':inp[None,None]})[0].reshape(len(x),-1)
            result=engine.decode(pred,tokens)
            if result['visual_only'] and result['decoder']!='ctc_distilgpt2':
                raise RuntimeError('Language reranker unavailable')
            ref=label.as_py().upper().split()
            rows.append([len(ref),distance(ref,result['visual_only'].split()),
                         distance(ref,result['hypothesis'].split())])
            if idx%50==0:
                print(len(rows),'clips processed',flush=True)
            if idx==400:
                return np.array(rows)
    raise ValueError('Incomplete shard')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard',type=Path)
    data=evaluate(parser.parse_args().shard)
    words,base,ranked=data.sum(axis=0)
    print(f'{words} words. Greedy {base} errors ({base/words:.2%}), ranked {ranked} ({ranked/words:.2%})')
    print('Exact clips', (data[:,1:]==0).sum(0))
    print('Improved / tied / worse', np.unique(np.sign(data[:,2]-data[:,1]),return_counts=True)[1])
