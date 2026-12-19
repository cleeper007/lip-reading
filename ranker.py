import functools,json,re
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent

def candidates(log_probs,tokens,width=20):
    """Sum alignments with identical CTC prefixes, keeping a representative timing path."""
    beams={():[1.,0.,()]}
    for i,row in enumerate(np.exp(log_probs)):
        blank=float(row[0])
        if blank>.999:
            beams={seq:[b+t,0.,ts] for seq,(b,t,ts) in beams.items()}
            continue
        top=np.argpartition(row,-12)[-12:]
        choices=[(int(k),float(row[k])) for k in top if 1<k<len(tokens)-1 and row[k]>.0001]
        new={}
        for seq,(b,t,ts) in beams.items():
            total=b+t
            same=new.setdefault(seq,[0.,0.,ts])
            same[0]+=blank*total
            for k,prob in choices:
                repeat=seq and k==seq[-1]
                if repeat:same[1]+=prob*t
                mass=prob*(b if repeat else total)
                if mass:
                    entry=new.setdefault(seq+(k,),[0.,0.,ts+(i,)])
                    entry[1]+=mass
        beams=dict(sorted(new.items(),key=lambda z:z[1][0]+z[1][1],reverse=True)[:width])
        norm=sum(next(iter(beams.values()))[:2])
        if norm==0:return []
        for val in beams.values():
            val[0]/=norm
            val[1]/=norm
    out={}
    for seq,(b,t,ts) in beams.items():
        text=''.join(tokens[k] for k in seq).replace('▁',' ').strip()
        if text and text not in out:
            out[text]=(float(np.log(b+t)),list(zip(ts,seq)))
    return out

@functools.cache
def load():
    info=json.loads((ROOT/'tokenizer.json').read_text())['model']
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    session=ort.InferenceSession(str(ROOT/'decoder_model_quantized.onnx'),opts,providers=['CPUExecutionProvider'])
    return session,info['vocab'],{tuple(s.split()):i for i,s in enumerate(info['merges'])}

def encode(text):
    _,vocab,ranks=load()
    text=re.sub(r"\bi\b","I",text.lower().capitalize())
    ids=[50256]
    for part in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^a-zA-Z0-9\s]+",text):
        pieces=list(part.replace(' ','Ġ'))
        while len(pieces)>1:
            rank,j=min((ranks.get(pair,10**9),j) for j,pair in enumerate(zip(pieces,pieces[1:])))
            if rank==10**9:break
            pieces[j:j+2]=[''.join(pieces[j:j+2])]
        ids.extend(vocab[p] for p in pieces)
    return ids

def scores(texts):
    session,_,_=load()
    seqs=[encode(t) for t in texts]
    length=max(map(len,seqs))
    if length>256:return [(0,0)]*len(texts)
    batch=max(1,256//length)
    result=[]
    for offset in range(0,len(seqs),batch):
        group=seqs[offset:offset+batch]
        ids=np.zeros((len(group),length),np.int64)
        mask=np.zeros_like(ids)
        for j,seq in enumerate(group):
            ids[j,:len(seq)]=seq
            mask[j,:len(seq)]=1
        logits=session.run(['logits'],dict(input_ids=ids,attention_mask=mask))[0]
        for row,seq in zip(logits,group):
            n=len(seq)-1
            values=row[:n]
            values-=values.max(1,keepdims=True)
            ll=values[np.arange(n),seq[1:]]-np.log(np.exp(values).sum(1))
            result.append((float(ll.sum()),n))
    return result

def rerank(log_probs,tokens):
    options=candidates(log_probs,tokens)
    if not options:return None
    if len(options)==1:return next(iter(options.values()))[1]
    # Score only CTC hypotheses. Reward per subtoken offsets short-sequence bias.
    language=scores(list(options))
    weighted=[(visual+0.4*(ll+4.0*length),path)
              for (visual,path),(ll,length) in zip(options.values(),language)]
    return max(weighted,key=lambda pair:pair[0])[1]
