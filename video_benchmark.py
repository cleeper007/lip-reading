"""Evaluate videos paired with .txt transcripts through the same path used by MCP."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from engine import analyze


def words(text):
    return text.upper().replace("’", "'").split()


def edits(a,b):
    row=list(range(len(b)+1))
    for i,left in enumerate(a,1):
        nxt=[i]
        for j,right in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(left!=right)))
        row=nxt
    return row[-1]


def evaluate(folder):
    for video in sorted(folder.iterdir()):
        if video.suffix.lower() not in {'.mp4','.mov','.m4v','.webm'}:
            continue
        ref=words(video.with_suffix('.txt').read_text().splitlines()[0].removeprefix('Text:'))
        if not ref:
            raise ValueError('Missing reference for '+video.name)
        try:
            result=analyze(video,duration=20.)
            if result['seconds']>=20:
                raise RuntimeError('Use clips shorter than 20 seconds to avoid truncation.')
            hyp=words(result['hypothesis'])
            status='decoded' if hyp else 'blank'
            coverage=result['face_coverage']
        except ValueError as exc:
            hyp=[]
            status=str(exc)
            coverage=None
        yield dict(clip=video.name,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                   words=len(ref),errors=edits(ref,hyp),status=status,coverage=coverage)


def summarize(rows):
    n=sum(r['words'] for r in rows)
    if not n:
        raise ValueError('No labeled videos')
    errors=sum(r['errors'] for r in rows)
    return dict(clips=len(rows),words=n,errors=errors,wer=errors/n,
                exact=sum(r['errors']==0 for r in rows),status=Counter(r['status'] for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[]
    with args.output.open('x') as out:
        for record in evaluate(args.folder):
            rows.append(record)
            print(json.dumps(record),file=out,flush=True)
    print(json.dumps(summarize(rows),indent=2))
