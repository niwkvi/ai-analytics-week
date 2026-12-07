from collections import Counter,defaultdict
from itertools import groupby
import json,math
from solve import ROOT,read_csv


def canonical(s):
    def encode(z):
        seen={}
        return tuple(seen.setdefault(c,len(seen)) for c in z)
    return min(encode(s),encode(s[::-1]))


def features(s):
    blocks=[(c,len(list(g))) for c,g in groupby(s)]
    letters=[a for a,_ in blocks];lengths=[b for _,b in blocks]
    d={}
    d['distinct_letters']=len(set(s));d['distinct_run_letters']=len(set(letters))
    for lag in range(2,9):
        pairs=list(zip(letters,letters[lag:]))
        d[f'run_return_{lag}']=sum(a==b for a,b in pairs)/max(len(pairs),1)
    for lag in range(1,14):
        pairs=list(zip(s,s[lag:]))
        d[f'symbol_return_{lag}']=sum(a==b for a,b in pairs)/len(pairs)
    long=[c for c,n in blocks if n>=6]
    short=[c for c,n in blocks if n==1]
    d['long_distinct']=len(set(long));d['long_count']=len(long)
    d['long_repeated_pairs']=sum(long[i]==long[j] for i in range(len(long)) for j in range(i))
    d['short_uses_long']=sum(c in long for c in short)/max(len(short),1)
    d['long_short_shared_distinct']=len(set(long)&set(short))
    counts=sorted(Counter(s).values(),reverse=True)+[0]*6
    d.update({f'letter_count_{i}':counts[i] for i in range(6)})
    d['run_count']=len(blocks)
    for size in range(1,11):d[f'run_length_{size}']=lengths.count(size)
    # Count letter-equality motifs, averaged across directions, independent of alphabet names.
    for width in [3,4,5]:
        patterns=Counter()
        for seq in [letters,letters[::-1]]:
            for i in range(len(seq)-width+1):
                m={};p=tuple(m.setdefault(c,len(m)) for c in seq[i:i+width]);patterns[str(p)]+=1
        for motif,n in patterns.items():d[f'motif_{width}_{motif}']=n/(2*max(len(letters)-width+1,1))
    return d


def main():
    rows=read_csv('train_signals.csv');by_class={i:[] for i in range(3)}
    for row in rows:by_class[int(row['source'])].append(features(row['string']))
    out={}
    for name in ['run_return_2','run_return_3','run_return_4','short_uses_long','distinct_letters']:
        out[name]={str(c):sum(r[name] for r in rs)/len(rs) for c,rs in by_class.items()}
    print(json.dumps(out,indent=2))
    (ROOT/'structure_diagnostics.json').write_text(json.dumps(out,indent=2))
    lookup=defaultdict(set)
    for row in rows:lookup[canonical(row['string'])].add(int(row['source']))
    matches=[]
    for i,row in enumerate(read_csv('test_signals.csv')):
        k=canonical(row['string'])
        if k in lookup:matches.append({'test_index':i,'string':row['string'],'labels':sorted(lookup[k])})
    (ROOT/'canonical_matches.json').write_text(json.dumps(matches,indent=2))
    print('Exact canonical test matches:',matches)

if __name__=='__main__':main()
