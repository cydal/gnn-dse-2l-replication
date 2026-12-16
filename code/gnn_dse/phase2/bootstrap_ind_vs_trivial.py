"""Kernel-cluster bootstrap: 3-seed-mean Ind sign-match vs. the trivial
constant-sign floor (finding #10). Resamples the 6 Ind KERNELS (pairs within
a kernel are correlated, so kernel is the independent unit). Pure stdlib.
Usage: python bootstrap_ind_vs_trivial.py '<json list of Ind kernels>'
Inputs: /tmp/d{123,456,789}.json (eval_delta_accuracy.py --out files from S3).
"""
import json,random,statistics as st
P=json.load(open('/Users/sijpapi/codebase/Research/beyond-temporal-wm/phase1/notes/pragma_pairs_v18.json'))
res={s:json.load(open(f'/tmp/d{s}.json')) for s in (123,456,789)}
ind=[k for k,v in res[789]['per_kernel'].items()]
# Ind kernels = those present in overall_ind; identify via n sum
import itertools
tot=res[789]['overall_ind']['n']
# find Ind kernels by pair count matching: use IND list from script
import sys
IND=json.loads(sys.argv[1])
pos={k:sum(1 for p in P[k]['pairs'] if p['delta_perf_log2']>=0) for k in IND}
neg={k:sum(1 for p in P[k]['pairs'] if p['delta_perf_log2']<0) for k in IND}
N={k:pos[k]+neg[k] for k in IND}
print('ind n',sum(N.values()),tot)
maj_pos=sum(pos.values())>=sum(neg.values())
triv={k:(pos[k] if maj_pos else neg[k])/N[k] for k in IND}
rate={s:{k:res[s]['per_kernel'][k]['sign_match_rate'] for k in IND} for s in res}
n={k:res[789]['per_kernel'][k]['n'] for k in IND}
def pooled(r,ks): return sum(r[k]*n[k] for k in ks)/sum(n[k] for k in ks)
ks=IND
mean_model={k:st.mean(rate[s][k] for s in rate) for k in IND}
print('model 3seed pooled',pooled(mean_model,ks),'triv',pooled(triv,ks))
random.seed(0);B=20000;diffs=[]
for _ in range(B):
    b=[random.choice(ks) for _ in ks]
    diffs.append(pooled(mean_model,b)-pooled(triv,b))
diffs.sort()
print('diff mean',st.mean(diffs),'95CI',diffs[int(.025*B)],diffs[int(.975*B)],'P(diff>0)',sum(d>0 for d in diffs)/B)
print('per-kernel wins',sum(mean_model[k]>triv[k] for k in ks),'/',len(ks))
