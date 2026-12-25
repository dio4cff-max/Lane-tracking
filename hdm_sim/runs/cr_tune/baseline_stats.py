#!/usr/bin/env python3
"""Numbers for the tuned comparisons (runs/cr_tune) against the full method (runs/dr6)."""
import csv, json, math, os, collections
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
def L(p):
    f=os.path.join(R,p,'runs.csv')
    return list(csv.DictReader(open(f))) if os.path.exists(f) else None
def wil(k,n,z=1.959964):
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return f'{100*(c-h):.0f}--{100*(c+h):.0f}'
def mc(b,c):
    n=b+c;return min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.0
def cmp(name,F,V):
    n=len(F);assert n==len(V) and all(f['run']==v['run'] and f['curb_h']==v['curb_h'] for f,v in zip(F,V)),'worlds differ'
    f=[int(x['ok']) for x in F];v=[int(x['ok']) for x in V]
    b=sum(a>c for a,c in zip(f,v));c=sum(a<d for a,d in zip(f,v));d=(b-c)/n;se=math.sqrt(b+c-(b-c)**2/n)/n
    print(f'{name}: full {sum(f)}/{n}, variant {sum(v)}/{n} [{wil(sum(v),n)}], reasons {dict(collections.Counter(x["reason"] for x in V))}, discordant {b}/{c}, p={mc(b,c):.3f}, diff {100*d:+.0f} pts (Wald {100*(d-1.96*se):+.0f} to {100*(d+1.96*se):+.0f})')
F1,F2=L('dr6/full'),L('dr6/confirm_seed2/default')
B1,B2=L('dr6/ablation/baseline_loc'),L('dr6/review/baseline_loc_seed2')
cmp('untuned pp',F1,L('dr6/review/pp'));cmp('untuned map s1',F1,B1);cmp('untuned map s2',F2,B2)
def pool(name,b1,b2):
    G=[dict(x,run='a'+x['run']) for x in F1]+[dict(x,run='b'+x['run']) for x in F2]
    cmp(name,G,[dict(x,run='a'+x['run']) for x in b1]+[dict(x,run='b'+x['run']) for x in b2])
pool('untuned map s1+s2',B1,B2)
P,M1,M2=L('cr_tune/test/pp_seed1'),L('cr_tune/test/bl_seed1'),L('cr_tune/test/bl_seed2')
if P: cmp('TUNED pp',F1,P)
if M1: cmp('TUNED map s1',F1,M1)
if M1 and M2: cmp('TUNED map s2',F2,M2); pool('TUNED map s1+s2',M1,M2)
