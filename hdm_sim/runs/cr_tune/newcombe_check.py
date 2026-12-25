#!/usr/bin/env python3
"""Paired Newcombe intervals (same method as the paper) for the tuned comparisons."""
import csv, math, os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
L=lambda p:[int(x['ok']) for x in csv.DictReader(open(os.path.join(R,p,'runs.csv')))]
def wil(k,n,z=1.959964):
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return c-h,c+h
def cmp(name,x,y):
    n=len(x);assert n==len(y)
    a=sum(i and j for i,j in zip(x,y));b=sum(i and not j for i,j in zip(x,y));c=sum(j and not i for i,j in zip(x,y));d=n-a-b-c
    p1,p2=(a+b)/n,(a+c)/n;l1,u1=wil(a+b,n);l2,u2=wil(a+c,n)
    den=math.sqrt((a+b)*(c+d)*(a+c)*(b+d));f=(a*d-b*c)/den if den else 0
    dl=math.sqrt(max(0,(p1-l1)**2-2*f*(p1-l1)*(u2-p2)+(u2-p2)**2));du=math.sqrt(max(0,(u1-p1)**2-2*f*(u1-p1)*(p2-l2)+(p2-l2)**2))
    m=b+c;p=min(1,2*sum(math.comb(m,i) for i in range(min(b,c)+1))/2**m) if m else 1
    print(f'{name}: {a+b} vs {a+c} of {n}; only-first {b}, only-second {c}; p={p:.2g}; diff {100*(p1-p2):+.1f} [{100*(p1-p2-dl):+.1f}, {100*(p1-p2+du):+.1f}]')
F1,F2=L('dr6/full'),L('dr6/confirm_seed2/default')
B1,B2=L('dr6/ablation/baseline_loc'),L('dr6/review/baseline_loc_seed2')
M1,M2=L('cr_tune/test/bl_seed1'),L('cr_tune/test/bl_seed2')
cmp('untuned map (paper: +15, +4..+26)',F1+F2,B1+B2)
cmp('tuned map s1',F1,M1);cmp('tuned map s2',F2,M2);cmp('tuned map s1+s2',F1+F2,M1+M2)
P=L('cr_tune/test/pp_seed1');cmp('tuned pp',F1,P);cmp('tuned vs untuned pp',P,L('dr6/review/pp'))
import sys
for t1,t2 in [sys.argv[1:3]] if len(sys.argv)>2 else []:
    T1,T2=L(t1),L(t2);cmp('2 cm vs tuned map s1',T1,M1);cmp('2 cm vs tuned map s2',T2,M2);cmp('2 cm vs tuned map s1+s2',T1+T2,M1+M2)
