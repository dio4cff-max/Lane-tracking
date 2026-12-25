#!/usr/bin/env python3
"""Tune the two pure-pursuit comparisons for the camera-ready (2026-12-25).
Tuning worlds: seed 7, 24 worlds (the same tuning set as CMA-ES); test seeds 1 and 2 are only run
once, with the chosen setting. Usage: python3 tune.py [output folder] (default out/cr_tune; finished settings
there are reused). Choice: most successes, then fewest collisions, then shortest mean time.
  pp: steering substitute inside our node (look-ahead x gain)
  bl: map + good localization + pure pursuit (look-ahead, pass rule, margins)"""
import csv, itertools, json, os, subprocess, sys
W=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..'))
OUT=os.path.abspath(sys.argv[1]) if len(sys.argv)>1 else os.path.join(W,'out','cr_tune'); os.makedirs(OUT,exist_ok=True); os.chdir(W)
B='target/release/examples/site_dr'; R='hdm_sim/runs'; O=OUT
WORLD='hdm_sim/worlds/hospital_walkway.json'; P=R+'/robots_rust/params_medium.yaml'
base=open(R+'/dr6/review/pp.yaml').read()
log=open(O+'/tune.csv','a',buffering=1)
def run(out,par,seed,n,**env):
    d=f'{O}/{out}'; os.makedirs(d,exist_ok=True)
    f=d+'/runs.csv'
    if not (os.path.exists(f) and sum(1 for _ in open(f))==n+1):
        e=dict(os.environ,LEVEL='1',SEED=str(seed),RUNS=str(n),THREADS='11',LIDAR='16,-15,15,0.2,0.45',**{k:str(v) for k,v in env.items()})
        subprocess.run(['nice','-n','10',B,WORLD,par,d],env=e,stdout=subprocess.DEVNULL,stderr=open(d+'/log.txt','w'),check=True)
    r=list(csv.DictReader(open(f)))
    ok=sum(int(x['ok']) for x in r); hit=sum(x['reason'].startswith('hit') for x in r); t=sum(float(x['time']) for x in r)/len(r)
    log.write(f'{out},{seed},{ok},{len(r)},{hit},{t:.1f},{json.dumps(env)}\n'); print(out,ok,len(r),hit,flush=True)
    return (ok,-hit,-t)
def pp_yaml(name,look,gain):
    p=f'{O}/{name}.yaml'; open(p,'w').write(base.rstrip()+f'\n  pp_look: {look}\n  pp_gain: {gain}\n'); return p
best={}
# --- steering substitute
S={}
for l,g in itertools.product((1.0,1.5,2.0,3.0,4.0),(1.0,1.5,2.0)):
    n=f'pp_l{l}_g{g}'; S[(l,g)]=run('tune/'+n,pp_yaml(n,l,g),7,24)
l,g=max(S,key=S.get); best['pp']=dict(look=l,gain=g,tune=S[(l,g)])
run('test/pp_seed1',pp_yaml('pp_best',l,g),1,60)
# --- map baseline: coordinate search, two passes
cur=dict(BL_LOOK=1.5,BL_WAIT=3.0,BL_LEN=10.0,BL_MARGIN=0.15,BL_STOP=0.8,BL_TOGGLE=0)
opts=[('BL_TOGGLE',(1,)),('BL_LEN',(5.0,15.0)),('BL_MARGIN',(0.05,0.10)),('BL_STOP',(0.5,1.2)),('BL_LOOK',(1.0,2.5)),('BL_WAIT',(1.0,6.0))]
seen={}
def ev(c):
    k=tuple(c.values())
    if k not in seen: seen[k]=run('tune/bl_'+'_'.join(str(v) for v in k),P,7,24,BASELINE='loc',**c)
    return seen[k]
sc=ev(cur)
for _ in range(2):
    changed=False
    for key,vals in opts:
        for v in vals:
            if cur[key]==v: continue
            c=dict(cur,**{key:v}); s=ev(c)
            if s>sc: cur,sc,changed=c,s,True
    if not changed: break
best['bl']=dict(cur,tune=sc,evals=len(seen))
for sd in (1,2): run(f'test/bl_seed{sd}',P,sd,60,BASELINE='loc',**cur)
json.dump(best,open(O+'/best.json','w'),indent=1); print('ALL DONE',best)
