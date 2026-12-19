import csv, json,sys
from pathlib import Path
import numpy as np
def keys():
 return {(i,c,s) for i in [0,8] for c in ['BASE','S01','D01'] for s in range(142,152)}
def bench(path):
 acts={}
 for name,n in [('raw',20),('fix',20),('stock',20),('both',20),('stock',100),('both',100),('fix',100)]:
  scores=[]
  for i in '123':
   tag=name+i
   data=np.load(path/(tag+'.npz'))
   lat=data['ms'][0,2:2+n]
   act=data['actions'][0]
   assert len(lat)==n and np.isfinite(lat).all() and (lat>0).all() and act.shape==(len(data['ms'][0]),30,7) and np.isfinite(act).all()
   acts[tag]=act
   scores.append(np.percentile(lat,[50,95]))
  print(name,n,np.round(np.array(scores)[:,0],2),'P50/P95',np.round(np.median(scores,axis=0),2),'threads',[json.loads((path/(name+i+'.json')).read_text())['ids'] for i in '123'])
 for x,y in [('raw','fix'),('stock','both'),('stock','fix'),('both','fix')]:
  print(x,y,'maxabs',max(abs(acts[x+i][:len(acts[y+i])]-acts[y+i][:len(acts[x+i])]).max() for i in '123'))
def pairs(d):
 for a,b in [('stock','fix'),('stock','both'),('both','fix')]:
  if b not in d: continue
  print(a,b,'only A / only B / steps differ',sum(d[a][k][0]>d[b][k][0] for k in keys()),sum(d[b][k][0]>d[a][k][0] for k in keys()),sum(d[b][k][1]!=d[a][k][1] for k in keys()))
def read(path):
 d={}
 for v in ['stock','fix','both']:
  p=path/v
  r=json.loads((p/'result.json').read_text())
  z=r['result']; a=d[v]={}
  assert r['autotune']==dict(k=12,g=4,mode='fixed') and r['eval_mode']=='strict' and not r['cuda_mps']['enabled']
  for f in (p/'queue/completed').glob('item-*.json'):
   for row in json.loads(f.read_text())['records']:
    m=row['metadata']; k=(int(m['task_id']),m['case_id'],int(m['seed']))
    assert k not in a and m['init_state_id']==0 and m['episode_index']+142==k[2] and 0<row['steps']<=220
    a[k]=(int(row['success']),row['steps'])
  assert set(a)==keys() and z['episodes']==60 and z['state']=='complete' and sum(x[0] for x in a.values())==z['successes'] and sum(x[1] for x in a.values())==z['total_steps']
  t=r['phase_timings']['evaluation_s']
  print(v,z['successes'],t,z['total_steps'],z['total_steps']/t,r['resources']['gpu']['gpu_mem_mib_max'],len(r['recovery']['worker_failures']),r['recovery']['oom_events'])
 pairs(d)
 with open(path/'episodes.csv','w') as f:
  w=csv.writer(f);w.writerow(['task','case','seed']+[v+'_'+s for v in d for s in ('success','steps')])
  for k in sorted(keys()):w.writerow([*k,*(x for v in d for x in d[v][k])])
if __name__=='__main__':
 if 'check' in sys.argv:
  bench(Path('v3'));d={'stock':{},'both':{}}
  for r in csv.DictReader(open('sim/paired.csv')):
   k=(int(r['task']),r['case'],int(r['seed']))
   if r['suite']=='libero_spatial' and k in keys():
    for v,p in [('stock','base'),('both','v4')]:d[v][k]=(int(r[p+'_success']),int(r[p+'_steps']))
  for v in d:assert keys()==set(d[v])
  pairs(d)
 else:
  p=Path(__file__).resolve().parent
  read(p);bench(p)
