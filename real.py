import os,sys,time,threading,tempfile,psutil,json,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from roboscope_kit import PolicyServer,PolicyClient,SessionContext,EpisodeContext,Observation,get_benchmark_spec
from xvla_lerobot_policy import XvlaLeRobotPolicy
tag,mode,n,k,bench=sys.argv[1:]
if mode=='direct':
 from direct import XvlaLeRobotPolicy
k=int(k);n=int(n);q=psutil.Process()
torch.manual_seed(123)
if mode=='dry':
 from lerobot.policies.xvla.modeling_xvla import XVLAPolicy,PreTrainedConfig
 XVLAPolicy.from_pretrained=lambda path:XVLAPolicy(PreTrainedConfig.from_pretrained(path))
class Trace(XvlaLeRobotPolicy):
 def _load(self,c):
  self.ids=set(); self.calls=0
  cap=super()._load(c)
  torch.backends.cudnn.benchmark=bool(int(bench))
  return cap
 def _act(self,o):
  self.ids.add(threading.get_native_id());self.calls+=1
  return super()._act(o)
def stats():
 return [round(x/2**20,2) for x in (q.memory_info().rss,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),torch.cuda.max_memory_reserved())]+[q.num_threads(),q.num_fds()]
def obs(i,j):
 rng=np.random.default_rng((i,j%64));x=lambda:rng.integers(0,256,(256,256,3),dtype=np.uint8)
 state=np.zeros(16,dtype=np.float32);state[:9]=[.15,.02,.25,0,0,0,1,.03,-.03]
 return Observation(episode_id=str(i),step=j,features={'images.primary':x(),'images.wrist':x(),'state.proprioception':state,'language.instruction':'pick up the black bowl between the plate and the ramekin and place it on the plate'})
def cli():return PolicyClient(path,encoding='msgpack',timeout_s=180)
def act(i,j):
 o=obs(i,j);start=time.perf_counter()
 with cli() as c:a=c.act(o).actions
 dt=(time.perf_counter()-start)*1e3
 assert a.shape==(30,7) and np.isfinite(a).all()
 return dt,a
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'s';p=Trace()
 s=PolicyServer(p,path);t=threading.Thread(target=s.serve,daemon=True);t.start()
 ctl=cli();ctl.wait_until_ready(5);spec=get_benchmark_spec('libero_pro_2','libero_spatial')
 start=time.perf_counter()
 try:ctl.load(SessionContext(session_id='x',checkpoint_path=os.environ['XVLA_LEROBOT_MODEL'],benchmark=spec))
 except Exception as e:print(vars(e),flush=True);raise
 print('load',time.perf_counter()-start,stats(),flush=True)
 for i in range(k):ctl.reset(EpisodeContext(episode_id=str(i),task_id='0',metadata={'seed':42+i}))
 samples=[];lat=np.zeros((k,n));out=np.empty((k,n,30,7),dtype=np.float32)
 out.fill(0);lat.fill(0)
 start=time.perf_counter()
 with ThreadPoolExecutor(k) as pool:
  for j in range(n):
   if j==2:warm=time.perf_counter()
   for i,(dt,a) in enumerate(pool.map(lambda i:act(i,j),range(k))):
    lat[i,j]=dt;out[i,j]=a
   if j<4 or j%25==0 or j==n-1:
    st=stats(); samples.append([j+1,time.perf_counter()-start,*st]);print(j+1,lat[:,j].round(2),st,flush=True)
    assert st[0]<16000 and st[2]<22000
 elapsed=time.perf_counter()-warm
 for i in range(k):ctl.end_episode(str(i))
 ctl.unload();ctl.close();t.join(6)
 assert p.calls==k*n and not t.is_alive()
 np.savez(tag+'.npz',actions=out,ms=lat,samples=samples)
 result=dict(tag=tag,mode=mode,n=n,k=k,bench=bench,ids=len(p.ids),first=lat[0,0],p50=np.median(lat[:,2:]),p95=np.percentile(lat[:,2:],95),elapsed=elapsed,rps=k*(n-2)/elapsed,samples=samples)
 Path(tag+'.json').write_text(json.dumps(result))
 print('ok',result['p50'],result['p95'],flush=True)
