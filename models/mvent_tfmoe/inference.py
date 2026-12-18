"""CPU inference from the archived TEMPORAL state_dict. No training or data download."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,argparse,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
W=HERE/'weights'
R=HERE/'research'
def digest(file):
    h=hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def read(file):return json.loads(file.read_text(encoding='utf8'))
# This archived file was sealed with mixed LF/CRLF endings. GitHub stores the
# same source with LF endings, so pin that exact normalized digest as an alias.
SEALED_LF_HASHES={
    'vendor/v146_evaluate.py':'167c5fdfa557ad99624486c2aa025b6092401bec0d5c6a75fcc954df33085c7e',
}
def check(file,sha,normalized_sha=None):
    if digest(file)==sha:return
    # Accept reversible line-ending changes while rejecting other modifications.
    raw=file.read_bytes()
    lf=raw.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
    crlf=lf.replace(b'\n',b'\r\n')
    lf_sha=hashlib.sha256(lf).hexdigest()
    if lf_sha!=sha and hashlib.sha256(crlf).hexdigest()!=sha and lf_sha!=normalized_sha:
        raise ValueError('SHA-256 mismatch: '+file.name)
check(R/'CODE.SEAL.json','65d822ee3abf049fa3d633e54a17bf186df977508b1d149d166a0e3a0746248b')
for rel,key in read(R/'CODE.SEAL.json')['files'].items():check(R/rel,key,SEALED_LF_HASHES.get(rel))
sys.path.insert(0,str(R/'src'))
import numpy as np
import pandas as pd
import torch
from v147_model import FirstTransitionModel
from v145_inputs import Inputs
from v143_inputs import observed_dwell
torch.set_num_threads(1)
NAMES=['无支持','氧疗','无创通气','有创通气']
SPECS={'age':(18,90),'previous':(0,3),'current':(0,3),'duration':(1,48),'hr':(40,170),
       'rr':(6,50),'spo2':(70,100),'fio2':(21,100),'ph':(7.0,7.65),'co2':(15,110)}
PRESETS=[
 dict(age=65,previous=1,current=2,duration=6,hr=102,rr=27,spo2=93,fio2=45,ph=7.33,co2=54),
 dict(age=58,previous=3,current=1,duration=14,hr=84,rr=18,spo2=97,fio2=30,ph=7.42,co2=39),
 dict(age=71,previous=2,current=3,duration=28,hr=96,rr=21,spo2=95,fio2=50,ph=7.36,co2=48)]
def validate(x):
    if not isinstance(x,dict) or set(x)!=set(SPECS):raise ValueError('检查输入字段')
    for k,(lo,hi) in SPECS.items():
        val=x[k]
        if type(val) not in (int,float) or not math.isfinite(val) or not lo<=val<=hi or (k!='ph' and int(val)!=val):
            raise ValueError('数值超出示例范围 '+k)
    if x['current']==0 and x['fio2']!=21:raise ValueError('无支持示例使用 21% 吸入氧浓度')
    return {k:int(v) if k!='ph' else float(v) for k,v in x.items()}

class Scenario(Inputs):
    """Synthetic history only. Reuse the unmodified original temporal batch adapter."""
    def __init__(self,x):
        x=validate(x)
        current=x['current'];prev=x['previous']; d=x['duration']
        t=72-d if prev!=current else 0
        s=np.where(np.arange(72)<t,prev,current)
        self.database='synthetic'
        self.frame=pd.DataFrame(dict(current_state=[current],cutoff_min=[4320.],physical_start_min=[0.]))
        def empty(*shape):return np.zeros((1,*shape),np.float32)
        a=self.arr={}
        v=a['numeric_values']=np.full((1,72,48),np.nan,np.float32)
        # Explicit, deterministic interpolation between a synthetic baseline and the requested observation.
        start=np.array([88,21,96,[21,32,40,45][prev],7.39,43],float)
        end=np.array([x[k] for k in ('hr','rr','spo2','fio2','ph','co2')],float)
        z=np.clip((np.arange(72)-t+1)/min(8,72-t),0,1)[:,None]
        vals=start*(1-z)+end*z
        vals[s==0,3]=21
        vals[:,3]/=100
        for j,k in enumerate((0,1,2,5,8,9)):
            if j<4:v[0,:,k]=vals[:,j]
            else:v[0,3::4,k]=vals[3::4,j]
        a['numeric_mask']=np.isfinite(v)
        a['numeric_age']=np.where(a['numeric_mask'],.5,np.nan).astype('float32')
        a['binary_active']=empty(72,26)
        a['background']=np.full((1,79),np.nan,np.float32)
        a['background'][0,:3]=[x['age'],1,int(x['age']==90)]
        u=a['support20']=empty(72,20)
        a['support_active']=np.ones((1,72),bool)
        a['support_summary66']=empty(66)
        e=a['event_tokens']=empty(64,24)
        a['event_active']=np.ones((1,64),bool)
        for i,state in enumerate(s):
            h=71.5-i
            u[0,i,[state,4,5,9,10+state]]=1
            u[0,i,14:17]=[h,h,np.log(2)]
            if t and i==t:u[0,i,17:19]=[current==2,prev==2]
            if i>=8:
                rec=e[0,i-8]
                rec[[[4,3,2,0][state],19+state]]=1
                rec[16:19]=[h,h,np.nan]
        a['dwell']=observed_dwell(u,a['support_active'],self.frame)
        a['action_tokens']=empty(8,35)
        a['action_active']=np.zeros((1,8),bool)
        if t:
            a['action_active'][0,0]=True
            act=a['action_tokens'][0,0]
            act[prev]=act[4+current]=1
            act[8:15]=[(current-prev)/3,d/72,min(d,8)/8,0,0,min(d,2)/2,min(max(d-2,0),6)/6]
            for j,k in enumerate((2,1,5,6,0,7,8,9,10,13)):
                left=v[0,t-8:t-2,k];right=v[0,t+2:t+8,k]
                if np.isfinite(left).any() and np.isfinite(right).any():
                    act[15+j]=np.nanmean(right)-np.nanmean(left)
                    act[25+j]=1

SHAPES=dict(current=(),sequence=(72,308),static=(158,),dwell=(3,),event_tokens=(64,24),event_active=(64,),action_tokens=(8,35),action_active=(8,))
class Engine:
    def __init__(self,folder=W):
        folder=Path(folder)
        weights=folder/'MVENT_TFMoE.pth'
        if folder.resolve()==W.resolve():
            check(folder/'THRESHOLDS.json','aa30d9d0ceb868fc3a9a2db0ea087f55caf3cf6d329412aed0a3dfbb7e8f9d53')
            check(folder/'MODEL.SEAL.json',read(folder/'THRESHOLDS.json')['model_seal_sha256'])
            meta=read(folder/'MODEL.SEAL.json')
            for f,sha in meta['files'].items():check(weights if f=='model.pt' else folder/f,sha)
        else:
            manifest=read(folder/'fold_fingerprints.json')
            for f in ['MVENT_TFMoE.pth','STATS.json','MODEL_CONFIG.json','THRESHOLDS.json']:check(folder/f,manifest['files'][f])
        self.sha=digest(weights)
        self.model=FirstTransitionModel(**read(folder/'MODEL_CONFIG.json'))
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.model.set_stage('locked')
        self.model.eval()
        self.count=sum(t.numel() for t in self.model.parameters())
        self.stats=read(folder/'STATS.json')
        self.thresholds={k:v['threshold'] for k,v in read(folder/'THRESHOLDS.json')['first_event_thresholds'].items()}
    def demo_batch(self,x):
        return Scenario(x).numpy_batch(np.array([0]),self.stats,'V145A_PATH',False)
    @torch.inference_mode()
    def predict(self,arrays):
        if set(arrays)!=set(SHAPES):raise ValueError('Expected exactly '+str(SHAPES))
        n=len(arrays['current'])
        if not 1<=n<=128:raise ValueError('Batch must contain 1 to 128 windows')
        b={}
        for k,shape in SHAPES.items():
            v=arrays[k]
            dtype=np.int64 if k=='current' else np.bool_ if k.endswith('_active') else np.float32
            if v.shape!=(n,*shape) or v.dtype!=dtype or not np.isfinite(v).all():raise ValueError('Invalid input '+k)
            b[k]=torch.as_tensor(v,device='cpu')
        out=self.model(b,True)
        results=[]
        for i in range(n):
            risk=out['risk_first'][i].numpy()
            joint=out['destination_cumulative'][i].numpy()
            cur=int(arrays['current'][i])
            if not (np.isfinite(joint).all() and np.allclose(joint.sum(1),risk,rtol=1e-9,atol=1e-10)
                    and np.all(np.diff(risk)>=0) and (joint[:,cur]==0).all() and np.all((risk>=0)&(risk<=1))):
                raise ValueError('Distribution check failed')
            cond=np.divide(joint,risk[:,None],out=np.zeros_like(joint),where=risk[:,None]>0)
            results.append(dict(sha256=self.sha,parameters=self.count,states=NAMES,current=cur,
                hourly_risk=risk.tolist(),hourly_joint=joint.tolist(),hourly_conditional=cond.tolist(),
                predicted_destination=int(joint[-1].argmax()) if risk[-1]>0 else None,
                thresholds=self.thresholds,alerts={k:bool(risk[-1]>=v) for k,v in self.thresholds.items()}))
        return results
    def demo(self,x):
        x=validate(x)
        r=self.predict(self.demo_batch(x))[0]
        return {**r,'synthetic':True,'input':x,'model':'V147 TEMPORAL / MVENT-TFMoE'}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,help='Prepared input tensors, NPZ, no pickle')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--weights',type=Path,default=W)
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    engine=Engine(args.weights)
    if args.test:
        for j,preset in enumerate(PRESETS):
            a=engine.demo(preset)
            expected=read(HERE/f'examples/example_{j+1}.json')
            for key in ('hourly_risk','hourly_joint','hourly_conditional'):
                np.testing.assert_allclose(a[key],expected[key],atol=3e-6,rtol=1e-5)
            assert a['alerts']==expected['alerts']
        print('PASS: 3 synthetic examples and all 24 hours')
    else:
        if args.input:
            with np.load(args.input,allow_pickle=False) as data:result=engine.predict(dict(data))
        else:result=engine.demo(PRESETS[0])
        js=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if args.output:args.output.write_text(js,encoding='utf8')
        else:print(js)

