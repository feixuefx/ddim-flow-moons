"""Paired two-moons experiment. Run from this directory."""
import math,time,csv,platform
from pathlib import Path
import torch as t
import numpy as np
from torch import nn
from scipy.spatial.distance import cdist
t.set_num_threads(2)
out=Path('results')
out.mkdir(exist_ok=True)
angle=1.55
def moons(n,g):
    a=t.rand(n,generator=g)*math.pi
    b=t.randint(2,(n,),generator=g).float()
    x=t.stack([a.cos()*(1-2*b)+b-.5,a.sin()*(1-2*b)+.5*b-.25],1)
    return (x+.06*t.randn(n,2,generator=g))/t.tensor([.87,.5])
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.freq=math.pi*t.tensor([1.,2.,4.,8.])
        self.net=nn.Sequential(nn.Linear(11,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,s):
        a=s*self.freq
        return self.net(t.cat([x,s,a.sin(),a.cos()],1))
def train(seed,fm):
    t.manual_seed(seed)
    net=Net()
    opt=t.optim.Adam(net.parameters(),lr=.002)
    g=t.Generator().manual_seed(seed+100)
    losses=[]
    start=time.perf_counter()
    for i in range(4000):
        if i==3200: opt.param_groups[0]['lr']=.0005
        x=moons(256,g)
        z=t.randn(256,2,generator=g)
        s=t.rand(256,1,generator=g)
        if fm:
            u,y=(1-s)*z+s*x,x-z
        else:
            a=angle*(1-s)
            u,y=a.cos()*x+a.sin()*z,z
        loss=(net(u,s)-y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    name=('FM' if fm else 'DDIM')+str(seed)
    print(name,time.perf_counter()-start,np.mean(losses[-200:]),flush=True)
    t.save(net.state_dict(),out/(name+'.pt'))
    np.savetxt(out/(name+'.txt'),losses)
    return net.eval()
def grid(method,k):
    s=np.linspace(0,1,k+1)
    if method.endswith('Q'): s=s**2
    steps=[]
    for u,v in zip(s,s[1:]):
        a,b=angle*(1-u),angle*(1-v)
        p=math.cos(b)/math.cos(a)
        steps.append((float(u),1. if method.startswith('FM') else p,
                      float(v-u) if method.startswith('FM') else math.sin(b)-p*math.sin(a)))
    return steps
@t.inference_mode()
def sample(net,z,steps,trace=False):
    x=z
    path=[x]
    for s,p,q in steps:
        x=p*x+q*net(x,x.new_full((len(x),1),s))
        if trace: path.append(x)
    return t.stack(path).numpy() if trace else x.numpy()
def kernel(x,y):
    d=cdist(x,y,'sqeuclidean')
    return np.array([np.exp(-d/(2*h*h)).mean() for h in (.2,.5,1.)])
def main():
    print(platform.platform(),t.__version__,np.__version__,sum(p.numel() for p in Net().parameters()),flush=True)
    with open(out/'scores.csv','w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['seed','method','nfe','ms','mmd2','h02','h05','h10','radius95'])
        for seed in (11,22,33):
            dd,fm=train(seed,False),train(seed,True)
            g=t.Generator().manual_seed(1000+seed)
            ref=moons(1024,g).numpy()
            z=t.randn(1024,2,generator=g)
            base=kernel(ref,ref)
            if seed==11: np.save(out/'ref.npy',ref)
            for k in (1,2,4,8,16,32,64):
                for m in ('DDIM','FM','DDIM-Q','FM-Q'):
                    net=fm if m.startswith('FM') else dd
                    steps=grid(m,k)
                    path=sample(net,z,steps,True)
                    if seed==11: np.save(out/f'{m}_{k}.npy',path)
                    for _ in range(3): sample(net,z,steps)
                    times=[]
                    for _ in range(15):
                        start=time.perf_counter()
                        x=sample(net,z,steps)
                        times.append(1000*(time.perf_counter()-start))
                    err=base+kernel(x,x)-2*kernel(x,ref)
                    w.writerow([seed,m,k,np.median(times),err.mean(),*err,np.quantile(np.linalg.norm(x,axis=1),.95)])
                    file.flush()
if __name__=='__main__': main()
