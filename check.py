from experiment import *
for seed in (11,22,33):
    g=t.Generator().manual_seed(1000+seed)
    ref=moons(1024,g).numpy()
    z=t.randn(1024,2,generator=g)
    y=moons(1024,g).numpy()
    print(seed,(kernel(y,y)+kernel(ref,ref)-2*kernel(y,ref)).mean(),np.quantile(np.linalg.norm(ref,axis=1),.95))
    for method in ('DDIM','FM','DDIM-Q','FM-Q'):
        net=Net()
        net.load_state_dict(t.load(out/(method.split('-')[0]+str(seed)+'.pt'),weights_only=True))
        path=sample(net.eval(),z,grid(method,8),True)
        if seed==11: np.testing.assert_allclose(path,np.load(out/f'{method}_8.npy'))
        print(method,grid(method,8)[0][2],np.linalg.norm(np.diff(path,axis=0)[0],axis=1).mean(),np.linalg.norm(np.diff(path,axis=0),axis=2).sum(0).mean())
