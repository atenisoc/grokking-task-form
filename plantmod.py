"""Plant a hand-built Fourier rule for (a+b) mod p into the same MLP and train on under weight decay.
   usage: plantmod.py p frac wd steps seed scale nfreq"""
import numpy as np, sys, time, json
p=int(sys.argv[1]); frac=float(sys.argv[2]); wd=float(sys.argv[3]); steps=int(sys.argv[4]); seed=int(sys.argv[5]); s=float(sys.argv[6]); nf=int(sys.argv[7])
width=256; lr=1e-3; rng=np.random.default_rng(seed)
A,B=np.meshgrid(np.arange(p),np.arange(p),indexing='ij'); A=A.ravel();B=B.ravel();Y=(A+B)%p
X=np.zeros((p*p,2*p),np.float32); X[np.arange(p*p),A]=1; X[np.arange(p*p),p+B]=1
perm=rng.permutation(p*p); ntr=int(frac*p*p); tr,te=perm[:ntr],perm[ntr:]
W1=(rng.standard_normal((2*p,width))/np.sqrt(2*p)).astype(np.float32)*0.05; W2=(rng.standard_normal((width,p))/np.sqrt(width)).astype(np.float32)*0.05
# rule: for frequency w and phase phi, two units +/-ReLU(cos(w a+phi)+cos(w b+phi)); output weight cos(w c - 2 phi)
m=8; freqs=rng.choice(np.arange(1,p//2+1),nf,replace=False); h=0; c=np.sqrt(s); x=np.arange(p)
for w in freqs:
    for j in range(m):
        phi=np.pi*j/m
        for sg in (1,-1):
            W1[:p,h]=sg*np.cos(2*np.pi*w*x/p+phi)*c; W1[p:,h]=sg*np.cos(2*np.pi*w*x/p+phi)*c
            W2[h]=np.cos(2*np.pi*w*x/p+2*phi)*c/nf; h+=1
P=[W1,W2]; M=[np.zeros_like(q) for q in P]; V=[np.zeros_like(q) for q in P]; b1,b2,eps=0.9,0.98,1e-8
def fwd(Xb): H=np.maximum(Xb@P[0],0); return H,H@P[1]
def acc_loss(idx):
    _,L=fwd(X[idx]); L=L-L.max(1,keepdims=True); lp=L-np.log(np.exp(L).sum(1,keepdims=True))
    return float((L.argmax(1)==Y[idx]).mean()), float(-lp[np.arange(len(idx)),Y[idx]].mean())
def fm():
    F=np.abs(np.fft.rfft(P[0][:p],axis=0))[1:]**2; return float(F.max(0).sum()/(F.sum()+1e-30))
norm=lambda: float(np.sqrt((P[0]**2).sum()+(P[1]**2).sum()))
log=[]; Xt,Yt=X[tr],Y[tr]; t0=time.time()
def rec(t): a1,l1=acc_loss(tr); a2,l2=acc_loss(te); log.append(dict(step=t,train=a1,test=a2,loss=l1,norm=norm(),fourier=fm()))
rec(0)
for t in range(1,steps+1):
    H,L=fwd(Xt); L=L-L.max(1,keepdims=True); Pm=np.exp(L); Pm/=Pm.sum(1,keepdims=True); Pm[np.arange(ntr),Yt]-=1; Pm/=ntr
    g2=H.T@Pm; g1=Xt.T@((Pm@P[1].T)*(H>0))
    for i,g in enumerate((g1,g2)):
        M[i]=b1*M[i]+(1-b1)*g; V[i]=b2*V[i]+(1-b2)*g*g
        P[i]-=lr*(M[i]/(1-b1**t))/(np.sqrt(V[i]/(1-b2**t))+eps)+lr*wd*P[i]
    if t%100==0: rec(t)
json.dump(log,open(f'logmod_p{p}_s{seed}_scale{s}_nf{nf}.json','w'))
r=log[-1]; print(f'p={p} planted scale={s} nfreq={nf} units={h}: start test {log[0]["test"]:.3f} loss {log[0]["loss"]:.1e} norm {log[0]["norm"]:.1f} | final test {r["test"]:.3f} loss {r["loss"]:.1e} norm {r["norm"]:.1f} fourier {r["fourier"]:.2f} ({time.time()-t0:.0f}s)')
for q in log:
    if q['step'] in (0,100,500,1000,2000,5000,10000): print('   step %5d train %.3f test %.3f loss %.1e norm %6.1f fourier %.2f'%(q['step'],q['train'],q['test'],q['loss'],q['norm'],q['fourier']))
