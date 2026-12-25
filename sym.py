"""Same inputs, same net, two targets on 6-bit gene masks a,b (64 numbers):
   xor   : which genes differ (64 classes)        count : how many genes differ (7 classes)
   reg   : how many genes differ, as a number (squared error)
   usage: sym.py task frac wd steps seed [plant]"""
import numpy as np, sys, json, time
task=sys.argv[1]; frac=float(sys.argv[2]); wd=float(sys.argv[3]); steps=int(sys.argv[4]); seed=int(sys.argv[5]); plant=len(sys.argv)>6
n=64; width=256; lr=1e-3; rng=np.random.default_rng(seed)
A,B=np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); A=A.ravel();B=B.ravel()
pc=np.array([bin(k).count('1') for k in range(n)]); D=pc[A^B]
Y={'xor':A^B,'count':D,'reg':D,'ord':D}[task]; K={'xor':64,'count':7,'reg':1,'ord':6}[task]
T=(D[:,None]>=np.arange(1,7)[None,:]).astype(np.float32)   # ord targets: d>=k
X=np.zeros((n*n,2*n),np.float32); X[np.arange(n*n),A]=1; X[np.arange(n*n),n+B]=1
perm=rng.permutation(n*n); ntr=int(frac*n*n); tr=perm[:ntr]; te=perm[ntr:] if frac<1 else perm[:0]
W1=(rng.standard_normal((2*n,width))/np.sqrt(2*n)).astype(np.float32); W2=(rng.standard_normal((width,K))/np.sqrt(width)).astype(np.float32)
chi=np.array([[1-2*((a>>i)&1) for i in range(6)] for a in range(n)],np.float32)   # chi[a,i]=+1/-1
if plant:   # hand-built rule: 12 units give |chi_i(a)+chi_i(b)| = 2*[gene i equal], 1 constant unit; logit_k = s*(k*d - k^2/2)
    W1*=0.05; W2*=0.05; s=float(sys.argv[6]); c=np.sqrt(s)
    for i in range(6):
        for sg,h in ((1,2*i),(-1,2*i+1)): W1[:n,h]=sg*chi[:,i]*c; W1[n:,h]=sg*chi[:,i]*c; W2[h]=[-k/2*c for k in range(7)]
    W1[:,12]=c/2; W2[12]=[(6*k-k*k/2)*c for k in range(7)]
P=[W1,W2]; Mo=[np.zeros_like(w) for w in P]; V=[np.zeros_like(w) for w in P]; b1,b2,eps=0.9,0.98,1e-8
Had=np.array([[(-1)**bin(a&s).count('1') for s in range(n)] for a in range(n)],np.float32)   # Walsh characters
def fwd(Xb): H=np.maximum(Xb@P[0],0); return H,H@P[1]
def pred(idx):
    L=fwd(X[idx])[1]
    if task=='reg': return np.rint(L[:,0]).astype(int)
    if task=='ord': return (L>0).sum(1)
    return L.argmax(1)
def acc(idx): return float((pred(idx)==Y[idx]).mean()) if len(idx) else float('nan')
def loss(idx):
    L=fwd(X[idx])[1]
    if task=='reg': return float(((L[:,0]-Y[idx])**2).mean())
    if task=='ord': return float((np.logaddexp(0,L)-T[idx]*L).mean())
    L=L-L.max(1,keepdims=True); return float(-(L[np.arange(len(idx)),Y[idx]]-np.log(np.exp(L).sum(1))).mean())
def walsh():   # share of first-layer energy (a-half, non-constant part) on single-gene waves, and on the best single wave per unit
    E=(Had.T@P[0][:n])**2; E[0]=0; tot=E.sum()+1e-30; w1=E[[1,2,4,8,16,32]].sum()/tot
    act=np.linalg.norm(P[0],axis=0)*np.linalg.norm(P[1],axis=1); top=E.max(0)/(E.sum(0)+1e-30)
    return float(w1),float((top*act).sum()/act.sum())
norm=lambda: float(np.sqrt(sum((w**2).sum() for w in P)))
log=[]; Xt,Yt=X[tr],Y[tr]; t0=time.time()
def rec(t):
    w1,top=walsh(); log.append(dict(step=t,train=acc(tr),test=acc(te),loss=loss(tr),norm=norm(),w1=w1,top=top))
rec(0)
for t in range(1,steps+1):
    H,L=fwd(Xt)
    if task=='reg': G=2*(L-Yt[:,None])/ntr
    elif task=='ord': G=(1/(1+np.exp(-L))-T[tr])/ntr
    else:
        L=L-L.max(1,keepdims=True); G=np.exp(L); G/=G.sum(1,keepdims=True); G[np.arange(ntr),Yt]-=1; G/=ntr
    g2=H.T@G; g1=Xt.T@((G@P[1].T)*(H>0))
    for i,g in enumerate((g1,g2)):
        Mo[i]=b1*Mo[i]+(1-b1)*g; V[i]=b2*V[i]+(1-b2)*g*g
        P[i]-=lr*(Mo[i]/(1-b1**t))/(np.sqrt(V[i]/(1-b2**t))+eps)+lr*wd*P[i]
    if t%200==0: rec(t)
tag=f'{task}_f{frac}_wd{wd}_s{seed}'+('_plant' if plant else '')
bd=[]
if len(te):
    ok=pred(te)==Y[te]; bd=[round(float(ok[D[te]==d].mean()),3) for d in range(7)]
act=np.linalg.norm(P[0],axis=0)*np.linalg.norm(P[1],axis=1); alive=int((act>0.01*act.max()).sum())
json.dump(dict(log=log,by_dist=bd,alive=alive),open(f'log_{tag}.json','w'))
f=lambda k,th: next((r['step'] for r in log if r[k]>=th),None)
r=log[-1]
print(f'{tag}: train>=99% at {f("train",.99)}, test>=99% at {f("test",.99)} | final train {r["train"]:.3f} test {r["test"]:.3f} loss {r["loss"]:.2e} norm {r["norm"]:.1f} single-gene share {r["w1"]:.2f} one-wave share {r["top"]:.2f} active units {alive} | test by distance {bd} ({time.time()-t0:.0f}s)')
for q in log:
    if q['step'] in (0,200,1000,2000,5000,10000,20000,40000): print('   step %5d train %.3f test %.3f loss %.1e norm %6.1f w1 %.2f top %.2f'%(q['step'],q['train'],q['test'],q['loss'],q['norm'],q['w1'],q['top']))
