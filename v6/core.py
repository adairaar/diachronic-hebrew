"""
Shared statistics.  Everything the paper claims goes through these functions.

Dates are CE (BCE negative), so later is larger.  A text is represented by the mean of its passages' standardized
features.  The estimator is ridge regression with an unpenalized intercept and the penalty chosen by leave-one-out
squared error INSIDE each training fold.
"""
import json,os,numpy as np,pandas as pd
from scipy.stats import rankdata
H=os.path.dirname(os.path.abspath(__file__)); LAM=np.logspace(-2,6,25)
def spearman(a,b):
    a,b=np.atleast_2d(rankdata(a,axis=-1)),np.atleast_2d(rankdata(b,axis=-1)); return pearson(a,b)
def pearson(a,b):
    a,b=np.atleast_2d(np.asarray(a,float)),np.atleast_2d(np.asarray(b,float)); a=a-a.mean(-1,keepdims=True); b=b-b.mean(-1,keepdims=True)
    d=np.sqrt((a**2).sum(-1)*(b**2).sum(-1)); r=np.divide((a*b).sum(-1),d,out=np.zeros(np.broadcast(a[:,0],b[:,0]).shape),where=d>1e-12); return r if r.size>1 else float(r[0])
def pval(null,obs): return (1+np.sum(np.asarray(null)>=obs-1e-12))/(len(null)+1)
def folds(groups):
    g=np.asarray(groups); return [np.where(g==u)[0] for u in dict.fromkeys(g)]
def ridge_cv(M,Y,groups):
    """Held-out predictions.  M: n x p, or B x n x p (one matrix per row of Y).  Y: B x n.  Returns B x n."""
    Y=np.atleast_2d(np.asarray(Y,float)); M=np.asarray(M,float); K=M@np.swapaxes(M,-1,-2); return kernel_cv(K,Y,groups)
def centered_cv(K,Y,groups):
    """Held-out prediction minus the training mean.  A model that has learned nothing then scores 0 on average, not -1."""
    Y=np.atleast_2d(np.asarray(Y,float)); P=kernel_cv(K,Y,groups); g=np.asarray(groups); B=np.empty_like(Y)
    for te in folds(g): B[:,te]=np.delete(Y,te,1).mean(1,keepdims=True)
    return P-B
def kernel_cv(K,Y,groups):
    Y=np.atleast_2d(Y); B,n=Y.shape; single=K.ndim==2; P=np.empty_like(Y,dtype=float)
    for te in folds(groups):
        tr=np.setdiff1d(np.arange(n),te); m=len(tr); y=Y[:,tr]; mu=y.mean(1,keepdims=True); yc=y-mu
        Kt=K[...,tr[:,None],tr]; r=Kt.mean(-1,keepdims=True); Kc=Kt-r-np.swapaxes(r,-1,-2)+Kt.mean((-1,-2),keepdims=True)
        w,V=np.linalg.eigh(Kc); w=np.maximum(w,0); q=(yc@V) if single else np.einsum('bi,bij->bj',yc,V)                 # B x m
        s=w[...,None,:]/(w[...,None,:]+LAM[:,None])                                                                    # (B) x L x m
        h=np.einsum('...ij,...lj->...li',V**2,s)+1/m                                                                   # leverages
        fit=np.einsum('bj,...lj,...ij->bli',q,s,V) if single else np.einsum('bj,blj,bij->bli',q,s,V)
        e=((yc[:,None,:]-fit)/(1-(h if single is False else h[None])))**2; l=LAM[e.mean(-1).argmin(1)]
        a=q/((w if not single else w[None])+l[:,None]); al=(a@V.T) if single else np.einsum('bj,bij->bi',a,V)         # dual weights
        kt=K[...,te[:,None],tr]; kc=kt-kt.mean(-1,keepdims=True)-(Kt.mean(-2,keepdims=True)-Kt.mean((-1,-2),keepdims=True))
        P[:,te]=mu+(al@kc.T if single else np.einsum('bi,bti->bt',al,kc))
    return P
def permuted(y,m,rng,blocks=None):
    y=np.asarray(y,float); b=np.zeros(len(y)) if blocks is None else pd.factorize(np.asarray(blocks))[0]; out=np.empty((m,len(y)))
    for k in range(m):
        for g in np.unique(b): i=np.where(b==g)[0]; out[k,i]=y[rng.permutation(i)]
    return out
def evaluate(M,y,groups=None,blocks=None,perms=1000,seed=0,null=True):
    """The standard report: held-out error, both correlations, the training-mean baseline, and permutation tests."""
    y=np.asarray(y,float); n=len(y); groups=np.arange(n) if groups is None else np.asarray(groups); rng=np.random.default_rng(seed); K=M@M.T; p=kernel_cv(K,y,groups)[0]
    base=np.array([y[groups!=groups[i]].mean() for i in range(n)])
    r=dict(n=n,groups=len(set(groups)),span=float(np.ptp(y)),mae=float(np.abs(p-y).mean()),baseline_mae=float(np.abs(base-y).mean()),spearman=spearman(p,y),pearson=pearson(p,y))
    if null:
        Y=permuted(y,perms,rng,blocks); Q=kernel_cv(K,Y,groups); s,pe=spearman(Q,Y),pearson(Q,Y); cs=spearman(centered_cv(K,Y,groups),Y); co=spearman(p-base,y)
        r.update(perms=perms,null_spearman_median=float(np.median(s)),null_spearman_95=float(np.quantile(s,.95)),p_spearman=pval(s,r['spearman']),null_pearson_median=float(np.median(pe)),p_pearson=pval(pe,r['pearson']),centered_spearman=float(co),p_centered=pval(cs,co),null_centered_median=float(np.median(cs)))
    return r,p
def standardize(X):
    X=X.loc[:,(X.std()>0)&(X.isna().mean()<.2)]; X=X.fillna(X.median()); return (X-X.mean())/X.std()
def means(Z,text,order): return np.vstack([Z[text==t].mean(0) for t in order])
def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def planted(M,y,amps,stat,direction,reps,rng,groups=None,null_reps=2000):
    """Detection rate for a planted change of `a` passage-SDs per century along `direction(rng)`.
    Real dates are permuted away first.  stat(M[B,n,p] or M[n,p], Y[B,n]) -> B.  Threshold: 95th percentile with nothing planted."""
    n=len(y); null=stat(M,permuted(y,null_reps,rng)); thr=float(np.quantile(null,.95)); out={}
    for a in amps:
        Y=permuted(y,reps,rng); D=np.stack([direction(rng) for _ in range(reps)]); c=(Y-Y.mean(1,keepdims=True))/100
        out[a]=np.concatenate([stat(M[None]+a*c[i:i+50,:,None]*D[i:i+50,None,:],Y[i:i+50]) for i in range(0,reps,50)])
    return dict(threshold=thr,null_median=float(np.median(null)),detection={str(a):float((v>thr).mean()) for a,v in out.items()},median={str(a):float(np.median(v)) for a,v in out.items()},
                quantiles={str(a):[float(x) for x in np.quantile(v,[.025,.975])] for a,v in out.items()}),out
def floor_of(det):
    a=[float(x) for x in det]; d=list(det.values())
    for i in range(len(a)):
        if d[i]>=.8: return a[i] if i==0 else a[i-1]+(a[i]-a[i-1])*(.8-d[i-1])/(d[i]-d[i-1])
    return None
def amplitude_interval(quant,obs):
    """Amplitudes under which the observed correlation is unremarkable (95% test inversion)."""
    ok=[float(a) for a,(lo,hi) in quant.items() if lo<=obs<=hi]; return [min(ok),max(ok)] if ok else None
def save(name,obj):
    os.makedirs(f'{H}/results',exist_ok=True); json.dump(obj,open(f'{H}/results/{name}.json','w'),indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o)); print('->',name)
# ---------------------------------------------------------------- data
def greek():
    spec=pd.DataFrame(json.load(open(f'{H}/corpus/greek_corpus.json'))).set_index('id'); D=pd.read_csv(f'{H}/data/greek_passages.csv.gz'); Z=standardize(D.iloc[:,3:])
    return spec,means(Z.values,D.text.values,spec.index),D,Z
def greek_raw():
    import collections,sys; sys.argv=[sys.argv[0],'','']; sys.path.insert(0,f'{H}/corpus'); import build_greek as b
    out={}
    for t in json.load(open(f'{H}/corpus/greek_corpus.json')):
        S=[l.split() for l in open(f"{H}/corpus/greek_texts/{t['id']}.txt")]; out[t['id']]=b.named(S,[w for s in S for w in s])
    return pd.DataFrame(out).T
GREEK_INDEX=dict(n_opt=-1,f_tt=-1,n_prt=-1,n_men=-1,n_inf=-1,f_hina=1,f_eis=1,f_kai=1,f_thelo=1)
def hebrew(kind='dated'):
    man={t['id']:t for s in('training','holdouts') for t in json.load(open(f'{H}/corpus/hebrew_corpus.json'))[s]}
    D=pd.read_csv(f'{H}/data/hebrew_passages.csv.gz'); D=D.copy(); return man,D
if __name__=='__main__':                                                     # self-test against a direct implementation
    rng=np.random.default_rng(0); n,p=15,40; M=rng.normal(size=(n,p)); y=rng.normal(size=n); g=np.array([0,0,1,2,3,3,4,5,6,7,8,9,10,11,12])
    def slow():
        out=np.empty(n)
        for te in folds(g):
            tr=np.setdiff1d(np.arange(n),te); f=lambda A,b,l:(lambda c,xm,ym:(xm,ym,c))(np.linalg.solve((A-A.mean(0)).T@(A-A.mean(0))+l*np.eye(p),(A-A.mean(0)).T@(b-b.mean())),A.mean(0),b.mean())
            def err(l):
                e=0
                for i in tr:
                    t=tr[tr!=i]; xm,ym,c=f(M[t],y[t],l); e+=(y[i]-ym-(M[i]-xm)@c)**2
                return e
            l=min(LAM,key=err); xm,ym,c=f(M[tr],y[tr],l); out[te]=ym+(M[te]-xm)@c
        return out
    a=kernel_cv(M@M.T,y,g)[0]; b=slow(); Y=np.stack([y,-y]); MM=np.stack([M,M+1]); d=kernel_cv(MM@np.swapaxes(MM,1,2),Y,g)
    c=centered_cv(M@M.T,y,g)[0]; assert abs((a-c)[0]-y[2:].mean())<1e-9; print('against slow code: max diff',np.abs(a-b).max(),'| batched:',np.abs(d[0]-a).max(),np.abs(d[1]+a).max()); assert np.abs(a-b).max()<1e-6 and np.abs(d[1]+a).max()<1e-6
