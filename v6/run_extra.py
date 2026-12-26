"""P6 (Chronicles against Samuel-Kings), source contrasts with controls, estimator comparison, register transfer, Isaiah 36-39."""
from core import *
import warnings,collections; warnings.filterwarnings('ignore')
from hebrew_names import SHARE
rng=np.random.default_rng(20261228)
print('--- P6 parallels'); V=pd.read_pickle(f'{H}/data/hebrew_verses.pkl'); fe=list(SHARE); sg=np.array(list(SHARE.values()),float)
def align(A,B,th=.5):
    df=collections.Counter(x for l in list(A.lex)+list(B.lex) for x in set(l)); idf={k:np.log(1+30000/v) for k,v in df.items()}; BS=[set(l) for l in B.lex]; inv=collections.defaultdict(list)
    for j,s in enumerate(BS):
        for x in s: inv[x].append(j)
    out=[]
    for i,l in enumerate(A.lex):
        s=set(l); sc=collections.Counter()
        if len(s)<4: continue
        for x in s:
            if df[x]<1500:
                for j in inv[x]: sc[j]+=idf[x]
        b=max(((sum(idf[x] for x in s&BS[j])/sum(idf[x] for x in s|BS[j]),j) for j,_ in sc.most_common(8)),default=(0,None))
        if b[0]>=th: out.append((i,b[1]))
    return out
def parallels(A,B,name,drop=(),th=.5):
    al=align(A,B,th); a=A.iloc[[x[0] for x in al]]; b=B.iloc[[x[1] for x in al]]; grp=(a.book+a.ch.astype(str)).values; U=sorted(set(grp)); G=np.array([grp==u for u in U],float); use=[f for f in fe if f not in drop]; s_=np.array([SHARE[f] for f in use],float)
    g=lambda d,j:G@d[[f'{f}|{j}' for f in use]].values.astype(float); la,lb=g(a,1),g(b,1); na,nb=la+g(a,0),lb+g(b,0); w=na*nb/np.maximum(na+nb,1); Df=np.where(w>0,la/np.maximum(na,1)-lb/np.maximum(nb,1),0)*w
    sd=np.sqrt((Df**2).sum(0)); ok=sd>0; z=np.where(ok,Df.sum(0)/np.where(ok,sd,1),0)*s_; S=rng.choice([-1,1],(20000,len(U))); nul=((S@Df)/np.where(ok,sd,1)*s_)[:,ok].mean(1) if ok.any() else np.zeros(20000)
    r=dict(verse_pairs=len(al),pericopes=len(U),informative=int(ok.sum()),as_predicted=int((z[ok]>0).sum()),mean_z=float(z[ok].mean()) if ok.any() else 0,p_one_sided=pval(nul,z[ok].mean()) if ok.any() else 1.0,
           features={f:dict(later=f'{int(la[:,i].sum())}/{int(na[:,i].sum())}',earlier=f'{int(lb[:,i].sum())}/{int(nb[:,i].sum())}',z=float(z[i])) for i,f in enumerate(use)})
    print(f"{name:<44}{r['verse_pairs']:>4} pairs {r['pericopes']:>3} pericopes  as predicted {r['as_predicted']}/{r['informative']}  p {r['p_one_sided']:.5f}"); return r
bk=lambda *n:V[V.book.isin(n)]; CH,SK=bk('Chronica_I','Chronica_II'),bk('Samuel_I','Samuel_II','Reges_I','Reges_II'); P={}
P['chronicles']=parallels(CH,SK,'Chronicles // Samuel-Kings'); print({f:(v['later'],v['earlier'],round(v['z'],1)) for f,v in P['chronicles']['features'].items()})
P['chronicles_no_david']=parallels(CH,SK,'  without the spelling of David',('david',)); P['chronicles_no_spelling']=parallels(CH,SK,'  without David or -yah(u)',('david','yah')); P['strict_overlap']=parallels(CH,SK,'  overlap .8, without David',('david',),.8)
P['samuel']=parallels(CH,bk('Samuel_I','Samuel_II'),'  Samuel only, without David',('david',)); P['kings']=parallels(CH,bk('Reges_I','Reges_II'),'  Kings only, without David',('david',))
I=bk('Jesaia'); J=bk('Jeremia'); PS=bk('Psalmi'); K2=bk('Reges_II'); P['placebo_isaiah']=parallels(K2,I[I.ch.between(36,39)],'placebo: 2 Kgs // Isa 36-39'); P['placebo_jer52']=parallels(K2,J[J.ch==52],'placebo: 2 Kgs // Jer 52'); P['placebo_ps18']=parallels(bk('Samuel_II'),PS[PS.ch==18],'placebo: 2 Sam 22 // Ps 18')
save('parallels',P)
print('--- source contrasts'); man,D=hebrew(); fc=[c for c in D if c.startswith('f_')]
def prep(X):                                                                      # standardized on the two groups only
    return standardize(X).values
def acc(X,lab,block):
    """Nearest centroid; everything (scaling included) learned without the held-out block."""
    hit=np.zeros(len(lab),bool)
    for te in folds(block):
        tr=np.setdiff1d(np.arange(len(lab)),te); 
        if len(set(lab[tr]))<2: hit[te]=False; continue
        mu,sd=X[tr].mean(0),X[tr].std(0); sd[sd==0]=1; A=(X[tr]-mu)/sd; B=(X[te]-mu)/sd; c=[A[lab[tr]==k].mean(0) for k in(0,1)]; hit[te]=(((B-c[1])**2).sum(1)<((B-c[0])**2).sum(1))==(lab[te]==1)
    return float(np.mean([hit[lab==k].mean() for k in(0,1)]))                      # balanced accuracy: chance is .50
def halves(X,rep=40):
    """What the same procedure gives for two halves of ONE source, cut at one point (order preserved)."""
    n=len(X); out=[]
    for c in np.unique(np.linspace(int(n*.3),int(n*.7),rep).astype(int)): lab=(np.arange(n)>=c).astype(int); out.append(acc(X,lab,np.arange(n)//5))
    return float(np.median(out)),float(np.max(out))
def contrast(a,b,name,ka='source',kb='source'):
    A,B=D[(D.unit==a)&(D.kind==ka)],D[(D.unit==b)&(D.kind==kb)]; X=np.vstack([A[fc].values,B[fc].values]); X=X[:,(X.std(0)>0)]; lab=np.r_[np.zeros(len(A),int),np.ones(len(B),int)]; n=len(lab); blk=np.r_[np.arange(len(A))//5,1000+np.arange(len(B))//5]
    loo=acc(X,lab,np.arange(n)); bl=acc(X,lab,blk); nul=[acc(X,rng.permutation(lab),np.arange(n)) for _ in range(200)]
    # block-shuffle null: runs of five neighbouring passages keep one label
    ub=np.unique(blk); lb=np.array([lab[blk==u][0] for u in ub]); nb=[]
    for _ in range(200): q=dict(zip(ub,rng.permutation(lb))); L_=np.array([q[u] for u in blk]); nb.append(acc(X,L_,blk) if len(set(L_))>1 else .5)
    ha,hb=(halves(A[fc].values[:,A[fc].std().values>0]) if len(A)>=20 else (None,None)),(halves(B[fc].values[:,B[fc].std().values>0]) if len(B)>=20 else (None,None))
    r=dict(n=[len(A),len(B)],balanced_acc_loo=loo,balanced_acc_blocked=bl,p_blocked=pval(nb,bl),null_blocked_median=float(np.median(nb)),within_first=ha,within_second=hb); print(f"{name:<30} n {len(A)}/{len(B)}  leave-one-out {loo:.2f}  blocked {bl:.2f} (null {np.median(nb):.2f}, p {r['p_blocked']:.3f})   one source cut in half: {ha[0]} / {hb[0]}",flush=True); return r
C={}
for nm,a,b,ka,kb in(('P vs JE','P','JE','source','source'),('D vs P','D','P','source','source'),('D vs JE','D','JE','source','source'),('H vs P in Leviticus','Lev_H','Lev_P','source','source'),('D code vs frame','D_code','D_frame','source','source'),('Jeremiah prose vs oracles','Jer_prose','Jer_oracle','source','dated'),('Isaiah 1-39 vs 40-55','Isaiah_1','Isaiah_2','dated','dated'),('Isaiah 40-55 vs 56-66','Isaiah_2','Isaiah_3','dated','dated'),('Isaiah 40-55 vs Ezekiel','Isaiah_2','Ezekiel','dated','dated'),('Chronicles vs Nehemiah','Chronicles','Nehemiah','dated','dated')): C[nm]=contrast(a,b,nm,ka,kb)
PRO=[u for u in dict.fromkeys(D[D.kind=='dated'].unit) if man[u]['genre']=='prophecy']; Q=D[(D.kind=='dated')&D.unit.isin(PRO)]; Zq=standardize(Q[fc]).values; dt=Q.unit.map(lambda u:-man[u]['date_bce']).values; bks=Q.unit.values; yb=np.array([-man[u]['date_bce'] for u in PRO])
def bookacc(l):
    lab=np.array([l[u] for u in bks]); out=[]
    for u in PRO:
        te=bks==u; c=[np.mean([Zq[bks==w].mean(0) for w in PRO if w!=u and l[w]==k],0) for k in(0,1)]; m=Zq[te].mean(0); out.append((((m-c[1])**2).sum()<((m-c[0])**2).sum())==(l[u]==1))
    return np.mean(out)
l0={u:int(-man[u]['date_bce']>=-586) for u in PRO}; ob=bookacc(l0); nl=[bookacc(dict(zip(PRO,rng.permutation(list(l0.values()))))) for _ in range(1000)]; C['pre- vs post-586 prophecy, whole books held out']=dict(books_correct=float(ob),p=pval(nl,ob),null_median=float(np.median(nl))); print('pre/post-586, whole books held out',C['pre- vs post-586 prophecy, whole books held out']); save('source_contrasts',C)
print('--- estimators, random direction'); spec,MG,GD,GZ=greek(); yg=spec.date_ce.values.astype(float); hist=spec.genre.values=='prose_history'; MH=means(Zq,bks,PRO)
def pls(M,Y,k=3):
    B,n=Y.shape; M=np.broadcast_to(M,(B,)+M.shape[-2:]); P=np.empty((B,n))
    for i in range(n):
        t=np.delete(np.arange(n),i); X=M[:,t]; xm=X.mean(1,keepdims=True); X=X-xm; ym=Y[:,t].mean(1,keepdims=True); r=Y[:,t]-ym; x=M[:,i:i+1]-xm; pr=np.zeros(B)
        for _ in range(k):
            w=np.einsum('bnp,bn->bp',X,r); w/=np.linalg.norm(w,axis=1,keepdims=True)+1e-12; s=np.einsum('bnp,bp->bn',X,w); ss=(s**2).sum(1,keepdims=True)+1e-12; q=(s*r).sum(1)/ss[:,0]; pl=np.einsum('bnp,bn->bp',X,s)/ss; ts=np.einsum('bp,bp->b',x[:,0],w); pr+=ts*q; X=X-s[:,:,None]*pl[:,None,:]; r=r-s*q[:,None]; x=x-ts[:,None,None]*pl[:,None,:]
        P[:,i]=pr
    return P                                                                      # already relative to the training mean
def knn(M,Y,k=3):
    B,n=Y.shape; M=np.broadcast_to(M,(B,)+M.shape[-2:]); G=np.einsum('bip,bjp->bij',M,M); d=np.einsum('bii->bi',G); d=d[:,:,None]+d[:,None,:]-2*G; d[:,range(n),range(n)]=np.inf; ix=np.argsort(d,2)[:,:,:k]; return np.take_along_axis(np.broadcast_to(Y[:,None,:],(B,n,n)),ix,2).mean(2)-(Y.sum(1,keepdims=True)-Y)/(n-1)
def cwc(M,Y):
    B,n=Y.shape; M=np.broadcast_to(M,(B,)+M.shape[-2:]); P=np.empty((B,n))
    for i in range(n):
        t=np.delete(np.arange(n),i); X=M[:,t]; m=X.mean(1,keepdims=True); s=X.std(1,keepdims=True)+1e-9; r=(Y[:,t]-Y[:,t].mean(1,keepdims=True)); w=np.einsum('bnp,bn->bp',(X-m)/s,r/(r.std(1,keepdims=True)*(n-1))); P[:,i]=(((M[:,i:i+1]-m)/s)[:,0]*w).sum(1)
    return P
def wrap(f): return lambda M,Y:np.concatenate([np.atleast_1d(spearman(f(M if np.ndim(M)==2 else M[i:i+100],Y[i:i+100]),Y[i:i+100])) for i in range(0,len(Y),100)])
E={}; rid=lambda M,Y:centered_cv(M@np.swapaxes(M,-1,-2),Y,np.arange(Y.shape[1]))
for nm,f in(('ridge',rid),('partial least squares',pls),('nearest neighbours',knn),('correlation-weighted composite',cwc)):
    for co,M_,y_ in(('Greek history',MG[hist],yg[hist]),('Hebrew prophecy',MH,yb.astype(float))):
        F,_=planted(M_,y_,[0,.25,.5,.75,1,1.25,1.5,2,2.5,3],wrap(f),lambda r,q=M_.shape[1]:unit(r.normal(size=q)),200,rng,null_reps=1000); F['floor']=floor_of(F['detection']); Yp=permuted(y_,1000,rng); o=float(wrap(f)(M_,y_[None])[0]); F['real']=o; F['p_real']=pval(wrap(f)(M_,Yp),o); E[f'{nm} | {co}']=F; print(f"{nm:<32}{co:<16} floor {F['floor']}   real data rho {o:+.2f} p {F['p_real']:.3f}",flush=True)
save('estimators',E)
print('--- register transfer (Greek)'); reg=spec.register.values; K=MG@MG.T; T={}
def fit_predict(t,j,yy):
    Kt=K[np.ix_(t,t)]; Kc=Kt-Kt.mean(1,keepdims=True)-Kt.mean(0,keepdims=True)+Kt.mean(); w,V_=np.linalg.eigh(Kc); w=np.maximum(w,0); yc=yy-yy.mean(); q=V_.T@yc; L=[(((yc-V_@(w/(w+l)*q))/(1-(V_**2@(w/(w+l)))-1/len(t)))**2).mean() for l in LAM]; l=LAM[int(np.argmin(L))]; al=V_@(q/(w+l)); kj=K[np.ix_(j,t)]; return (kj-kj.mean(1,keepdims=True)-(Kt.mean(0)-Kt.mean()))@al
for a in('Classical','Koine','Atticizing'):
    for b in('Classical','Koine','Atticizing'):
        if a!=b: s,t=np.where(reg==a)[0],np.where(reg==b)[0]; pr=fit_predict(s,t,yg[s]); o=spearman(pr,yg[t]); T[f'{a} -> {b}']=dict(spearman=o,p=pval([spearman(pr,rng.permutation(yg[t])) for _ in range(2000)],o),n=[len(s),len(t)]); print(f'{a} -> {b}',round(o,2),round(T[f"{a} -> {b}"]["p"],3))
save('register_transfer',T)
print('--- Isaiah 36-39: how each passage of Isaiah 1-39 sits against prophecy and narrative'); X=D[(D.kind=='dated')]; Z=standardize(X[fc]).values; u=X.unit.values; cP=np.mean([Z[u==w].mean(0) for w in PRO if w!='Isaiah_1'],0); cN=np.mean([Z[u==w].mean(0) for w in('Ezra','Nehemiah','Esther','Chronicles')],0); m=u=='Isaiah_1'; sc=((Z[m]-cP)**2).sum(1)**.5-((Z[m]-cN)**2).sum(1)**.5; ch=X.chapter.values[m]
top=sorted(zip(sc,ch),reverse=True)[:6]; print('most narrative-like passages begin in chapters',[(int(c),round(float(s),1)) for s,c in top]); save('isaiah',dict(chapter_start=[int(c) for c in ch],narrative_minus_prophecy=[float(s) for s in sc]))
