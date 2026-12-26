"""Analyses the article needs beyond run_greek, run_hebrew and run_extra.  Definitions: last section of PLAN.md.  Writes results/paper.json."""
from core import *
import warnings,itertools; warnings.filterwarnings('ignore')
rng=np.random.default_rng(20261229); man,D=hebrew(); fc=[c for c in D if c.startswith('f_')]; out={}; GA=json.load(open(f'{H}/results/greek_floor.json'))['amplitude_equal']
dt={u:-float(m['date_bce']) for u,m in man.items()}
# ---------------------------------------------------------------- one ruler: whole books and sources, no overlaps
base=D[((D.kind=='dated'))|((D.kind=='source')&D.unit.isin(['P','JE','D','Joshua','Judges','Samuel','Kings','Jer_prose']))]; keep=base[fc].std()>0; mu,sd=base[fc].mean()[keep],base[fc].std()[keep]
Z=((D[fc].loc[:,keep]-mu)/sd).values; idx=lambda u,k=None:np.concatenate([np.where((D.unit==x)&(D.kind.isin(['dated','source'])))[0] for x in ([u] if isinstance(u,str) else u)])
def runs(i):
    """Neighbouring passages in runs of up to five, never fewer than four runs where the text allows it."""
    n=len(i); L=max(1,min(5,n//4)); return np.arange(n)//L
def dist(a,b,reps=1000):
    A,B=Z[a],Z[b]; ra,rb=runs(a),runs(b)
    def part(X,r): k=np.unique(r); w=np.array([(r==q).sum() for q in k],float); m=np.vstack([X[r==q].mean(0) for q in k]); c=(w[:,None]*m).sum(0)/w.sum(); K=len(k); v=((w[:,None]/w.sum())**2*(m-c)**2).sum()*K/(K-1) if K>1 else np.nan; return c,v,m,w
    ca,va,ma,wa=part(A,ra); cb,vb,mb,wb=part(B,rb); raw=((ca-cb)**2).sum(); d=raw-va-vb; bs=[]
    for _ in range(reps):
        i,j=rng.integers(len(wa),size=len(wa)),rng.integers(len(wb),size=len(wb)); x=(wa[i,None]*ma[i]).sum(0)/wa[i].sum(); z=(wb[j,None]*mb[j]).sum(0)/wb[j].sum(); bs.append(((x-z)**2).sum()-2*(va+vb))          # resampling adds the noise once more
    f=lambda v:float(np.sqrt(max(v,0))); return dict(n=[len(a),len(b)],distance=f(d),ci95=[f(q) for q in np.quantile(bs,[.025,.975])],raw=f(raw),noise=f(va+vb))
PRO=[u for u in dict.fromkeys(D[D.kind=='dated'].unit) if man[u]['genre']=='prophecy']; pre=[u for u in PRO if dt[u]<-586]; post=[u for u in PRO if dt[u]>=-586]; DTR=['Joshua','Judges','Samuel','Kings']
R={}
for nm,a,b in(('P vs JE','P','JE'),('D vs P','D','P'),('D vs JE','D','JE'),('Joshua-Kings vs JE',DTR,'JE'),('H vs P in Leviticus','Lev_H','Lev_P'),('D code vs frame','D_code','D_frame'),('Jeremiah prose vs oracles','Jer_prose','Jer_oracle'),('Isaiah 1-39 vs 40-55','Isaiah_1','Isaiah_2'),('Isaiah 40-55 vs 56-66','Isaiah_2','Isaiah_3'),('Isaiah 1-39 vs 56-66','Isaiah_1','Isaiah_3'),('Isaiah 40-55 vs Ezekiel','Isaiah_2','Ezekiel'),('Chronicles vs Samuel-Kings','Chronicles',['Samuel','Kings']),('prophecy before vs after 586',pre,post)):
    R[nm]=dist(idx(a),idx(b)); print(f"{nm:<32}{R[nm]['n']}  {R[nm]['distance']:.1f} ({R[nm]['ci95'][0]:.1f} to {R[nm]['ci95'][1]:.1f})  raw {R[nm]['raw']:.1f} noise {R[nm]['noise']:.1f}")
w=lambda g:np.average([dt[u] for u in g],weights=[len(idx(u)) for u in g]); R['prophecy before vs after 586']['years_between_group_means']=float(w(post)-w(pre)); print('years between the two prophetic groups',w(post)-w(pre)); out['one_ruler']=R
big=[u for u in PRO if len(idx(u))>=4]; prs=list(itertools.combinations(big,2)); d=np.array([dist(idx(a),idx(b),1)['distance'] for a,b in prs]); yy=np.array([dt[u] for u in big])
def stat(y): q=dict(zip(big,y)); e=np.array([abs(q[a]-q[b]) for a,b in prs]); c=np.array([(q[a]<-586)!=(q[b]<-586) for a,b in prs]); return spearman(d,e),d[c].mean()-d[~c].mean(),d[c].mean(),d[~c].mean(),int(c.sum())
o=stat(yy); N=np.array([stat(rng.permutation(yy))[:2] for _ in range(5000)]); out['book_pairs']=dict(books=big,pairs=len(prs),cross_era=o[4],mean_cross=float(o[2]),mean_same=float(o[3]),rho_with_years=float(o[0]),p_rho=pval(N[:,0],o[0]),p_difference=pval(N[:,1],o[1]),distances={f'{a} / {b}':[float(x),abs(dt[a]-dt[b])] for (a,b),x in zip(prs,d)}); print({k:v for k,v in out['book_pairs'].items() if k!='distances'})
# ---------------------------------------------------------------- dates wrong
P=D[(D.kind=='dated')&D.unit.isin(PRO)]; ZP=standardize(P[fc]); M=means(ZP.values,P.unit.values,PRO); y=np.array([dt[u] for u in PRO]); n=len(y); gr=np.arange(n); rid=lambda m,Y:np.atleast_1d(spearman(kernel_cv(m@np.swapaxes(m,-1,-2),Y,gr),Y)); thr=float(np.quantile(rid(M,permuted(y,2000,rng)),.95)); AMP=[.81,1,1.5,2,2.5,3,4,5]
def wrong(f,reps=400):
    r={}
    for a in AMP:
        h=[]
        for _ in range(0,reps,50):
            Y=permuted(y,50,rng); T=np.stack([f(v) for v in Y]); G=unit(rng.normal(size=(50,M.shape[1]))); h.append(rid(M[None]+a*((T-T.mean(1,keepdims=True))/100)[:,:,None]*G[:,None,:],Y))
        r[a]=float((np.concatenate(h)>thr).mean())
    return dict(detection=r,floor=floor_of(r))
def shift(q,yrs):
    def f(v): t=v.copy(); t[rng.choice(n,int(round(q*n)),replace=False)]+=yrs; return t
    return f
out['wrong_dates']={k:wrong(f) for k,f in(('dates exact',lambda v:v),('random error, SD 50 years',lambda v:v+rng.normal(0,50,n)),('random error, SD 100 years',lambda v:v+rng.normal(0,100,n)),('a quarter of books 100 years later',shift(.25,100)),('a quarter of books 200 years later',shift(.25,200)),('half of books 200 years later',shift(.5,200)))}
for k,v in out['wrong_dates'].items(): print(f"{k:<38} floor {v['floor']}  {v['detection']}",flush=True)
# ---------------------------------------------------------------- prose particles
raw=P.groupby('unit')[['f_lex_H','f_lex_>T','kn_asher_rate','kd_asher_rate']].mean().loc[PRO]; W=P.groupby('unit').n_words.sum().loc[PRO].values; print('scale of the lexeme rates',P[['f_lex_H','f_lex_>T']].mean().to_dict())
pp=(P[['f_lex_H','f_lex_>T','f_lex_>CR']].sum(axis=1)*P.n_words).groupby(P.unit).sum().loc[PRO].values/W; r=spearman(pp,y); Np=[spearman(rng.permutation(pp),y) for _ in range(5000)]; c=(pp-pp.mean())/pp.std(); C_=np.c_[np.ones(n),c]
def adjusted(y_):
    """Everything, the prose adjustment included, is learned without the held-out book.  Adjusting all books at once would make each book an exact
    linear combination of the others, in features and in date alike, and so leak its date."""
    po=np.empty(n); ro=np.empty(n)
    for i in range(n):
        t=np.delete(np.arange(n),i); Bm=np.linalg.lstsq(C_[t],M[t],rcond=None)[0]; by=np.linalg.lstsq(C_[t],y_[t],rcond=None)[0]; Mt=M[t]-C_[t]@Bm; yt=y_[t]-C_[t]@by; K=Mt@Mt.T; w_,V_=np.linalg.eigh(K); w_=np.maximum(w_,0); q=V_.T@yt; lv=(C_[t]@np.linalg.pinv(C_[t])).diagonal()
        E=[(((yt-V_@(w_/(w_+l)*q))/np.clip(1-(V_**2@(w_/(w_+l)))-lv,1e-6,None))**2).mean() for l in LAM]; l=LAM[int(np.argmin(E))]; po[i]=(M[i]-C_[i]@Bm)@(Mt.T@(V_@(q/(w_+l)))); ro[i]=y_[i]-C_[i]@by
    return spearman(po,ro)
bh=np.linalg.lstsq(C_,y,rcond=None)[0]; fit_=C_@bh; res=y-fit_; ob=adjusted(y); Na=np.array([adjusted(fit_+rng.permutation(res)) for _ in range(1000)]); e=dict(spearman=float(ob),null_spearman_median=float(np.median(Na)),p_spearman=pval(Na,ob)); print('ridge, prose particles removed inside each fold',e)
from hebrew_names import CRIT; I=json.load(open(f'{H}/results/hebrew_indices.json')); G=P.groupby('unit').sum(numeric_only=True).loc[PRO]; V=pd.DataFrame({k:G['kn_'+k]/G['kd_'+k].where(G['kd_'+k]>0) for k in CRIT}); ix=((V-V.mean())/V.std()*np.array(list(CRIT.values()),float)).mean(1).values
def partial(a,b): rk=lambda v:pd.Series(v).rank().values; q=rk(pp); q=(q-q.mean())/q.std(); f=lambda v:(lambda u:u-u.mean()-q*((u-u.mean())@q)/n)(rk(v)); return pearson(f(a),f(b))
sh=pd.Series(I['shares14_common_scale']['units']).loc[PRO].values; out['prose']=dict(particles_per_1000={u:float(v) for u,v in zip(PRO,pp)},rho_with_date=float(r),p_two_sided=float((1+sum(abs(np.array(Np))>=abs(r)-1e-12))/5001),ridge_after_removing=dict(spearman=e['spearman'],null_median=e['null_spearman_median'],p=e['p_spearman']),criteria12_partial=float(partial(ix,y)),criteria12_plain=float(spearman(ix,y)),shares14_partial=float(partial(sh,y)),shares14_plain=float(spearman(sh,y))); print({k:v for k,v in out['prose'].items()})
# ---------------------------------------------------------------- Isaiah 1-39 against other books
SD=ZP.std(0).values; books=[u for u in PRO if len(idx(u))>=4]; X={u:ZP.values[(P.unit==u).values] for u in books}; chs={u:P[P.unit==u].chapter.values for u in books}; iso={}
for u in books:
    L=len(X[u]); ds=[]; own=[]
    for i in range(L):
        far=np.abs(np.arange(L)-i)>(1 if L>4 else 0); cs={v:(X[v][far].mean(0) if v==u else X[v].mean(0)) for v in books}; q={v:np.linalg.norm(X[u][i]-m)/np.sqrt(1+1/(far.sum() if v==u else len(X[v]))) for v,m in cs.items()}; ds.append(q[u]/np.sqrt(ZP.shape[1])); own.append(min(q,key=q.get))
    iso[u]=dict(n=L,median_distance=float(np.median(ds)),max_distance=float(max(ds)),nearest_is_another_book=float(np.mean([o_!=u for o_ in own])),passages=[dict(chapter=int(a),distance=float(b),nearest=c_) for a,b,c_ in zip(chs[u],ds,own)])
    print(u,{k:(round(v,2) if isinstance(v,float) else v) for k,v in iso[u].items() if k!='passages'})
print([(q['chapter'],round(q['distance'],2),q['nearest']) for q in iso['Isaiah_1']['passages']]); out['isaiah']=iso
# ---------------------------------------------------------------- extra contrasts
def acc(X_,lab,block):
    hit=np.zeros(len(lab),bool)
    for te in folds(block):
        tr=np.setdiff1d(np.arange(len(lab)),te)
        if len(set(lab[tr]))<2: continue
        m,s=X_[tr].mean(0),X_[tr].std(0); s[s==0]=1; A=(X_[tr]-m)/s; B=(X_[te]-m)/s; c_=[A[lab[tr]==k].mean(0) for k in(0,1)]; hit[te]=(((B-c_[1])**2).sum(1)<((B-c_[0])**2).sum(1))==(lab[te]==1)
    return float(np.mean([hit[lab==k].mean() for k in(0,1)]))
XR=D[fc].values; EX={}
for nm,a,b in(('Joshua-Kings vs JE',DTR,'JE'),('Jeremiah oracles vs Ezekiel','Jer_oracle','Ezekiel'),('Isaiah 1-39 vs Micah','Isaiah_1','Micah'),('Ezra vs Nehemiah','Ezra','Nehemiah'),('Isaiah 1-39 vs 56-66','Isaiah_1','Isaiah_3')):
    i,j=idx(a),idx(b); X_=np.vstack([XR[i],XR[j]]); X_=X_[:,X_.std(0)>0]; lab=np.r_[np.zeros(len(i),int),np.ones(len(j),int)]; bl=np.r_[np.arange(len(i))//5,1000+np.arange(len(j))//5]; ob=acc(X_,lab,bl); ub=np.unique(bl); lb=np.array([lab[bl==q][0] for q in ub]); nb=[]
    for _ in range(1000): q=dict(zip(ub,rng.permutation(lb))); L_=np.array([q[v] for v in bl]); nb.append(acc(X_,L_,bl))
    EX[nm]=dict(n=[len(i),len(j)],balanced_acc_blocked=ob,null_blocked_median=float(np.median(nb)),p_blocked=pval(nb,ob)); print(nm,EX[nm],flush=True)
C=json.load(open(f'{H}/results/source_contrasts.json')); allc={**{k:v for k,v in C.items() if 'p_blocked' in v},**EX}; o_=sorted(allc,key=lambda k:allc[k]['p_blocked']); run=0; holm={}
for i,k in enumerate(o_): run=max(run,min(1,allc[k]['p_blocked']*(len(o_)-i))); holm[k]=run
out['extra_contrasts']=EX; out['holm_all_contrasts']=holm; print(holm)
# ---------------------------------------------------------------- Greek: calibration, intervals, authorship
spec,MG,_,_=greek(); yg=spec.date_ce.values.astype(float); ag=spec.author_group.values; cal={}
for nm,m in(('all texts',np.ones(len(yg),bool)),('prose history',(spec.genre=='prose_history').values)):
    Y,A=yg[m],ag[m]; _,p=evaluate(MG[m],Y,A,null=False); s,b=np.polyfit(Y,p,1); er=p-Y; k=max(3,len(Y)//5); q=np.argsort(Y); half={}; cov={}
    for lev in(.5,.8,.95):
        h=np.array([np.quantile(np.abs(er[A!=A[i]]),min(1,lev*(1+1/(A!=A[i]).sum()))) for i in range(len(Y))]); half[lev]=float(np.median(h)); cov[lev]=float((np.abs(er)<=h).mean())
    cal[nm]=dict(n=len(Y),slope=float(s),range_ratio=float(np.ptp(p)/np.ptp(Y)),mean_error_earliest_fifth=float(er[q[:k]].mean()),mean_error_latest_fifth=float(er[q[-k:]].mean()),half_width=half,coverage=cov,mae=float(np.abs(er).mean()),baseline_mae=float(np.mean([abs(Y[A!=A[i]].mean()-Y[i]) for i in range(len(Y))]))); print(nm,cal[nm])
out['calibration']=cal
g_=pd.get_dummies(spec[['genre','register']]).values.astype(float); B_=np.c_[np.ones(len(yg)),yg/100,g_]; E_=MG-B_@np.linalg.lstsq(B_,MG,rcond=None)[0]; U=unit(E_); S=U@U.T; np.fill_diagonal(S,np.nan)
def auth(a): s=a[:,None]==a[None]; np.fill_diagonal(s,False); return np.nanmean(S[s])
fa=pd.factorize(spec.author)[0]; ob=auth(fa); Na=[auth(rng.permutation(fa)) for _ in range(5000)]; same=(fa[:,None]==fa[None])&~np.eye(len(fa),dtype=bool); rk=[int((S[i]>S[i][same[i]].max()).sum()-0+1) if same[i].any() else None for i in range(len(fa))]; rk=[r_ for r_ in rk if r_]; out['authorship']=dict(authors_with_two_or_more=int((pd.Series(fa).value_counts()>1).sum()),texts=len(rk),same_author=float(ob),other_pairs=float(np.nanmean(S[~same])),p=pval(Na,ob),median_rank_of_nearest_same_author_text=float(np.median(rk)),nearest_text_is_same_author=float(np.mean([r_==1 for r_ in rk])),of=len(fa)-1); print(out['authorship'])
# ---------------------------------------------------------------- all 25 books, pooled across genres, and each criterion in narrative
ALLB=[u for u in dict.fromkeys(D[D.kind=='dated'].unit)]; A5=D[D.kind=='dated']; M5=means(standardize(A5[fc]).values,A5.unit.values,ALLB); y5=np.array([dt[u] for u in ALLB]); g5=np.array([man[u]['genre'] for u in ALLB]); a_,_=evaluate(M5,y5,perms=2000); b_,_=evaluate(M5,y5,blocks=g5,perms=2000)
out['all_25_books']=dict(n=len(y5),centered=a_['centered_spearman'],p_centered=a_['p_centered'],p_centered_within_genre=b_['p_centered'],null_centered_within_genre=b_['null_centered_median'],mae=a_['mae'],baseline_mae=a_['baseline_mae'],spearman=a_['spearman'],p=a_['p_spearman'],null_median=a_['null_spearman_median'],p_dates_shuffled_within_genre=b_['p_spearman'],null_median_within_genre=b_['null_spearman_median']); print(out['all_25_books'])
NE,NL=['Joshua','Judges','Samuel','Kings'],['Ezra','Nehemiah','Esther','Chronicles']; NB=D[D.unit.isin(NE+NL)&D.kind.isin(['dated','source'])].groupby('unit').sum(numeric_only=True).loc[NE+NL]; VN=pd.DataFrame({k:NB['kn_'+k]/NB['kd_'+k].where(NB['kd_'+k]>0) for k in CRIT}); import hebrew_names as HN; VV=pd.read_pickle(f'{H}/data/hebrew_verses.pkl'); sp={**HN.UNIT,**HN.SOURCE}; SN={}
for u in NE+NL:
    q=pd.concat([VV[(VV.book==b)&(True if ch is None else VV.ch.isin(ch))] for b,ch in sp[u]]); SN[u]={f:(q[f'{f}|1'].sum()/max(q[f'{f}|0'].sum()+q[f'{f}|1'].sum(),1) if q[f'{f}|0'].sum()+q[f'{f}|1'].sum() else np.nan) for f in HN.SHARE}
SN=pd.DataFrame(SN).T; tab=lambda V_:{k:dict(early=float(V_.loc[NE,k].mean()),late=float(V_.loc[NL,k].mean())) for k in V_}; out['narrative_by_feature']=dict(criteria=tab(VN),shares=tab(SN)); print({k:(round(v['early'],4),round(v['late'],4)) for t_ in out['narrative_by_feature'].values() for k,v in t_.items()})
# how well the register alone, with no language measured, already orders the Greek texts (each text at its register's mean date)
out['register_only_order']={}
for nm,m in(('all texts',np.ones(len(yg),bool)),('prose history',(spec.genre=='prose_history').values)): Y,q=yg[m],spec.register.values[m]; out['register_only_order'][nm]=float(spearman(np.array([Y[q==v].mean() for v in q]),Y))
print(out['register_only_order'])
save('paper',out)
