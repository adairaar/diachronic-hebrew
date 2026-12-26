"""P1, P2, the Greek half of P4 and P5, and the Greek secondary analyses."""
from core import *
import warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(20261226); spec,M,D,Z=greek(); y=spec.date_ce.values.astype(float); au=spec.author_group.values; g=spec.genre.values; reg=spec.register.values; ids=spec.index.values; R={}
def show(k,r): print(f"{k:<44} n={r['n']:<3} MAE {r['mae']:.0f} / {r['baseline_mae']:.0f}   rho {r['spearman']:+.3f} r {r['pearson']:+.3f}   null med {r.get('null_spearman_median',float('nan')):+.2f}  p {r.get('p_spearman',float('nan')):.4f} | centered {r.get('centered_spearman',float('nan')):+.3f} p {r.get('p_centered',float('nan')):.4f}",flush=True)
def go(k,m,by='author',blocks=None,perms=2000):
    r,p=evaluate(M[m],y[m],au[m] if by=='author' else None,None if blocks is None else blocks[m],perms); R[k]=r; show(k,r); return p
A=np.ones(len(y),bool); hist=g=='prose_history'
print('--- Table 1'); pall=go('all | by author',A,blocks=g); go('all | by text',A,'text',blocks=g)
for G in('prose_history','prose_narrative','prose_philosophy','prose_oratory'): go(f'{G} | by author',g==G); go(f'{G} | by text',g==G,'text')
print('--- P2 registers')
for q in('Classical','Koine','Atticizing'): go(f'register {q} | by author',reg==q); 
go('prose_history | dates shuffled within register',hist,blocks=reg); go('all | dates shuffled within register',A,blocks=reg)
for q in('Koine','Atticizing','Classical'): go(f'prose_history & {q}',hist&(reg==q))
print('--- grade A dates only'); a=spec.grade.values=='A'; go('grade A all',a,blocks=g); go('grade A prose_history',a&hist)
print('--- register-mean rule, no language')
for k,m in(('all',A),('prose_history',hist)):
    i=np.where(m)[0]; e=np.array([y[m&(reg==reg[j])&(au!=au[j])].mean() if (m&(reg==reg[j])&(au!=au[j])).any() else y[m&(au!=au[j])].mean() for j in i]); R['register rule '+k]=dict(n=len(i),mae=float(np.abs(e-y[i]).mean()),spearman=spearman(e,y[i]),pearson=pearson(e,y[i])); print(k,R['register rule '+k])
    if k=='all': reg_est=e
print('--- order within each era'); bce=y<0
def pairs(pr,yy,m1,m2=None):
    m2=m1 if m2 is None else m2; a,b=np.meshgrid(np.arange(len(yy)),np.arange(len(yy)),indexing='ij'); ok=m1[a]&m2[b]&(yy[a]<yy[b]); return (np.sign(pr[...,b[ok]]-pr[...,a[ok]])>0).mean(-1)
for k,m in(('prose_history',hist),('all',A)):
    yy,e=y[m],bce[m]; K=M[m]@M[m].T; pr=centered_cv(K,yy,au[m])[0]; Yn=permuted(yy,2000,rng,e.astype(int)); Pn=centered_cv(K,Yn,au[m]); w=lambda p_,q_:np.r_[0]
    obs=dict(across=float(pairs(pr,yy,e,~e)),within_bce=float(pairs(pr,yy,e)),within_ce=float(pairs(pr,yy,~e)))
    nb=np.array([pairs(p_,q_,e) for p_,q_ in zip(Pn,Yn)]); nc=np.array([pairs(p_,q_,~e) for p_,q_ in zip(Pn,Yn)]); obs.update(p_within_bce=pval(nb,obs['within_bce']),p_within_ce=pval(nc,obs['within_ce']),null_within_bce=float(np.median(nb)),null_within_ce=float(np.median(nc)))
    R['pair order '+k]=obs; print(k,obs)
    for nm,q in(('BCE only',e),('CE only',~e)): j=np.where(m)[0][q]; mm=np.zeros(len(y),bool); mm[j]=1; go(f'{k}, {nm}',mm)
print('--- robustness of prose history'); base_=R['prose_history | by author']['spearman']; lo=[]
for j in np.where(hist)[0]: mm=hist.copy(); mm[j]=False; lo.append((evaluate(M[mm],y[mm],au[mm],null=False)[0]['spearman'],ids[j]))
sd=spec.date_sigma.values.astype(float); J=[evaluate(M[hist],(y+rng.normal(size=len(y))*sd)[hist],au[hist],null=False)[0]['spearman'] for _ in range(300)]
R['prose_history leave one text out']=dict(min=min(lo),max=max(lo)); R['prose_history dates redrawn']=dict(zip(('p5','median','p95'),map(float,np.quantile(J,[.05,.5,.95])))); print(min(lo),max(lo),R['prose_history dates redrawn'])
alt=reg.copy(); alt[np.isin(ids,['dionysius_antiquities','plutarch_lives','plutarch_moralia'])]='Koine'; alt[ids=='achilles_tatius']='Atticizing'; keep=reg.copy()
for q in('Koine','Atticizing'): go(f'register {q}, contested texts relabelled',alt==q)
r_,_=evaluate(M[hist],y[hist],au[hist],alt[hist],2000); R['prose_history | shuffled within relabelled registers']=r_; show('prose_history, relabelled registers',r_)
go('register Classical without Herodotus',(reg=='Classical')&(ids!='herodotus')); go('register Koine without Diodorus',(reg=='Koine')&(ids!='diodorus'))
save('greek_recovery',R); pd.DataFrame(dict(id=ids,author=spec.author.values,genre=g,register=reg,date=y,ridge=pall,register_rule=reg_est)).to_csv(f'{H}/results/greek_predictions.csv',index=False)
print('--- P4 Greek index'); raw=greek_raw().loc[ids]; X=raw[list(GREEK_INDEX)]; sg=np.array(list(GREEK_INDEX.values())); I={}
for k,m in(('prose_history',hist),('prose_history, non-Atticizing',hist&(reg!='Atticizing')),('prose_narrative',g=='prose_narrative'),('prose_philosophy',g=='prose_philosophy'),('prose_oratory',g=='prose_oratory'),('all non-Atticizing',reg!='Atticizing'),('Koine',reg=='Koine'),('Classical',reg=='Classical')):
    z=((X[m]-X[m].mean())/X[m].std()*sg); ix=z.mean(1).values; Y=permuted(y[m],20000,rng); s=spearman(ix,y[m]); r=dict(n=int(m.sum()),spearman=s,p=pval(spearman(np.repeat(ix[None],len(Y),0),Y),s),items={c:spearman((z[c]).fillna(0),y[m]) for c in X}); I[k]=r; print(k,round(s,3),'p',round(r['p'],4),{c:round(v,2) for c,v in r['items'].items()})
save('greek_index',I)
print('--- P5 floor, prose history, random directions'); st=lambda m_,Y:spearman(kernel_cv(np.asarray(m_)@np.swapaxes(m_,-1,-2),Y,au[hist]),Y); p=M.shape[1]; rnd=lambda r:unit(r.normal(size=p))
F,_=planted(M[hist],y[hist],[0,.2,.3,.4,.5,.6,.7,.8,1,1.25,1.5,2,3],st,rnd,400,rng); F.update(floor=floor_of(F['detection']),observed=R['prose_history | by author']['spearman']); F['amplitude_equal']=float(np.interp(F['observed'],list(F['median'].values()),[float(x) for x in F['median']])); F['amplitude_95']=amplitude_interval(F['quantiles'],F['observed']); save('greek_floor',F); print({k:F[k] for k in('threshold','floor','observed','amplitude_equal','amplitude_95','detection')})
print('--- archaizing: model trained on non-Atticizing texts, by author'); att=reg=='Atticizing'; tr=~att; out={}
for k,m in(('all non-Atticizing',tr),('non-Atticizing prose history and philosophy',tr&np.isin(g,['prose_history','prose_philosophy']))):
    K=M@M.T; pr=np.empty(len(y))
    # direct fit: train on m minus the text's author, predict the text
    for j in range(len(y)):
        t=np.where(m&(au!=au[j]))[0]; Kt=K[np.ix_(t,t)]; r_=Kt.mean(1,keepdims=True); Kc=Kt-r_-r_.T+Kt.mean(); w,V=np.linalg.eigh(Kc); w=np.maximum(w,0); yc=y[t]-y[t].mean(); q=V.T@yc
        E=[(((yc-V@(w/(w+l)*q))/(1-(V**2@(w/(w+l)))-1/len(t)))**2).mean() for l in LAM]; l=LAM[int(np.argmin(E))]; al=V@(q/(w+l)); kv=K[j,t]-K[j,t].mean()-(Kt.mean(0)-Kt.mean()); pr[j]=y[t].mean()+kv@al
    late=y>=-30; na=late&~att; s,b=np.polyfit(y[m],pr[m],1); res=pr-(b+s*y); d_att,d_non=res[att],res[na]
    B=[np.median(rng.choice(d_att,len(d_att)))-np.median(rng.choice(d_non,len(d_non))) for _ in range(5000)]
    out[k]=dict(n_att=int(att.sum()),n_control=int(na.sum()),mean_error_att=float((pr-y)[att].mean()),mean_error_contemporary_nonatt=float((pr-y)[na].mean()),residual_difference_median=float(np.median(d_att)-np.median(d_non)),ci95=[float(v) for v in np.quantile(B,[.025,.975])],per_text={i:[float(a_),float(b_)] for i,a_,b_ in zip(ids[att],y[att],pr[att])}); print(k,{a_:b_ for a_,b_ in out[k].items() if a_!='per_text'})
save('greek_archaizing',out)
