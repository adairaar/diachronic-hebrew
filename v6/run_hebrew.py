"""P3-P5 for Hebrew, the anchor tiers, core chapters, criteria table and corpus-size range."""
from core import *
import warnings; warnings.filterwarnings('ignore')
from hebrew_names import CRIT,SHARE
rng=np.random.default_rng(20261227); man,D=hebrew(); fc=[c for c in D if c.startswith('f_')]; R={}; GA=round(json.load(open(f'{H}/results/greek_floor.json'))['amplitude_equal'],2); print('Greek amplitude',GA)
info=pd.DataFrame(man).T; tiers=pd.read_csv(f'{H}/corpus/hebrew_anchors.csv').set_index('id'); date=lambda u:-np.array([float(man[x]['date_bce']) for x in u]); sig=lambda u:np.array([float(man[x]['date_sigma']) for x in u])
dated=D[D.kind=='dated']; PRO=[u for u in dict.fromkeys(dated.unit) if man[u]['genre']=='prophecy']; y=date(PRO); s=sig(PRO); tier=tiers.loc[PRO].tier.astype(str).values
def ridge_table(X,units,col='unit'): Z=standardize(X[fc]); return means(Z.values,X[col].values,units),Z
P=dated[dated.unit.isin(PRO)]; M,Z=ridge_table(P,PRO); print(M.shape)
def show(k,r): R[k]=r; print(f"{k:<44} n={r['n']:<3} span {r['span']:.0f} MAE {r['mae']:.0f} / {r['baseline_mae']:.0f}   rho {r['spearman']:+.3f} r {r['pearson']:+.3f}   null med {r['null_spearman_median']:+.2f} p {r['p_spearman']:.3f} | centered {r['centered_spearman']:+.3f} p {r['p_centered']:.3f}",flush=True)
print('--- P3 ridge'); r,p=evaluate(M,y,perms=5000); show('prophecy, 17 books',r); pd.DataFrame(dict(unit=PRO,date=y,sigma=s,ridge=p)).to_csv(f'{H}/results/hebrew_predictions.csv',index=False)
nch=P.groupby('unit').size().loc[PRO].values
for k,m in(('at least 3 passages',nch>=3),('at least 5 passages',nch>=5),('tier 1a',tier=='1a'),('tiers 1a+1b',np.isin(tier,['1a','1b'])),('tiers 1a+1b+2',tier!='3'),('sigma <= 20',s<=20),('sigma <= 30',s<=30),('before 586',y<-586),('586 and later',y>=-586)):
    show(k,evaluate(M[m],y[m],perms=5000)[0])
ps=[R[k]['p_spearman'] for k in R]; print('smallest p',min(ps),'of',len(ps),'tests')
print('--- core chapters'); core=P[~P.unit.isin(['Isaiah_1','Micah','Jer_oracle'])]; core=pd.concat([core,D[D.kind=='core']]); Mc,_=ridge_table(core,PRO); show('prophecy, core chapters',evaluate(Mc,y,perms=5000)[0])
save('hebrew_ridge',R)
print('--- P4 criteria'); cr=list(CRIT); sg=np.array([CRIT[c] for c in cr],float)
def book_crit(T,units):
    G=T.groupby('unit').sum(numeric_only=True).loc[units]; return pd.DataFrame({c:G['kn_'+c]/G['kd_'+c].where(G['kd_'+c]>0) for c in cr})
def index_test(V,sg,y,name,perms=100000,blocks=None):
    z=((V-V.mean())/V.std())*sg; ix=z.mean(1).values; Y=permuted(y,min(perms,20000),rng,blocks); nul=spearman(np.repeat(ix[None],len(Y),0),Y); o=spearman(ix,y); b=np.polyfit(y/100,ix,1)[0]
    bs=[]; 
    for _ in range(5000):
        i=rng.integers(0,len(y),len(y)); 
        if np.ptp(y[i])>0: bs.append(np.polyfit(y[i]/100,ix[i],1)[0])
    it={}
    for c in V:
        k=V[c].notna().values; it[c]=dict(n=int(k.sum()),spearman=spearman(V[c][k],y[k]) if k.sum()>3 else None,sign=float(sg[list(V).index(c)]))
    r=dict(n=len(y),spearman=o,p_one_sided=pval(nul,o),slope_per_century=float(b),slope_ci95=[float(q) for q in np.quantile(bs,[.025,.975])],agree=int(sum(np.sign(v['spearman'])==v['sign'] for v in it.values() if v['spearman'] is not None)),items=it); print(name,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k!='items'}); return r,ix
I={}; V=book_crit(P,PRO); I['criteria12'],i12=index_test(V,sg,y,'12 criteria'); print({c:(round(v['spearman'],2),v['n']) for c,v in I['criteria12']['items'].items()})
I['criteria12_core'],_=index_test(book_crit(core,PRO),sg,y,'12 criteria, core chapters')
# share index
VV=pd.read_pickle(f'{H}/data/hebrew_verses.pkl'); import hebrew_names as N
def shares(units,spec):
    L=[];T=[]
    for u in units:
        d=pd.concat([VV[(VV.book==b)&(True if ch is None else VV.ch.isin(ch))] for b,ch in spec[u]]); L.append([d[f'{f}|1'].sum() for f in SHARE]); T.append([d[f'{f}|0'].sum()+d[f'{f}|1'].sum() for f in SHARE])
    L,T=np.array(L,float),np.array(T,float); p0=L.sum(0)/np.maximum(T.sum(0),1); return pd.DataFrame(np.where(T>0,(L+2*p0)/(T+2)-p0,0),columns=list(SHARE),index=units),T
ss=np.array(list(SHARE.values()),float); SV,ST=shares(PRO,N.UNIT); I['shares14'],i14=index_test(SV.loc[:,SV.std()>0],ss[(SV.std()>0).values],y,'14 variant shares'); print({c:round(v['spearman'],2) for c,v in I['shares14']['items'].items()})
SC,_=shares(PRO,{**N.UNIT,**N.CORE}); I['shares14_core'],_=index_test(SC.loc[:,SC.std()>0],ss[(SC.std()>0).values],y,'14 shares, core chapters')
# do the criteria do better than other hand-built rates? same books, corrected ranks
allb=[u for u in dict.fromkeys(dated.unit)]; V25=book_crit(dated,allb); gen=np.array([man[u]['genre'] for u in allb]); I['criteria12_all25_within_genre'],_=index_test(V25,sg,date(allb),'12 criteria, all 25, dates shuffled within genre',blocks=gen)
S25,_=shares(allb,N.UNIT); I['shares14_all25_within_genre'],_=index_test(S25,ss,date(allb),'14 shares, all 25, dates shuffled within genre',blocks=gen)
print('--- one scale for prophecy and for narrative, where the literature says the criteria work')
NAR=['Joshua','Judges','Samuel','Kings','Ezra','Nehemiah','Esther','Chronicles']; spec={**N.UNIT,**N.SOURCE}; late=np.array([0]*4+[1]*4,bool); import itertools; ALL=NAR+PRO
gap=(-(np.mean([float(man[u]['date_bce']) for u in NAR[4:]])-560))/100                          # Joshua-Kings at the conventional c. 560 BCE
for nm,W,g_ in(('criteria12',book_crit(D[D.unit.isin(ALL)&D.kind.isin(['dated','source'])],ALL),sg),('shares14',shares(ALL,spec)[0],ss)):
    ix=((W-W.mean())/W.std()*g_).mean(1); v=ix.loc[NAR].values; d=v[late].mean()-v[~late].mean(); al_=[v[list(c)].mean()-np.delete(v,list(c)).mean() for c in itertools.combinations(range(8),4)]
    q=ix.loc[PRO].values; sl=np.polyfit(y/100,q,1)[0]; bs=[np.polyfit(y[i_]/100,q[i_],1)[0] for i_ in (rng.integers(0,17,17) for _ in range(5000)) if np.ptp(y[i_])>0]
    onset={}
    for on in(-760,-660,-560):                                                     # if change began only then, what slope should prophecy show?
        yc_=np.maximum(y,on); 
        for hist_ in(-700,-620,-560):
            ga=(np.mean([-float(man[u]['date_bce']) for u in NAR[4:]])-max(hist_,on))/100; onset[f'change from {-on} BCE, histories {-hist_} BCE']=float(np.polyfit(y/100,yc_/100*(d/ga),1)[0])
    I[nm+'_common_scale']=dict(expected_prophecy_slope=onset,narrative_difference=float(d),centuries=float(gap),narrative_per_century=float(d/gap),p_exact=float(np.mean(np.array(al_)>=d-1e-9)),prophecy_slope=float(sl),prophecy_slope_ci95=[float(t_) for t_ in np.quantile(bs,[.025,.975])],units={u:float(x_) for u,x_ in ix.items()}); print(nm,{a_:b_ for a_,b_ in I[nm+'_common_scale'].items() if a_!='units'})
save('hebrew_indices',I)
print('--- P5 detection'); XK=pd.DataFrame({c:(P['kn_'+c]/P['kd_'+c].where(P['kd_'+c]>0)) for c in cr}); XK=XK.fillna(XK.median()); ZK=((XK-XK.mean())/XK.std()).values; W=np.hstack([Z.values,ZK]); MW=means(W,P.unit.values,PRO); p=MW.shape[1]; k=len(cr); sv=np.zeros(p); sv[-k:]=sg; al=unit(sv); gr=np.arange(17)
rid=lambda m_,Y:spearman(kernel_cv(np.asarray(m_)@np.swapaxes(m_,-1,-2),Y,gr),Y); ind=lambda m_,Y:spearman(np.broadcast_to(np.asarray(m_)@sv,Y.shape),Y)
def cosd(c):
    def f(r): v=r.normal(size=p); v-=v@al*al; return c*al+np.sqrt(1-c*c)*unit(v)          # rest spread over all features
    return f
AMP=[0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3]; Q={}
for dn,df in(('random',cosd(0) if False else (lambda r:unit(r.normal(size=p)))),('along criteria',lambda r:al),('cosine 0.8',cosd(.8)),('cosine 0.5',cosd(.5)),('cosine 0.3',cosd(.3))):
    for sn,st in(('ridge',rid),('index',ind)):
        F,_=planted(MW,y,AMP,st,df,400,rng); F['floor']=floor_of(F['detection']); F['at_greek_amplitude']=float(np.interp(GA,AMP,list(F['detection'].values()))); Q[f'{sn} | {dn}']=F; print(f"{sn:<6} {dn:<16} floor {F['floor']}  detects Greek-sized: {F['at_greek_amplitude']:.2f}")
o=spearman(kernel_cv(M@M.T,y,gr)[0],y); q=Q['ridge | random']; q['observed']=float(o); q['amplitude_95']=amplitude_interval(q['quantiles'],o); print('ridge observed',o,'compatible amplitudes',q['amplitude_95']); print('--- how the real narrative shift lies in this space')
E_=D[D.unit.isin(NAR)&D.kind.isin(['dated','source'])]; Xa=E_[fc]; Xa=Xa[[c for c in Z.columns]]; mu_,sd_=P[Z.columns].mean(),P[Z.columns].std(); XC=pd.DataFrame({c:(E_['kn_'+c]/E_['kd_'+c].where(E_['kd_'+c]>0)) for c in cr}); m0=pd.DataFrame({c:(P['kn_'+c]/P['kd_'+c].where(P['kd_'+c]>0)) for c in cr}); 
XC=((XC.fillna(m0.median())-XK.mean())/XK.std()); T=np.hstack([((Xa-mu_)/sd_).values,XC.values]); mm=means(T,E_.unit.values,NAR); sh=mm[4:].mean(0)-mm[:4].mean(0); sh=np.clip(sh,-5,5)
Q['narrative_shift_cosine']=dict(full_space=float(unit(sh)@al),within_criteria=float(unit(sh[-k:])@unit(sv[-k:]))); print(Q['narrative_shift_cosine'])
nd=unit(sh)
for sn,st in(('ridge',rid),('index',ind)):
    F,_=planted(MW,y,AMP,st,lambda r:nd,400,rng); F['floor']=floor_of(F['detection']); F['at_greek_amplitude']=float(np.interp(GA,AMP,list(F['detection'].values()))); Q[f'{sn} | real narrative direction']=F; print(sn,'along the real narrative shift: floor',F['floor'],F['detection'])
cen=lambda m_,Y:spearman(centered_cv(np.asarray(m_)@np.swapaxes(m_,-1,-2),Y,gr),Y)
F,_=planted(MW,y,AMP,cen,lambda r:unit(r.normal(size=p)),400,rng); F['floor']=floor_of(F['detection']); F['at_greek_amplitude']=float(np.interp(GA,AMP,list(F['detection'].values()))); Q['ridge, centered statistic | random']=F; print('centered ridge, random: floor',F['floor'],'Greek-sized',F['at_greek_amplitude'])
save('hebrew_detection',Q)
print('--- corpus size, books never repeated'); from scipy.optimize import minimize; from scipy.stats import norm
def subset_rate(M_,y_,n,reps,groups_=None,A=GA):
    st=lambda MM,Y:spearman(centered_cv(MM@np.swapaxes(MM,1,2),Y,np.arange(n)),Y); o=[];nul=[];q=M_.shape[1]
    for i in range(0,reps,50):
        ix=np.stack([rng.choice(len(y_),n,replace=False) for _ in range(50)]); Y=np.stack([rng.permutation(y_[a]) for a in ix]); MM=M_[ix]; d=unit(rng.normal(size=(50,q))); nul.append(st(MM,Y)); o.append(st(MM+A*((Y-Y.mean(1,keepdims=True))/100)[:,:,None]*d[:,None,:],Y))
    nul,o=np.concatenate(nul),np.concatenate(o); return float((o>np.quantile(nul,.95)).mean())
S=dict(hebrew={n:subset_rate(MW,y,n,1000) for n in(8,10,12,14,17)}); print(S['hebrew'])
G_,_,GD,GZ=greek(); yg=G_.date_ce.values.astype(float); sz=P.groupby('unit').size().values
thin=lambda n_:np.vstack([GZ.values[(ix_:=np.where(GD.text.values==t)[0])][rng.choice(len(ix_),min(len(ix_),int(rng.choice(sz))),replace=False)].mean(0) for t in G_.index])
                                        # Greek texts cut to Hebrew book sizes, given dates spread like the prophets'
S['greek_texts_at_hebrew_sizes']={}
for A_ in(.5,GA,1.0):
    T_={n:[] for n in(17,30,45,60)}
    for rep in range(8):
        Mg=thin(0); yy=rng.uniform(-760,-350,len(yg))
        for n in T_: T_[n].append(subset_rate(Mg,yy,n,200,A=A_))
    S['greek_texts_at_hebrew_sizes'][A_]={n:dict(mean=float(np.mean(v)),low=min(v),high=max(v)) for n,v in T_.items()}; print('A',A_,S['greek_texts_at_hebrew_sizes'][A_],flush=True)
n_,d_=np.array(list(S['hebrew']),float),np.array(list(S['hebrew'].values())); fits={}
for nm,x_,inv,lk in(('logit, log n',np.log(n_),np.exp,lambda t:1/(1+np.exp(-t))),('probit, log n',np.log(n_),np.exp,norm.cdf),('logit, n',n_,lambda v:v,lambda t:1/(1+np.exp(-t))),('chance-corrected logit, log n',np.log(n_),np.exp,lambda t:.05+.95/(1+np.exp(-t)))):
    f_=lambda b:-np.sum(d_*np.log(np.clip(lk(b[0]+b[1]*(x_-x_.mean())),1e-9,1))+(1-d_)*np.log(np.clip(1-lk(b[0]+b[1]*(x_-x_.mean())),1e-9,1))); b=minimize(f_,[0,1],method='Nelder-Mead',options=dict(maxiter=4000)).x; tt_=np.linspace(-20,20,40001); t0=tt_[np.argmin(np.abs(lk(tt_)-.8))]; fits[nm]=float(inv((t0-b[0])/b[1]+x_.mean())) if b[1]>0 else None
S['extrapolated_books_for_80pct']=fits; print(fits); save('hebrew_corpus_size',S)
