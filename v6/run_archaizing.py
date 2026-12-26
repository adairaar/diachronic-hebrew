"""Can known imitators be told from genuinely old Greek?  See PLAN_ARCHAIZING.md.  Writes results/archaizing.json."""
import sys,re,collections,itertools,numpy as np,pandas as pd
from scipy.stats import rankdata
import core
from core import LAM,spearman,save
spec,M,D,Z=core.greek(); ids=np.array(list(spec.index),dtype=object); y=spec.date_ce.values.astype(float); au,reg,gen=[spec[c].to_numpy(dtype=object) for c in('author_group','register','genre')]; feat=list(Z.columns); txt=D.text.to_numpy(dtype=object)
OLD,IMI,KOI=reg=='Classical',reg=='Atticizing',reg=='Koine'; rng=np.random.default_rng(0)
ch=dict(lexicon=[i for i,f in enumerate(feat) if f[:2]=='w_'],texture=[i for i,f in enumerate(feat) if f[:3] in('c3_','c4_','bg_')],grammar=[i for i,f in enumerate(feat) if f[:2] in('n_','f_')])
def fit(X,b):
    xm,ym=X.mean(0),b.mean(); A,c=X-xm,b-ym; w,V=np.linalg.eigh(A@A.T); w=np.maximum(w,0); q=V.T@c
    E=[(((c-V@(w/(w+l)*q))/(1-(V**2@(w/(w+l)))-1/len(b)))**2).mean() for l in LAM]; l=LAM[int(np.argmin(E))]; return A.T@(V@(q/(w+l))),xm,ym
def dec(m,X): return m[2]+(X-m[1])@m[0]
def auc(a,b): r=rankdata(np.r_[a,b]); return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
def by_author(v,mask):
    k=mask&~np.isnan(v); return pd.Series(v[k]).groupby(au[k]).mean()
def compare(v,A,B,perms=9999):
    """AUC of authors in A over authors in B, two-sided permutation p, bootstrap interval."""
    a,b=by_author(v,A).values,by_author(v,B).values; o=auc(a,b); z=np.r_[a,b]; n=len(a); g=np.random.default_rng(1)
    N=np.array([(lambda s:auc(s[:n],s[n:]))(g.permutation(z)) for _ in range(perms)]); S=[auc(g.choice(a,n),g.choice(b,len(b))) for _ in range(4000)]
    return dict(auc=float(o),ci95=[float(x) for x in np.quantile(S,[.025,.975])],p=float((1+(abs(N-.5)>=abs(o-.5)-1e-12).sum())/(perms+1)),n=[n,len(b)],median=[float(np.median(a)),float(np.median(b))])
out={}
# ------------------------------------------------------------------ T1
P={i:Z.values[txt==i] for i in ids}
def t1(P):
    M=np.vstack([P[i].mean(0) for i in ids]); R={k:np.full(len(ids),np.nan) for k in('channel gap','incoherence','dispersion','misfit')}
    for a in dict.fromkeys(au):
        te=np.where(au==a)[0]; tr=np.where((au!=a)&~IMI)[0]; c={k:dec(fit(M[np.ix_(tr,ix)],y[tr]),M[np.ix_(te,ix)]) for k,ix in ch.items()}; C=np.array(list(c.values())); m=fit(M[tr],y[tr]); w=m[0]/np.linalg.norm(m[0])
        off=lambda X:np.linalg.norm((X-m[1])-np.outer((X-m[1])@w,w),axis=1)
        R['channel gap'][te]=c['texture']-c['grammar']; R['incoherence'][te]=np.ptp(C,axis=0); R['dispersion'][te]=[dec(m,P[ids[j]]).std() for j in te]; R['misfit'][te]=off(M[te])/np.median(off(M[tr]))
    return R
R=t1(P); k13=[t1({i:p[rng.choice(len(p),min(13,len(p)),replace=False)] for i,p in P.items()}) for _ in range(20)]; R13={k:np.mean([r[k] for r in k13],0) for k in R}
out['T1']={k:dict(vs_old=compare(R[k],IMI,OLD),vs_all_others=compare(R[k],IMI,~IMI),vs_old_13_passages=compare(R13[k],IMI,OLD)) for k in R}
# ------------------------------------------------------------------ T2
TT=re.compile(r'(πρα|\bτα|[αοιυεκσγντ]τα|θαλα|φυλα|ελα|κρει|^η|γλω|κηρυ|μελι|^περι|αλλα|^θα|^δι|χαρα|σφα|πλη)ττ|^τετταρ'); SS=re.compile(TT.pattern.replace('ττ','σσ').replace('τετταρ','τεσσαρ').replace('^τεσσσαρ','^τεσσαρ'))
PAIRS={'ττ/σσ':(TT,SS),'γιγνομαι/γινομαι':(re.compile(r'γιγν(ο|ε|η|ω[μν])'),re.compile(r'^(?!.*(αιγιν|αβοριγιν)).*γιν(ομ|ετ|εσ|ητ|ωμ|ων[τ]|ονται|οντο|οιτο|οιντο|ου$)')),'γιγνωσκω/γινωσκω':(re.compile('γιγνωσκ'),re.compile('γινωσκ')),
       'ξυν/συν':(re.compile('^ξυ[νμγ]'),re.compile('^συ[νμγ]')),'εσ/εισ':(re.compile('^εσ$'),re.compile('^εισ$')),'εθελω/θελω':(re.compile(r'^εθελ'),re.compile(r'^θελ(ω|ει|ησ|ο|ε)')),'ευθυσ/ευθεωσ':(re.compile('^ευθυσ$'),re.compile('^ευθεωσ$'))}
def shares(c,least=10):
    r={}
    for k,(a,b) in PAIRS.items():
        x=sum(v for w,v in c.items() if a.search(w)); z=sum(v for w,v in c.items() if b.search(w)); r[k]=x/(x+z) if x+z>=least else np.nan
    return r
S={i:[l.split() for l in open(f'{core.H}/corpus/greek_texts/{i}.txt')] for i in ids}
sh=pd.DataFrame({i:shares(collections.Counter(w for s in S[i] for w in s)) for i in ids}).T; mix=(4*sh*(1-sh)); 
out['T2']={'mixture':compare(mix.mean(axis=1).values,IMI,OLD),'density':compare(sh.mean(axis=1).values,IMI,OLD),'density vs late Koine':compare(sh.mean(axis=1).values,IMI,KOI),
           'per_pair':{k:dict(mixture=compare(mix[k].values,IMI,OLD,999),old_form_share={n:float(by_author(sh[k].values,m).median()) for n,m in(('old',OLD),('imitators',IMI),('koine',KOI))}) for k in PAIRS},'shares':{i:{k:(None if np.isnan(v) else round(float(v),3)) for k,v in sh.loc[i].items()} for i in ids[OLD|IMI]}}
# robustness: drop each pair, drop each author, and count how many imitators are as consistent as the genuinely old
mx=mix.mean(axis=1).values; O_=by_author(mx,OLD); I_=by_author(mx,IMI); full=lambda q:auc(by_author(q,IMI).values,by_author(q,OLD).values)
out['T2']['robustness']=dict(drop_each_pair={k:full(mix.drop(columns=k).mean(axis=1).values) for k in PAIRS},drop_each_author=[min(v),max(v)] if (v:=[auc(I_.drop(a,errors='ignore').values,O_.drop(a,errors='ignore').values) for a in [*I_.index,*O_.index]]) else None,
    old_authors={k:round(float(v),3) for k,v in O_.sort_values().items()},imitators={k:round(float(v),3) for k,v in I_.sort_values().items()},imitators_no_more_mixed_than_the_most_mixed_old_author=int((I_<=O_.max()).sum()),imitators_below_upper_quartile_of_old=int((I_<=O_.quantile(.75)).sum()),old_above_median_imitator=int((O_>=I_.median()).sum()),
    without_herodotus=compare(mx,IMI,OLD&(ids!='herodotus'),999),koine_after_30bce=compare(mx,IMI,KOI&(y>=-30),999))
six=[('T1',k) for k in R]+[('T2','mixture'),('T2','density')]; p=[out[a][b]['vs_old']['p'] if a=='T1' else out[a][b]['p'] for a,b in six]; o=np.argsort(p); h=np.maximum.accumulate([min(1,(6-j)*p[i]) for j,i in enumerate(o)]); out['holm']={six[i][1]:float(v) for i,v in zip(o,h)}
# ------------------------------------------------------------------ windows of 228 words, measured exactly like the passage table
sys.argv=['','','']; sys.path.insert(0,f'{core.H}/corpus'); import build_greek as bg
raw=D.iloc[:,3:]; keep=raw.loc[:,(raw.std()>0)&(raw.isna().mean()<.2)]; assert list(keep.columns)==feat; mu,sd,med=keep.fillna(keep.median()).mean(),keep.fillna(keep.median()).std(),keep.median()
W=[f[2:] for f in raw if f[:2]=='w_'];G3=[f for f in raw if f[:3]=='c3_'];G4=[f for f in raw if f[:3]=='c4_'];B2=[f for f in raw if f[:3]=='bg_']
def measure(S):
    T=[x for s in S for x in s]; N=len(T); c=collections.Counter(T); t=(' '+' '.join(T)+' ').replace(' ','_'); L=len(t); a3=collections.Counter(t[j:j+3] for j in range(L-2)); a4=collections.Counter(t[j:j+4] for j in range(L-3)); bb=collections.Counter()
    for s in S: bb.update('bg_'+a+'_'+b for a,b in zip(s,s[1:]) if a in bg.FUNC and b in bg.FUNC)
    tb=max(sum(bb.values()),1); r=bg.named(S,T); r.update({'w_'+w:1000*c[w]/N for w in W}); r.update({g:1000*a3[g[3:]]/L for g in G3}); r.update({g:1000*a4[g[3:]]/L for g in G4}); r.update({b:1000*bb[b]/tb for b in B2}); return r
def cut(S,size):
    o,b,n=[],[],0
    for s in S:
        b.append(s); n+=len(s)
        if n>=size: o.append(b); b,n=[],0
    return o
z=lambda rows:((pd.DataFrame(rows)[feat].fillna(med)-mu)/sd).values
chk=z([measure(x) for x in cut(S['thucydides'],500)[:20]]); print('window code against the passage table: max difference',np.abs(chk-P['thucydides'][:20]).max())
WIN={}
for i in ids[OLD|IMI|KOI]:
    w=cut(S[i],228); w=[w[j] for j in sorted(rng.choice(len(w),min(40,len(w)),replace=False))]; WIN[i]=(z([measure(x) for x in w]),[shares(collections.Counter(t for s in x for t in s),2) for x in w])
print('median window length',np.median([sum(map(len,s)) for i in ids[OLD|IMI] for s in cut(S[i],228)]))
# ------------------------------------------------------------------ T3
def t3(ix):
    pos=np.full(len(ids),np.nan); wp={}; use=OLD|KOI; lab=np.where(OLD,1.,-1.)
    raws=np.full(len(ids),np.nan)
    for a in dict.fromkeys(au[use]):                       # held-out scores for the two reference corpora
        te=np.where((au==a)&use)[0]; tr=np.where((au!=a)&use)[0]; raws[te]=dec(fit(M[np.ix_(tr,ix)],lab[tr]),M[np.ix_(te,ix)])
    lo,hi=by_author(raws,KOI).mean(),by_author(raws,OLD).mean()
    for a in dict.fromkeys(au[OLD|KOI|IMI]):
        te=np.where((au==a)&(OLD|KOI|IMI))[0]; tr=np.where((au!=a)&use)[0]; m=fit(M[np.ix_(tr,ix)],lab[tr]); pos[te]=(dec(m,M[np.ix_(te,ix)])-lo)/(hi-lo)
        for j in te: wp[ids[j]]=(dec(m,WIN[ids[j]][0][:,ix])-lo)/(hi-lo)
    late=KOI&(y>=-30); f=lambda k:float((by_author(pos,k)>.5).mean()); fw=lambda k:float(pd.Series({i:(wp[i]>.5).mean() for i in ids[k]}).groupby(au[k]).mean().mean())
    return dict(old_side={n:f(k) for n,k in(('old',OLD),('koine',KOI),('koine after 30 BCE',late),('imitators',IMI))},median={n:float(by_author(pos,k).median()) for n,k in(('old',OLD),('koine',KOI),('koine after 30 BCE',late),('imitators',IMI))},
        imitators_vs_old=compare(pos,IMI,OLD),imitators_vs_late_koine=compare(pos,IMI,late),old_side_228_words={n:fw(k) for n,k in(('old',OLD),('koine after 30 BCE',late),('imitators',IMI))},per_text={i:float(v) for i,v in zip(ids[IMI|OLD],pos[IMI|OLD])})
allf=list(range(len(feat))); out['T3']={'all features':t3(allf),'grammar only':t3(ch['grammar'])}
# ------------------------------------------------------------------ T4
def t4(ix,A,B,windows=False,perms=999):
    """Pair-held-out AUC: every (imitator author, old author) pair is predicted by a model that saw neither."""
    use=np.where(A|B)[0]; names=list(dict.fromkeys(au[use])); isA={n:bool(A[(au==n)&(A|B)].any()) for n in names}; T={n:np.where((au==n)&(A|B))[0] for n in names}; X=M[:,ix]
    def run(lab,full=False):
        pa=[n for n in names if lab[n]]; pb=[n for n in names if not lab[n]]; L=np.zeros(len(ids)); L[use]=[1. if lab[au[j]] else -1. for j in use]; w=[];s=[];ws=[]
        for a in pa:
            for b in pb:
                tr=np.array([j for j in use if au[j] not in(a,b)]); m=fit(X[tr],L[tr]); sa,sb=dec(m,X[T[a]]),dec(m,X[T[b]]); w.append((sa[:,None]>sb[None]).mean())
                if full:
                    g=gen[T[a]][:,None]==gen[T[b]][None]
                    if g.any(): s.append((sa[:,None]>sb[None])[g].mean())
                    if windows:
                        va=np.concatenate([dec(m,WIN[ids[j]][0][:,ix]) for j in T[a]]); vb=np.concatenate([dec(m,WIN[ids[j]][0][:,ix]) for j in T[b]]); ws.append((va[:,None]>vb[None]).mean())
        return np.mean(w),(np.mean(s) if s else np.nan),(np.mean(ws) if ws else np.nan),len(s)
    o=run(isA,True); g=np.random.default_rng(2); v=np.array(list(isA.values())); N=np.array([run(dict(zip(names,g.permutation(v))))[0] for _ in range(perms)]) if perms else np.array([])
    return dict(auc=float(o[0]),same_genre_auc=float(o[1]),same_genre_pairs=o[3],auc_228_words=float(o[2]),authors=[int(v.sum()),int((~v).sum())],p=float((1+(N>=o[0]-1e-12).sum())/(perms+1)) if perms else None,null_median=float(np.median(N)) if perms else None)
out['T4']={'all features':t4(allf,IMI,OLD,True),'grammar only':t4(ch['grammar'],IMI,OLD,True),'words only':t4(ch['lexicon'],IMI,OLD,True,0),'without Herodotus':t4(allf,IMI,OLD&(ids!='herodotus'),True,0),'imitators vs Koine after 30 BCE':t4(allf,IMI,KOI&(y>=-30),True)}
# ------------------------------------------------------------------ T5, the consistency criterion at Song length
wm,wd=np.full(len(ids),np.nan),np.full(len(ids),np.nan)
for j,i in enumerate(ids):
    if i in WIN: q=pd.DataFrame(WIN[i][1]); wm[j]=(4*q*(1-q)).mean(axis=1).mean(); wd[j]=q.mean(axis=1).mean()
def single(f):
    v={i:pd.DataFrame(WIN[i][1]).pipe(f).mean(axis=1).dropna().values for i in ids[OLD|IMI]}; a=[ids[IMI&(au==n)] for n in dict.fromkeys(au[IMI])]; b=[ids[OLD&(au==n)] for n in dict.fromkeys(au[OLD])]
    return float(np.mean([auc(np.concatenate([v[i] for i in p]),np.concatenate([v[i] for i in q])) for p in a for q in b]))
out['T5']={'mixture, one window against another':single(lambda q:4*q*(1-q)),'density, one window against another':single(lambda q:q),'mixture, averaged over windows':compare(wm,IMI,OLD)}
# ------------------------------------------------------------------ T6
CODE=dict(libanius=3,arrian_anabasis=3,philostratus_sophists=3,aristides_sacred=3,lucian=2,cassius_dio=2,maximus_tyre=2,dio_chrysostom=2,pausanias=2,dionysius_antiquities=2,plutarch_lives=1,plutarch_moralia=1)
pr=np.empty(len(y))
for a in dict.fromkeys(au): te=np.where(au==a)[0]; tr=np.where((au!=a)&~IMI)[0]; pr[te]=dec(fit(M[tr],y[tr]),M[te])
s,b=np.polyfit(y[~IMI],pr[~IMI],1); e=pr-(b+s*y); late=(y>=-30)&~IMI; k=np.array([j for j,i in enumerate(ids) if i in CODE]); c=np.array([CODE[ids[j]] for j in k]); r=spearman(c,e[k]); N=np.array([spearman(rng.permutation(c),e[k]) for _ in range(9999)])
out['T6']=dict(displacement_vs_contemporaries=compare(e,IMI,late),strictness_spearman=float(r),strictness_p=float((1+(abs(N)>=abs(r)-1e-12).sum())/10000),median_by_strictness={str(q):float(np.median(e[k][c==q])) for q in(3,2,1)},per_text={ids[j]:float(e[j]) for j in np.where(IMI)[0]},ordinary_contemporaries_median=float(np.median(e[late])))
save('archaizing',out)
if __name__=='__main__':
    import json
    q=json.loads(json.dumps(out)); 
    for k in('T3',): [v.pop('per_text') for v in q[k].values()]
    q['T2'].pop('shares'); print(json.dumps(q,indent=1,ensure_ascii=False))
