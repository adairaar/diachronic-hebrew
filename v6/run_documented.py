"""Which of the literature-based features can be cited, and do the results depend on the rest?  Hebrew: the 12 criteria.  Greek: the nine late features.
Hebrew: how much of the 12-criteria index rests on proposals that can be cited, and does the prophetic result depend on the rest?
Pages: Young, Rezetko and Ehrensvard, Linguistic Dating of Biblical Texts, vol. 2 (2008), ch. 4, which tabulates features proposed as late. None = not listed there."""
from core import *; import warnings; warnings.filterwarnings('ignore'); from hebrew_names import CRIT,SHARE
PAGE_CRIT=dict(ani_rate=181,anoki_rate=181,ani_share=181,ut_nouns=172,qahal_share=207,infabs_rate=165,weqatal_share=162,wayyiqtol_rate=162,asher_rate=None,construct_rate=None,suffix_rate=None,biqqesh_share=None)
PAGE_SHARE=dict(ani=181,she=210,malkut=197,qahal=207,im=203,zaaq=189,amad=204,infabs=165,yah=192,david=178,objsfx=174,otehem=173,min=176,nunpar=167)
assert set(PAGE_CRIT)==set(CRIT) and set(PAGE_SHARE)==set(SHARE)
# where each Greek feature is documented; None = no source found yet
GREEK_SOURCE=dict(n_opt='Bianconi and Magni 2023: 36-37',f_tt='Rafiyenko and Serzant 2020: 5',n_prt='Bentein 2015: 723',n_inf='Rafiyenko and Serzant 2020: 10-11',f_hina='Papademetriou 2020: 76',f_eis='Rafiyenko and Serzant 2020: 9',f_thelo='Blass 1905: 23',n_men=None,f_kai=None)
def greek():
    ids=pd.read_csv(f'{H}/results/greek_predictions.csv'); X=greek_raw().loc[ids.id]; y=ids.date.values.astype(float); g=ids.genre.values; reg=ids.register.values; rng=np.random.default_rng(2); out={}
    for nm,c in(('all nine',list(GREEK_INDEX)),('the seven documented',[k for k in GREEK_INDEX if GREEK_SOURCE[k]])):
        sg=np.array([GREEK_INDEX[k] for k in c]); out[nm]={}
        for k,m in(('prose_history',g=='prose_history'),('prose_history, non-Atticizing',(g=='prose_history')&(reg!='Atticizing')),('prose_narrative',g=='prose_narrative'),('prose_philosophy',g=='prose_philosophy'),('prose_oratory',g=='prose_oratory'),('all non-Atticizing',reg!='Atticizing'),('Koine',reg=='Koine'),('Classical',reg=='Classical')):
            V=X[m][c]; ix=((V-V.mean())/V.std()*sg).mean(axis=1).values; o=spearman(ix,y[m]); N=np.array([spearman(ix,rng.permutation(y[m])) for _ in range(20000)]); out[nm][k]=dict(n=int(m.sum()),spearman=float(o),p=float((1+(N>=o-1e-12).sum())/20001)); print(nm,k,out[nm][k])
    return out
if __name__=='__main__':
    rng=np.random.default_rng(1); man,D=hebrew(); dated=D[D.kind=='dated']; PRO=[u for u in dict.fromkeys(dated.unit) if man[u]['genre']=='prophecy']; NAR=['Joshua','Judges','Samuel','Kings','Ezra','Nehemiah','Esther','Chronicles']
    y=-np.array([float(man[u]['date_bce']) for u in PRO]); P=dated[dated.unit.isin(PRO)]; core_=pd.concat([P[~P.unit.isin(['Isaiah_1','Micah','Jer_oracle'])],D[D.kind=='core']])
    def V(T,u,c): G=T.groupby('unit').sum(numeric_only=True).loc[u]; return pd.DataFrame({k:G['kn_'+k]/G['kd_'+k].where(G['kd_'+k]>0) for k in c})
    def ix(W,c): return ((W-W.mean())/W.std()*np.array([CRIT[k] for k in c],float)).mean(axis=1)
    DOC=[k for k in CRIT if PAGE_CRIT[k]]; SETS={'all 12 criteria':list(CRIT),'the 8 documented criteria':DOC,'the 8, pronouns counted once':[k for k in DOC if k not in('ani_rate','anoki_rate')]}; out={}
    for nm,c in SETS.items():
        r={}
        for lab,T in(('prophets',P),('without disputed passages',core_)):
            v=ix(V(T,PRO,c),c).values; o=spearman(v,y); N=np.array([spearman(v,rng.permutation(y)) for _ in range(20000)]); r[lab]=dict(spearman=float(o),p_one_sided=float((1+(N>=o-1e-12).sum())/20001))
        A=D[D.unit.isin(NAR+PRO)&D.kind.isin(['dated','source'])]; s=ix(V(A,NAR+PRO,c),c); n=s.loc[NAR].values; q=s.loc[PRO].values; bs=[np.polyfit(y[i]/100,q[i],1)[0] for i in(rng.integers(0,17,17) for _ in range(5000)) if np.ptp(y[i])>0]
        r.update(narrative_per_century=float((n[4:].mean()-n[:4].mean())/2.125),prophecy_slope=float(np.polyfit(y/100,q,1)[0]),prophecy_slope_ci95=np.quantile(bs,[.025,.975]).tolist(),n_criteria=len(c)); out[nm]=r; print(nm,r)
    GR=greek(); json.dump(dict(greek_sources=GREEK_SOURCE,greek_results=GR,pages_criteria=PAGE_CRIT,pages_pairs=PAGE_SHARE,results=out),open(f'{H}/results/documented_criteria.json','w'),indent=1)
