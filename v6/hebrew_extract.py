"""
Hebrew passage table from ETCBC/BHSA 2021.     python hebrew_extract.py [path to bhsa/tf/2021]

Writes data/hebrew_passages.csv.gz (features f_*, criteria k_*), data/hebrew_verses.pkl (per-verse variant counts).
Books are found by BHSA's own Latin `book` feature, never by a section lookup, whose language depends on which
optional name files are installed (v5 silently lost 17 of 25 books that way).
BHSA is CC BY-NC 4.0; so are these files, which is why they are not in the repository.
"""
import os,sys,json,collections,re,numpy as np,pandas as pd
from tf.fabric import Fabric
H=os.path.dirname(os.path.abspath(__file__)); LOC=sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/text-fabric-data/github/ETCBC/bhsa/tf/2021')
api=Fabric(locations=LOC,silent='deep').load('otype book chapter verse lex sp pdp vt vs ps nu gn prs prs_ps st typ function rela language g_cons vbe nme nametype voc_lex_utf8',silent='deep')
F,L=api.F,api.L; BOOK={F.book.v(b):b for b in F.otype.s('book')}
assert len(BOOK)==39 and 'Jesaia' in BOOK
R=lambda *a:sorted(x for p in a for x in(range(p[0],p[1]+1) if isinstance(p,tuple) else [p]))
LAT=dict(Amos='Amos',Hosea='Hosea',Micah='Micha',Zephaniah='Zephania',Nahum='Nahum',Habakkuk='Habakuk',Lamentations='Threni',Ezekiel='Ezechiel',Obadiah='Obadia',
  Joel='Joel',Jonah='Jona',Malachi='Maleachi',Haggai='Haggai',Ezra='Esra',Nehemiah='Nehemia',Esther='Esther',Ecclesiastes='Ecclesiastes')
ORACLE=R((1,6),(8,10),(12,16),(19,20),(22,23),(30,31),(46,51))
UNIT={k:[(v,None)] for k,v in LAT.items()}
UNIT.update(Isaiah_1=[('Jesaia',R((1,39)))],Isaiah_2=[('Jesaia',R((40,55)))],Isaiah_3=[('Jesaia',R((56,66)))],Zechariah_1=[('Sacharia',R((1,8)))],Zechariah_2=[('Sacharia',R((9,14)))],
  Chronicles=[('Chronica_I',None),('Chronica_II',None)],Daniel=[('Daniel',R(1,(8,12)))],Jer_oracle=[('Jeremia',ORACLE)])
CORE=dict(Isaiah_1=[('Jesaia',R((1,12),(15,23),(28,33)))],Micah=[('Micha',R((1,3)))],Jer_oracle=[('Jeremia',R((1,6),(8,10),(12,16),(19,20),(22,23)))])
SOURCE=dict(Jer_prose=[('Jeremia',sorted(set(range(1,53))-set(ORACLE)))],Lev_H=[('Leviticus',R((17,26)))],Lev_P=[('Leviticus',R((1,16)))],
  D_code=[('Deuteronomium',R((12,26)))],D_frame=[('Deuteronomium',R((1,11),(27,31),(33,34)))],
  D=[('Deuteronomium',R((1,31),(33,34)))],
  P=[('Genesis',[1,5,9,11,17,23,25,35,36,46,48]),('Exodus',R((6,7),12,16,(25,31),(35,40))),('Leviticus',R((1,27))),('Numeri',R((1,10),(13,20),(25,36)))],     # Genesis 6 was in both P and JE in v5
  JE=[('Genesis',R((2,4),(7,8),(12,16),(18,22),24,(26,34),(37,45),47,(49,50))),('Exodus',R((1,5),(8,11),13,14,(17,24),(32,34))),('Numeri',R((11,12),(21,24)))],
  Joshua=[('Josua',None)],Judges=[('Judices',None)],Samuel=[('Samuel_I',None),('Samuel_II',None)],Kings=[('Reges_I',None),('Reges_II',None)])
heb=lambda w:F.language.v(w)=='Hebrew'
def words(spec):
    for b,ch in spec:
        for c in L.d(BOOK[b],'chapter'):
            if ch is None or int(F.chapter.v(c)) in ch: yield from (w for w in L.d(c,'word') if heb(w))
def passages(ws,size=500):
    V=[];last=None
    for w in ws:
        v=L.u(w,'verse')[0]
        if v!=last: V.append([]);last=v
        V[-1].append(w)
    out,buf=[],[]
    for v in V:
        buf+=v
        if len(buf)>=size: out.append(buf);buf=[]
    if buf:
        if out and len(buf)<size/2: out[-1]+=buf
        else: out.append(buf)
    return out
C=collections.Counter; hw=[w for w in F.otype.s('word') if heb(w)]; top=lambda it,k:[x for x,_ in C(it).most_common(k)]
LEX=top((F.lex.v(w) for w in hw),250); POS=top((F.sp.v(w) for w in hw),14); TYP=top((F.typ.v(p) for p in F.otype.s('phrase')),12); FUN=top((F.function.v(p) for p in F.otype.s('phrase')),16); REL=top((F.rela.v(c) for c in F.otype.s('clause')),12)
UT={F.lex.v(l) for l in F.otype.s('lex') if F.sp.v(l)=='subs' and (F.voc_lex_utf8.v(l) or '').endswith('\u05d5\u05bc\u05ea')}
def feats(ws):                                                                   # identical definitions to v5's released table
    n=len(ws); k=1000/n; f={}; lex=C(F.lex.v(w) for w in ws); sp=[F.sp.v(w) for w in ws]; pc=C(sp); bg=C(zip(sp,sp[1:])); pd_=C(F.pdp.v(w) for w in ws)
    for x in LEX: f['lex_'+x]=k*lex[x]
    for x in POS: f['pos_'+x]=k*pc[x]; f['pdp_'+x]=k*pd_[x]
    for a in POS:
        for b in POS: f[f'pb_{a}_{b}']=k*bg[a,b]
    vb=[w for w in ws if F.sp.v(w)=='verb']; nv=max(len(vb),1); vt=C(F.vt.v(w) for w in vb); vs=C(F.vs.v(w) for w in vb); vx=C((F.vt.v(w),F.vs.v(w)) for w in vb); f['verb_rate']=k*len(vb)
    for x in ['perf','impf','wayq','impv','infc','infa','ptca','ptcp']: f['vt_'+x]=k*vt[x]; f['vtf_'+x]=vt[x]/nv
    for x in ['qal','hif','piel','nif','pual','hit','hof','hsht','poal','poel']: f['vs_'+x]=k*vs[x]; f['vsf_'+x]=vs[x]/nv
    for a in ['perf','impf','wayq','impv','ptca']:
        for b in ['qal','hif','piel','nif']: f[f'vx_{a}_{b}']=vx[a,b]/nv
    for ft,vals in(('ps',['p1','p2','p3']),('nu',['sg','pl','du']),('gn',['m','f']),('st',['a','c','e'])):
        c=C(getattr(F,ft).v(w) for w in ws)
        for v in vals: f[f'{ft}_{v}']=k*c[v]
    pr=C(F.prs.v(w) for w in ws); f['prs_any']=k*sum(v for x,v in pr.items() if x not in('absent','n/a',None))
    for x in ['W','J','M','K','H','HM','NW','MW']: f['prs_'+x]=k*pr[x]
    ph={p for w in ws for p in L.u(w,'phrase')}; cl={c for w in ws for c in L.u(w,'clause')}; se={s for w in ws for s in L.u(w,'sentence')}; np_,nc,ns=len(ph),len(cl),len(se)
    t=C(F.typ.v(p) for p in ph); u=C(F.function.v(p) for p in ph); r=C(F.rela.v(c) for c in cl)
    for x in TYP: f['typ_'+x]=t[x]/np_
    for x in FUN: f['fun_'+x]=u[x]/np_
    for x in REL: f['rela_'+x]=r[x]/nc
    f.update(phrase_len=n/np_,clause_len=n/nc,cl_per_sent=nc/ns,ph_per_clause=np_/nc,sent_len=n/ns); return f
WAY={'Way0','WayX','WaYX'}; WQT={'WQt0','WQtX'}                                  # verb-initial only; v5 also counted we-X-qatal
# name: (sign the literature is said to predict, "v5" = one of the 12 usable signed criteria of the submitted paper)
CRIT=dict(ani_rate=1,asher_rate=-1,ut_nouns=1,anoki_rate=-1,qahal_share=1,infabs_rate=-1,ani_share=1,construct_rate=-1,weqatal_share=1,suffix_rate=-1,biqqesh_share=1,wayyiqtol_rate=-1)
def crit(ws):                                                                    # numerator and denominator, so that books can be pooled exactly
    n=len(ws); l=C(F.lex.v(w) for w in ws); S=set(ws); ct=C()
    for c in {c for w in ws for c in L.u(w,'clause')}:
        if L.d(c,'word')[0] in S: ct[F.typ.v(c)]+=1
    way=sum(ct[x] for x in WAY); wq=sum(ct[x] for x in WQT); ani,ank=l['>NJ'],l['>NKJ']
    return dict(ani_rate=(ani,n),asher_rate=(l['>CR'],n),ut_nouns=(sum(l[x] for x in UT),n),anoki_rate=(ank,n),qahal_share=(l['QHL/'],l['QHL/']+l['<DH/']),
      infabs_rate=(sum(F.vt.v(w)=='infa' for w in ws),n),ani_share=(ani,ani+ank),construct_rate=(sum(F.st.v(w)=='c' and F.sp.v(w)=='subs' for w in ws),n),weqatal_share=(wq,wq+way),
      suffix_rate=(sum(F.prs_ps.v(w) not in('NA',None) for w in ws),n),biqqesh_share=(l['BQC['],l['BQC[']+l['C>L[']),wayyiqtol_rate=(sum(F.vt.v(w)=='wayq' for w in ws),n))
def main():
    man={t['id']:t for s in('training','holdouts') for t in json.load(open(f'{H}/corpus/hebrew_corpus.json'))[s]}; rows=[]
    for kind,U in(('dated',UNIT),('core',CORE),('source',SOURCE)):
        for u,spec in U.items():
            for i,p in enumerate(passages(words(spec))):
                r=dict(passage=f'{u}_{i:03d}',unit=u,kind=kind,n_words=len(p),chapter=F.chapter.v(L.u(p[0],'chapter')[0])); r.update({'f_'+a:b for a,b in feats(p).items()})
                for a,(x,y) in crit(p).items(): r['kn_'+a]=x; r['kd_'+a]=y
                rows.append(r)
    D=pd.DataFrame(rows); os.makedirs(f'{H}/data',exist_ok=True); D.to_csv(f'{H}/data/hebrew_passages.csv.gz',index=False)
    g=D[D.kind=='dated'].groupby('unit').size(); assert set(g.index)==set(man) and g.sum()==281,(g.sum(),set(man)^set(g.index)); print(len(D),'passages;',g.sum(),'in',len(g),'dated books')
    verses()
PAIR=dict(ani=({'>NJ'},{'>NKJ'}),she=({'C'},{'>CR'}),malkut=({'MLKWT/'},{'MMLKH/','MLWKH/'}),qahal=({'QHL/'},{'<DH/'}),im=({'<M'},{'>T=='}),zaaq=({'Z<Q['},{'Y<Q['}),amad=({'<MD['},{'QWM['}))
SHARE=dict(ani=1,she=1,malkut=1,qahal=1,im=1,zaaq=1,amad=1,infabs=-1,yah=1,david=1,objsfx=1,otehem=1,min=1,nunpar=-1)  # fixed by the audit's advocate before seeing results
def verses():
    FIN={'perf','impf','wayq','impv'}; NA=(None,'NA')
    def yb(w):
        if F.sp.v(w)!='nmpr' or 'pers' not in(F.nametype.v(w) or ''): return None
        g=F.g_cons.v(w); return (g[:-3],0) if g.endswith('JHW') else (g[:-2],1) if g.endswith('JH') else None
    seen=collections.defaultdict(set)
    for w in hw:
        b=yb(w)
        if b: seen[b[0]].add(b[1])
    both={b for b in seen if len(seen[b])==2}; rows=[]
    for bn,b in BOOK.items():
        for v in L.d(b,'verse'):
            ws=[w for w in L.d(v,'word') if heb(w)]
            if not ws: continue
            r=C()
            for i,w in enumerate(ws):
                lx,sp,vt,ps=F.lex.v(w),F.sp.v(w),F.vt.v(w),F.prs_ps.v(w)
                for k,(a,o) in PAIR.items():
                    if lx in a: r[k,1]+=1
                    elif lx in o: r[k,0]+=1
                if sp=='verb':
                    if vt=='infa': r['infabs',1]+=1
                    elif vt in FIN: r['infabs',0]+=1
                    if vt in FIN and ps not in NA: r['objsfx',1]+=1
                    if vt=='impf' and F.nu.v(w)=='pl' and F.gn.v(w)!='f' and F.ps.v(w) in('p2','p3') and ps in NA:
                        if F.vbe.v(w)=='WN': r['nunpar',1]+=1
                        elif F.vbe.v(w)=='W': r['nunpar',0]+=1
                if lx=='>T' and ps not in NA: r['objsfx',0]+=1
                if lx=='DWD==/': r['david',int(F.g_cons.v(w)=='DWJD')]+=1
                y=yb(w)
                if y and y[0] in both: r['yah',y[1]]+=1
                if sp=='subs' and F.nu.v(w)=='pl' and F.nme.v(w) in('WT','WTJ') and F.prs.v(w) in('M','HM'): r['otehem',int(F.prs.v(w)=='HM')]+=1
                if lx=='MN' and ps in NA and i+1<len(ws) and F.lex.v(ws[i+1])!='H' and F.sp.v(ws[i+1]) in('subs','adjv'): r['min',int(F.g_cons.v(w)=='MN')]+=1
            rows.append(dict(book=bn,ch=int(F.chapter.v(v)),v=int(F.verse.v(v)),lex=[F.lex.v(w) for w in ws],**{f'{k}|{j}':r[k,j] for k in SHARE for j in(0,1)}))
    pd.DataFrame(rows).to_pickle(f'{H}/data/hebrew_verses.pkl')
if __name__=='__main__': main()
