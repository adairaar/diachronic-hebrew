"""How much do modern editors change the forms counted in run_archaizing.py?  Every work that the two source collections hold in
more than one Greek file.   python edition_check.py <canonical-greekLit> <First1KGreek>"""
import sys,glob,collections,re,json,numpy as np,pandas as pd,lxml.etree as E
import core; sys.path.insert(0,f'{core.H}/corpus'); import build_greek as b; from forms import shares,PAIRS
g=collections.defaultdict(list)
for r in sys.argv[1:3]:
    for f in glob.glob(f'{r}/data/*/*/*grc*.xml'): p=f.split('/'); g['.'.join((p[-3],p[-2]))].append(f)
out=[]
for k,fs in sorted(g.items()):
    v=[]
    for f in sorted(fs) if len(fs)>1 else []:
        try: t=E.parse(f,E.XMLParser(recover=True,huge_tree=True)).getroot(); c=collections.Counter(w for s in b.sentences(b.text_of(f)) for w in s)
        except Exception: continue
        src=' '.join(' '.join(x.itertext()) for x in t.iterfind('.//{*}sourceDesc')); y=re.findall(r'\b1[5-9]\d\d\b',src); v.append((f.split('/')[-1],int(y[0]) if y else None,sum(c.values()),pd.Series(shares(c))))
    for i in range(len(v)):
        for j in range(i):
            a,z=v[j],v[i]; both=a[3].notna()&z[3].notna()
            if a[1] and z[1] and a[1]!=z[1] and min(a[2],z[2])>=2000 and max(a[2],z[2])<1.15*min(a[2],z[2]) and both.sum()>=2:
                m=[float((4*x[3][both]*(1-x[3][both])).mean()) for x in(a,z)]; out.append(dict(work=k,files=[a[0],z[0]],years=[a[1],z[1]],mixture=m,pairs=int(both.sum())))
d=np.array([abs(o['mixture'][0]-o['mixture'][1]) for o in out]); core.save('edition_check',dict(works=out,n=len(out),median_change=float(np.median(d)),share_changed_by_more_than_a_tenth=float((d>.1).mean()),largest=float(d.max())))
for o in out: print(o['work'],o['years'],np.round(o['mixture'],2),o['pairs'])
print(len(out),np.median(d),(d>.1).mean())
