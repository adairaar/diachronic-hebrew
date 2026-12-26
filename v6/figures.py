"""Six figures, drawn only from results/.  Greyscale-safe: every series also differs in marker or line style."""
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B,O,INK,MUT='#2a78d6','#eb6834','#1a1a19','#6b6a65'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':MUT,'axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'text.color':INK,'legend.frameon':False,'pdf.fonttype':42})
R=lambda n:json.load(open(f'{H}/results/{n}.json')); os.makedirs(f'{H}/figures',exist_ok=True)
def done(f,n): f.savefig(f'{H}/figures/{n}.pdf',bbox_inches='tight'); f.savefig(f'{H}/figures/{n}.png',dpi=600,bbox_inches='tight'); plt.close(f); print(n)
bce=lambda v,_:f'{abs(int(v))} BCE' if v<0 else ('1' if v==0 else f'{int(v)} CE')
# 1 Greek prose history, authors held out
import warnings; warnings.filterwarnings('ignore'); spec,M,_,_=greek(); m=(spec.genre=='prose_history').values; y=spec.date_ce.values.astype(float)[m]; _,p=evaluate(M[m],y,spec.author_group.values[m],null=False); r=R('greek_recovery')['prose_history | by author']
f,a=plt.subplots(figsize=(4.6,3.9)); reg=spec.register.values[m]
for q,mk,c in(('Classical','o',B),('Koine','s',O),('Atticizing','^',INK),('LXX','D',MUT)): k=reg==q; a.scatter(y[k],p[k],marker=mk,s=34,color=c,edgecolor='white',linewidth=1,label=q.replace('LXX','Septuagint'),zorder=3)
a.plot([-460,330],[-460,330],color=MUT,lw=.8,ls=(0,(4,3)),zorder=1); a.text(-330,-300,'exact',color=MUT,fontsize=7,rotation=39); a.set(xlabel='True date',ylabel='Date estimated from language alone'); a.xaxis.set_major_formatter(bce); a.yaxis.set_major_formatter(bce); a.set_xticks([-400,-200,0,200]); a.set_yticks([-400,-200,0,200]); a.legend(loc='upper left'); a.set_title(f"Greek prose history: ρ = {r['spearman']:.2f}, 25 texts, authors held out",loc='left',fontsize=8.5); done(f,'figure1_greek_history')
# 2 detection floors, random direction
f,a=plt.subplots(figsize=(4.8,3.3)); G=R('greek_floor'); Q=R('hebrew_detection')['ridge | random']
for d,c,mk,l in((G['detection'],B,'o',"Greek prose history (25 texts)"),(Q['detection'],O,'s','Hebrew prophecy (17 books)')): a.plot([float(x) for x in d],list(d.values()),color=c,marker=mk,ms=5,lw=2,mec='white',label=l)
lo,hi=G['amplitude_95']; a.axvspan(lo,hi,color=MUT,alpha=.14,lw=0); a.text((lo+hi)/2,1.045,'measured Greek change',ha='center',fontsize=7,color=MUT); a.axhline(.8,color=MUT,lw=.8,ls=(0,(4,3))); a.text(3.02,.8,'80%',va='center',fontsize=7,color=MUT); a.set(xlabel='Planted change (passage SDs per century, random direction)',ylabel='Share of trials detected',ylim=(0,1.02),xlim=(0,3)); a.legend(loc='lower right'); done(f,'figure2_detection')
# 3 what each method can see
f,ax=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True); D=R('hebrew_detection')
for a,k,t in zip(ax,('ridge','index'),('Direction learned from the books','Direction supplied by the 12 criteria')):
    for dn,ls,mk,c in(('along criteria','-','o',B),('cosine 0.5',(0,(5,2)),'s',B),('random',(0,(1.5,1.5)),'^',O)): d=D[f'{k} | {dn}']['detection']; a.plot([float(x) for x in d],list(d.values()),ls=ls,marker=mk,ms=4,color=c,lw=1.8,label={'along criteria':'along the criteria','cosine 0.5':'half-aligned with them','random':'random'}[dn])
    a.axhline(.8,color=MUT,lw=.8,ls=(0,(4,3))); a.set_title(t,loc='left',fontsize=8.5); a.set(xlim=(0,3),ylim=(0,1.03),xlabel='Planted change (SDs per century)')
ax[0].set_ylabel('Share of trials detected'); ax[0].legend(title='Planted change runs',loc='lower right',fontsize=7,title_fontsize=7); done(f,'figure3_method_matters')
# 4 the two indices, prophecy and narrative on one scale
I=R('hebrew_indices'); man,_=hebrew(); f,ax=plt.subplots(1,2,figsize=(6.8,3.1)); NAR={'Joshua':-560,'Judges':-560,'Samuel':-560,'Kings':-560,'Ezra':-380,'Nehemiah':-380,'Esther':-300,'Chronicles':-330}
for a,k,t in zip(ax,('criteria12_common_scale','shares14_common_scale'),('12 criteria','14 variant shares')):
    u=I[k]['units']; pr=[x for x in u if x not in NAR]; yp=np.array([-man[x]['date_bce'] for x in pr]); v=np.array([u[x] for x in pr]); a.scatter(yp,v,s=30,color=O,edgecolor='white',lw=1,label='prophecy',zorder=3); b,c=np.polyfit(yp,v,1); g=np.array([-760,-350]); a.plot(g,c+b*g,color=O,lw=2)
    a.scatter(list(NAR.values()),[u[x] for x in NAR],s=32,marker='s',color=B,edgecolor='white',lw=1,label='narrative',zorder=3); e=[np.mean([u[x] for x in q]) for q in(list(NAR)[:4],list(NAR)[4:])]; a.plot([-560,-347],e,color=B,lw=2,ls=(0,(5,2))); a.set_title(t,loc='left',fontsize=8.5); a.set_xlabel('Conventional date (BCE)'); a.xaxis.set_major_formatter(lambda x,_:str(int(-x)))
ax[0].set_ylabel('Index (higher = "later" Hebrew)'); ax[0].legend(loc='upper left',fontsize=7); done(f,'figure4_prophecy_narrative')
# 5 source contrasts
C=R('source_contrasts'); ks=[k for k in C if 'p_holm' in C[k]]; ks=sorted(ks,key=lambda k:C[k]['balanced_acc_blocked']); f,a=plt.subplots(figsize=(5.4,3.3))
for i,k in enumerate(ks):
    c=C[k]; s=c['p_holm']<.05; a.plot([c['null_blocked_median'],c['balanced_acc_blocked']],[i,i],color=MUT,lw=1,zorder=1); a.scatter(c['null_blocked_median'],i,marker='|',s=60,color=MUT,zorder=2); a.scatter(c['balanced_acc_blocked'],i,s=46,color=B if s else 'white',edgecolor=B,lw=1.4,zorder=3)
a.set_yticks(range(len(ks)),[k.replace("1-39","1–39").replace("40-55","40–55").replace("56-66","56–66") for k in ks],color=INK); a.set(xlim=(.25,1.03),xlabel='Balanced accuracy, neighboring passages held out together'); a.set_title('Filled: survives correction for ten contrasts.  Tick: shuffled labels',loc='left',fontsize=8); done(f,'figure5_sources')
# 6 time and distance between prophetic books, against distance between sources
PA=R('paper'); f,ax=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw=dict(width_ratios=[1.25,1],wspace=.32)); a=ax[0]; Q=PA['one_ruler']; nice=lambda k:k.replace('1-39','1–39').replace('40-55','40–55').replace('56-66','56–66').replace('Joshua-Kings','Joshua–Kings').replace('Samuel-Kings','Samuel–Kings')
ks=sorted((k for k in Q if k!='Isaiah 1-39 vs 56-66'),key=lambda k:Q[k]['distance'])
for i,k in enumerate(ks):
    t=k.startswith('prophecy'); c=O if t else B; a.plot(Q[k]['ci95'],[i,i],color=c,lw=1.6,solid_capstyle='round',zorder=2); a.scatter(Q[k]['distance'],i,s=36,marker='s' if t else 'o',color=c,edgecolor='white',lw=1,zorder=3)
a.set_yticks(range(len(ks)),[nice(k) for k in ks],color=INK,fontsize=7); a.set(xlim=(0,21),xlabel='Distance between group means (95% interval)'); a.set_title('(a) Sources and books, and the division at 586',loc='left',fontsize=8)
a=ax[1]; bp=PA['book_pairs']; dd=np.array(list(bp['distances'].values())); a.scatter(dd[:,1],dd[:,0],s=26,color=B,edgecolor='white',lw=.8,zorder=3); a.set_yticks([0,5,10,15,20]); a.set(ylim=(0,21),xlabel='Years between the two books',ylabel='Distance between the two books'); a.set_title(f"(b) {bp['pairs']} pairs of prophetic books: ρ = {bp['rho_with_years']:.2f}".replace('-','−'),loc='left',fontsize=8); done(f,'figure6_time_and_distance')
