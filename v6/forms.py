"""Seven choices of form in which Attic and later Greek differ.  Used by run_archaizing.py and edition_check.py."""
import re,numpy as np
TT=re.compile(r'(πρα|\bτα|[αοιυεκσγντ]τα|θαλα|φυλα|ελα|κρει|^η|γλω|κηρυ|μελι|^περι|αλλα|^θα|^δι|χαρα|σφα|πλη)ττ|^τετταρ'); SS=re.compile(TT.pattern.replace('ττ','σσ').replace('τετταρ','τεσσαρ').replace('^τεσσσαρ','^τεσσαρ'))
PAIRS={'ττ/σσ':(TT,SS),'γιγνομαι/γινομαι':(re.compile(r'γιγν(ο|ε|η|ω[μν])'),re.compile(r'^(?!.*(αιγιν|αβοριγιν)).*γιν(ομ|ετ|εσ|ητ|ωμ|ων[τ]|ονται|οντο|οιτο|οιντο|ου$)')),'γιγνωσκω/γινωσκω':(re.compile('γιγνωσκ'),re.compile('γινωσκ')),
       'ξυν/συν':(re.compile('^ξυ[νμγ]'),re.compile('^συ[νμγ]')),'εσ/εισ':(re.compile('^εσ$'),re.compile('^εισ$')),'εθελω/θελω':(re.compile(r'^εθελ'),re.compile(r'^θελ(ω|ει|ησ|ο|ε)')),'ευθυσ/ευθεωσ':(re.compile('^ευθυσ$'),re.compile('^ευθεωσ$'))}
def shares(c,least=10):
    r={}
    for k,(a,b) in PAIRS.items():
        x=sum(v for w,v in c.items() if a.search(w)); z=sum(v for w,v in c.items() if b.search(w)); r[k]=x/(x+z) if x+z>=least else np.nan
    return r
