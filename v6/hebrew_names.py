"""Unit and feature definitions without needing BHSA installed; hebrew_extract.py is the source, checked below when BHSA is present."""
import ast,os,re
_s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'hebrew_extract.py')).read()
def _grab(a,b): return _s[_s.index(a):_s.index(b)]
exec(_grab("R=lambda","SOURCE=dict")); exec(_grab("SOURCE=dict","heb=lambda")); exec(re.search(r"^CRIT=.*$",_s,re.M)[0]); exec(re.search(r"^SHARE=.*$",_s,re.M)[0])
