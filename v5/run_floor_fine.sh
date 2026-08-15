#!/bin/bash
cd /home/claude/v5
export HEB_FEATURES=/home/claude/big_features_500_v2.csv
python - <<'PY' > results/floor_fine.log 2>&1
import importlib.util as ilu, json, numpy as np
s=ilu.spec_from_file_location('det','detectability.py'); DET=ilu.module_from_spec(s); s.loader.exec_module(DET)
HD,DATA=DET.HD,DET.DATA
d=HD.load_hebrew(genres=("prophecy",),extra_units=())
M,_=DATA.text_means(d); y=d["prior_mu"].astype(float); ok=~np.isnan(y)
da=HD.load_hebrew(genres=("prophecy","narrative","poetry","wisdom","apocalyptic"),extra_units=())
Ma,_=DATA.text_means(da); ga=np.array([str(x) for x in da["genre_of_text"]])
rng=np.random.default_rng(0)
res={"prophecy":DET.report("Hebrew prophecy (fine grid, 200 reps)",M[ok],y[ok],
    np.array(["prophecy"]*int(ok.sum())),rng,M_all=Ma,group_all=ga,
    amps=[0.0,0.5,0.75,1.0,1.25,1.5,1.75,2.0],reps=200)}
json.dump(res,open("results/detectability_hebrew_fine.json","w"),indent=1)
print("FINE FLOOR DONE")
PY
