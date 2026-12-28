import json,glob,numpy as np
R=[json.loads(l) for f in sorted(glob.glob('results/*.jsonl')) for l in open(f)]
print('rows',len(R)); T=['wellington','maiden','iowa','kansas','alps']
print('terrain      tool               wrong%  shown%  hidden%  net%   | median per-obs wrong%  | robust shown/hidden cells')
for t in T:
    for k in ('rustgis_nearest','rustgis_bilinear','gdal','grass_model'):
        q=[r for r in R if r['terrain']==t and r['tool']==k]; A=sum(r['exact'] for r in q); S=sum(r['shown'] for r in q); Hh=sum(r['hidden'] for r in q)
        print(f"{t:12} {k:17} {100*(S+Hh)/A:7.2f} {100*S/A:7.2f} {100*Hh/A:7.2f} {100*(S-Hh)/A:+7.2f} | {np.median([100*(r['shown']+r['hidden'])/r['exact'] for r in q]):6.2f} | {sum(r['shown_robust'] for r in q)}/{sum(r['hidden_robust'] for r in q)}  raw {S}/{Hh} exact {A}")
