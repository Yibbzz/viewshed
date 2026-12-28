import sys,json,ctypes,numpy as np,viewshed
from osgeo import gdal
gdal.UseExceptions(); L=ctypes.CDLL('./other_lines.so'); L.run.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_void_p]
t=sys.argv[1]; d=gdal.Open(f'dem/{t}.tif'); g=d.GetGeoTransform(); z=np.ascontiguousarray(d.ReadAsArray().astype('f4')); n=len(z)
T=viewshed.Terrain(z.astype('f8'),g,refraction=1/7,earth_radius=6371000.0)
rows=[r for r in map(json.loads,open(f'results/{t}.jsonl')) if r['tool']=='rustgis_bilinear']; S=H=A=B=0; diff=0
for q in rows:
    E=T.viewshed((g[0]+(q['col']+.5)*g[1],g[3]+(q['row']+.5)*g[5]),height=1.6); o=[np.zeros((n,n),'u1') for _ in 'ab']
    for b in (0,1): L.run(z.ctypes.data,n,q['col'],q['row'],1.6,g[1],b,o[b].ctypes.data)
    a,b=o[0]==1,o[1]==1; diff=max(diff,abs(int(a.sum())-(q['exact']+q['shown']-q['hidden'])))
    A+=int(E.sum()); B+=int((a&~E).sum()); S+=int((b&~E).sum()); H+=int((E&~b).sum())
print(f'{t:11} replica vs RustGIS: max visible-count diff {diff} cells | RustGIS bilinear shown {100*B/A:.2f}% -> both sets of lines {100*S/A:.2f}% (hidden {H})')
