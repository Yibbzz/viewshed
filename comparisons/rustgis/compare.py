# RustGIS 0.13.0 viewshed against the exact viewshed on the bilinear surface (viewshed 0.8.0).
import sys, os, json, shutil, subprocess, tempfile, numpy as np, rustgis, viewshed
from osgeo import gdal, osr
gdal.UseExceptions()
name=sys.argv[1]; path=f'dem/{name}.tif'; N=16; H=1.6; R=6371000.0
d=gdal.Open(path); g=d.GetGeoTransform(); dem=d.ReadAsArray().astype('f8'); n=dem.shape[0]
sr=d.GetSpatialRef(); sr.SetAxisMappingStrategy(0); w=osr.SpatialReference(); w.ImportFromEPSG(4326); w.SetAxisMappingStrategy(0)
ct=osr.CoordinateTransformation(sr,w)
rng=np.random.default_rng(20261228); obs=rng.integers(n//4,3*n//4,size=(N,2))
T={k:viewshed.Terrain(dem,g,refraction=1-(1-1/7)*f,earth_radius=R) for k,f in (('e',1),('lo',.98),('hi',1.02))}
s=rustgis.Session(); lay=s.add_data(path)
os.makedirs('results',exist_ok=True)
out=open(f'results/{name}.jsonl','w'); tmp=tempfile.mkdtemp(prefix='tmp_',dir='.')
def rd(p): return gdal.Open(p).ReadAsArray()
for i,(c,r) in enumerate(obs.tolist()):
    x,y=g[0]+(c+.5)*g[1],g[3]+(r+.5)*g[5]; lon,lat,_=ct.TransformPoint(x,y)
    E={k:t.viewshed((x,y),height=H) for k,t in T.items()}; ex=E['e']; V={}
    for m in ('nearest','bilinear'):
        q=s.run('analysis.viewshed',layer=lay.id,lon=lon,lat=lat,height=H,heights=m,name=f'{m}{i}')
        p=f'{tmp}/{m}.tif'
        if os.path.exists(p): os.remove(p)
        s.run('share.exportRaster',layer=q['layer'],path=p); a=rd(p); a=a[0] if a.ndim==3 else a
        assert a.shape==ex.shape and set(np.unique(a))<={0,1} and int((a==1).sum())==q['visibleCells'],(a.shape,np.unique(a)[:5],q)
        assert a[r,c]==1; V['rustgis_'+m]=a==1
        s.remove_layer(q['layer'])
    p=f'{tmp}/g.tif'
    subprocess.run(['gdal_viewshed','-q','-ox',str(x),'-oy',str(y),'-oz',str(H),'-tz','0','-cc',str(6/7),'-md','0','-vv','1','-iv','0','-ov','0',path,p],check=True,stdout=subprocess.DEVNULL)
    V['gdal']=rd(p)==1
    V['grass_model']=viewshed.rviewshed(dem,g,(x,y),observer_height=H,refraction=1/7,earth_radius=R)
    A=int(ex.sum())
    for k,v in V.items():
        out.write(json.dumps(dict(terrain=name,obs=i,col=c,row=r,tool=k,exact=A,shown=int((v&~ex).sum()),hidden=int((ex&~v).sum()),
            shown_robust=int((v&~E['lo']&~E['hi']&~ex).sum()),hidden_robust=int((ex&E['lo']&E['hi']&~v).sum())))+'\n')
out.close(); shutil.rmtree(tmp); print(name,'done')
