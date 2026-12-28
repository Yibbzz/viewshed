# Cuts the centred 801 x 801 windows. Usage: python prepare.py DIR (DIR holds the source DEMs named below).
import os, sys
from osgeo import gdal
gdal.UseExceptions()
SRC = dict(wellington='BQ31_10000_0304.tiff', maiden='maiden_castle_dtm1m.tif', iowa='iowa3dep.tif', kansas='kansas3dep.tif', alps='alps.tif')
os.makedirs('dem', exist_ok=True)
for name, f in SRC.items():
    d = gdal.Open(os.path.join(sys.argv[1], f))
    x, y = (d.RasterXSize - 801) // 2, (d.RasterYSize - 801) // 2
    gdal.Translate(f'dem/{name}.tif', d, srcWin=[x, y, 801, 801], outputType=gdal.GDT_Float32)
