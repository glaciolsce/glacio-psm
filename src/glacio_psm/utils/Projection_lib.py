import numpy as np
from pyproj import CRS
from pyproj import Transformer
#import mapbox

def stereosouth_lonlat2xy(lon, lat):
    ''' Convert geodetic lon lat to stereosouth EPSG 3031 coordinates
        Parameters:
            lon (np.array): Geodetic longitude (degree W)
            lat (np.array): Geodetic latitude (degree N)
        Returns:
            xx, yy (np.array, np.array): Stereosouth EPSG 3031 projection coordinates (km)
    '''
    crs_stereosouth = CRS.from_epsg(3031)
    proj_lonlat2xy = Transformer.from_crs(crs_stereosouth.geodetic_crs, crs_stereosouth)
    xx, yy = proj_lonlat2xy.transform(lat, lon)
    return xx/1000., yy/1000.


def stereosouth_xy2lonlat(xx, yy):
    ''' Convert stereosouth EPSG 3031 projection coordinates *in km* to geodetic lon lat
        Parameters:
            xx (np.array): x stereosouth EPSG 3031 projection coordinates (km)
            yy (np.array): y stereosouth EPSG 3031 projection coordinates (km)
        Returns:
            lon, lat (np.array, np.array): Geodetic longitude and latitude (degree W, degree N)
    '''
    crs_stereosouth = CRS.from_epsg(3031)
    proj_xy2lonlat = Transformer.from_crs(crs_stereosouth, crs_stereosouth.geodetic_crs)
    lat, lon = proj_xy2lonlat.transform(xx*1000., yy*1000.)
    return lon, lat



def square_area(xx, yy, dh):
     ''' Compute the area of a stereosouth square box of center coordinate xx, yy and side dh
         Parameters:
             xx (np.array): x stereosouth EPSG 3031 projection coordinates (km)
             yy (np.array): y stereosouth EPSG 3031 projection coordinates (km)
             dh (real): resolution or square box side (km)
         Returns:
             area2d (np.array): area of each grid box (km2)
     '''
     area2d = np.zeros_like(xx)
     for jj, y0 in enumerate(yy):
         for ii, x0 in enumerate(xx):
             lon_ll, lat_ll = stereosouth_xy2lonlat(x0 - dh/2., y0 - dh/2.)
             lon_lr, lat_lr = stereosouth_xy2lonlat(x0 + dh/2., y0 - dh/2.)
             lon_ur, lat_ur = stereosouth_xy2lonlat(x0 + dh/2., y0 + dh/2.)
             lon_ul, lat_ul = stereosouth_xy2lonlat(x0 - dh/2., y0 + dh/2.)
             obj = {'type':'Polygon','coordinates':[[[lon_ll, lat_ll], [lon_lr, lat_lr], [lon_ur, lat_ur],
                                                     [lon_ul, lat_ul], [lon_ll, lat_ll]]]}
             area2d[jj, ii] = area.area(obj) / 10**6

     return area2d