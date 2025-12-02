import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pickle
import datetime as dt
import pandas as pd
import cartopy.crs as ccrs
import matplotlib.colors as mpcolor

import data.extract_LMDZiso
from utils import Projection_lib as pj_lib, Profil_gen

#===============================================================
# load data
#===============================================================

path = './data/'
data_input = 'pickle' # 'pickle' or 'nc'

# option 1: embedded files (pickle) -> requires the same version of pandas
# TODO : add variable description and units
if data_input == 'pickle':
    with open(path + 'prec_LMDZ', 'rb') as fichier:
        # precipitation amount in kg.m2.day-1
        prec_LMDZ = pickle.load(fichier)
    with open(path + 'sp_LMDZ', 'rb') as fichier:
        # mean surface pressure in hPa
        sp_LMDZ = pickle.load(fichier)
    with open(path + 'temp_LMDZ', 'rb') as fichier:
        # mean daily surface temperature in Kelvin
        temp_LMDZ = pickle.load(fichier)
    with open(path + 'precipd18_LMDZ', 'rb') as fichier:
        # mean isotopique composition of precipitation in per mil
        precipd18_LMDZ = pickle.load(fichier)
    with open(path + 'precipdD_LMDZ', 'rb') as fichier:
        # mean isotopique composition of precipitation in per mil
        precipdD_LMDZ = pickle.load(fichier)
    with open(path + 'mask_ocean_LMDZ', 'rb') as fichier:
        # boolean mask for Antarctique definition
        mask_ocean_LMDZ = pickle.load(fichier)
    with open(path + 'elevation', 'rb') as fichier:
        # high resolution elevation measurements in meters
        elevation = pickle.load(fichier)

elif data_input == 'nc':
    data.extract_LMDZiso.extract_and_save(path)
    with open(path + 'prec_LMDZ', 'rb') as fichier:
        # precipitation amount in kg.m2.day-1
        prec_LMDZ = pickle.load(fichier)
    with open(path + 'sp_LMDZ', 'rb') as fichier:
        # mean surface pressure in hPa
        sp_LMDZ = pickle.load(fichier)
    with open(path + 'temp_LMDZ', 'rb') as fichier:
        # mean daily surface temperature in Kelvin
        temp_LMDZ = pickle.load(fichier)
    with open(path + 'precipd18_LMDZ', 'rb') as fichier:
        # mean isotopique composition of precipitation in per mil
        precipd18_LMDZ = pickle.load(fichier)
    with open(path + 'precipdD_LMDZ', 'rb') as fichier:
        # mean isotopique composition of precipitation in per mil
        precipdD_LMDZ = pickle.load(fichier)
    with open(path + 'mask_ocean_LMDZ', 'rb') as fichier:
        # boolean mask for Antarctique definition
        mask_ocean_LMDZ = pickle.load(fichier)
    with open(path + 'elevation', 'rb') as fichier:
        # high resolution elevation measurements in meters
        elevation = pickle.load(fichier)
#     # TODO : message d'erreur
else:
    raise ValueError("data not found: see zenodo for LMDZ_iso_outputs : (https://zenodo.org/records/17779965) AND Pangea for topography (https://doi.pangaea.de/10.1594/PANGAEA.741917) ")

#=====================================================================================================
#elevation :  Extract coordinates to plot contour levels
#=====================================================================================================

ind_lat = elevation['lat'] < -60
ind_lat = np.where(ind_lat)[0]

lon, lat = np.meshgrid(elevation['lon'], elevation['lat'][ind_lat])
X, Y = pj_lib.stereosouth_lonlat2xy(lon, lat)

#===============================================================
# define test cases:
#===============================================================

# TODO : convert icecores = pd.DataFrame(np.c_[X, Y], columns=['lon', 'lat'])
LON = [122.0, 135.28, 11.6]
LAT = [-80.0, -69.64, -71.3]
NAME = ['DC', 'ASUMA Stop0', 'IC10NAB5']

ice_core_list = {'DC': {'lon': 122.0, 'lat': -80.0},
            'ASUMA Stop0': {'lon': 135.28, 'lat': -69.64},
            'IC10NAB5': {'lon': 11.6, 'lat': -71.3}}

ice_core = pd.DataFrame.from_dict(ice_core_list, orient= 'index')
#======================================================================================================
# Plot Map of accu
#======================================================================================================

mean_accu = prec_LMDZ.sum(dim='time') / 46
# Niveaux de contour spécifiés pour les altitudes (m)
contour_levels = [10, 1000, 2000, 3000]

fig, ax = plt.subplots(num=1, subplot_kw={'projection': ccrs.SouthPolarStereo()})

# Définir la limite de la carte à l'Antarctique
ax.set_extent([-180, 180, -90, -65], crs=ccrs.PlateCarree())

# Ajouter une grille de coordonnées
ax.gridlines()

cmap = plt.cm.get_cmap('plasma')

im2 = mean_accu.where(mask_ocean_LMDZ).plot.pcolormesh(ax=ax,
            x='lon',
            y='lat',
            add_colorbar=False,
            add_labels=True,
            transform=ccrs.PlateCarree(),
            # shading='nearest',
            cmap=cmap,
            norm=mpcolor.SymLogNorm(linthresh=0.5, linscale=0.03, vmin=20, vmax=300, base=10),
            )

cb1 = plt.colorbar(im2, orientation= "vertical")
cb1.set_label(label= 'log scale (mm of we)')
plt.title('Mean annual accumulation (mm of we)')

contour = ax.contour(X*1e3, Y*1e3, elevation.isel(lat=slice(ind_lat[0], ind_lat[-1]+1))['height'], levels=contour_levels, colors='black', linewidths=2)

for ic in ice_core.index:
    plt.plot(ice_core.lon[ic], ice_core.lat[ic], 'ro', markersize=5, markeredgecolor='black', linewidth=1, transform=ccrs.Geodetic())
    plt.text(ice_core.lon[ic], ice_core.lat[ic], ic, fontweight='bold', transform=ccrs.Geodetic())

#===========================================
# selecting grid point:

prec_LMDZ = prec_LMDZ.sel(lon = ice_core.lon, lat = ice_core.lat, method="nearest")
sp_LMDZ = sp_LMDZ.sel(lon = ice_core.lon, lat = ice_core.lat, method="nearest")
temp_LMDZ = temp_LMDZ.sel(lon = ice_core.lon, lat = ice_core.lat, method="nearest")
precipd18_LMDZ = precipd18_LMDZ.sel(lon = ice_core.lon, lat = ice_core.lat, method="nearest")
precipdD_LMDZ = precipdD_LMDZ.sel(lon = ice_core.lon, lat = ice_core.lat, method="nearest")
#========================================================================================================================

time_LMDZ = prec_LMDZ.time.values
time_LMDZ = time_LMDZ.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

#=====================================================================================================================

# Define surface density OR density function
rho_array = xr.DataArray([400.], dims="poly")
rho_array = rho_array.broadcast_like(sp_LMDZ)

depth_max = np.nanmax((prec_LMDZ.sum(dim='time') / rho_array.isel(poly=-1) * 997) / 1000) #total amount of snow in m
res = 1e-3 #snow resolution of calculation of the VFC (m)
depth_comput = np.arange(0, depth_max, res)

#define stratigraphic noise:
#HERE same for all sites: can be specific, like for rho with rho_array
noise_level = 0
noise_scale = 0

#==============================================================================
#Run VFC and plot:
#==============================================================================

i=1
for ic in ice_core.index:
    ind = np.where(ice_core.index == ic)[0][0]

    prec = prec_LMDZ.isel(lon = ind, lat = ind)
    sp = sp_LMDZ.isel(lon = ind, lat = ind)
    temp = temp_LMDZ.isel(lon = ind, lat = ind)
    d18Op = precipd18_LMDZ.isel(lon = ind, lat = ind)
    precipdD = precipdD_LMDZ.isel(lon = ind, lat = ind)
    rho = rho_array.isel(lon = ind, lat = ind)

    # delete unused dimensions
    temp = temp.squeeze()
    prec = prec.squeeze()
    precipd18O = d18Op.squeeze()
    precipdD = precipdD.squeeze()
    sp = sp.squeeze()

    # convert into ndarray
    temp = temp.values
    prec = prec.values
    precipd18O = precipd18O.values
    precipdD = precipdD.values
    sp = sp.values
    rho = rho.values

    depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = Profil_gen.Profile_gen_1D(time_LMDZ, temp, prec, precipd18O, precipdD, sp, rho, noise_level, noise_scale, depth_comput)

    #=========================
    #PLOT
    # =========================
    plt.figure(i+1)

    plt.plot(depth, d18O, color='black', linestyle='-', label='interm. + dens.')
    plt.plot(depth, d18O_diff, color='red', linestyle='-', label='interm. + dens. + diff.')

    plt.title(ic + ' | ' + 'mean annual accu (mm of we): ' + str(np.round(mean_accu.sel(lon = ice_core.lon[ic], lat = ice_core.lat[ic], method="nearest").values)))

    plt.ylabel("d18O")
    plt.xlabel('depth (m)')

    plt.legend()

    i = i+1
#================================================================================
plt.show()
