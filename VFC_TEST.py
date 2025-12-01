import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pickle
import datetime as dt
import pandas as pd
import cartopy.crs as ccrs
import matplotlib.colors as mpcolor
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
        # Enregistrer le DataFrame dans le fichier
        prec_LMDZ = pickle.load(fichier)
    with open(path + 'sp_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        sp_LMDZ = pickle.load(fichier)
    with open(path + 'prec_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        prec_LMDZ = pickle.load(fichier)
    with open(path + 'temp_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        temp_LMDZ = pickle.load(fichier)
    with open(path + 'precipd18_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        precipd18_LMDZ = pickle.load(fichier)
    with open(path + 'precipdD_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        precipdD_LMDZ = pickle.load(fichier)
    with open(path + 'mask_ocean_LMDZ', 'rb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        mask_ocean_LMDZ = pickle.load(fichier)
    with open(path + 'elevation', 'rb') as fichier:
    # Enregistrer le DataFrame dans le fichier
        elevation = pickle.load(fichier)
# elif data_input == 'nc':
#     # TODO : load netcdf data (xarray)
# else:
#     # TODO : message d'erreur


#### Plots ####


#=====================================================================================================
#elevation :  modeling data
#=====================================================================================================

ind_lat = elevation['lat'] < -60
ind_lat = np.where(ind_lat)[0]

lon, lat = np.meshgrid(elevation['lon'], elevation['lat'][ind_lat])
X, Y = pj_lib.stereosouth_lonlat2xy(lon, lat)

#===============================================================
# test cases:
#===============================================================

# TODO : convert icecores = pd.DataFrame(np.c_[X, Y], columns=['lon', 'lat'])
LON = [122.0, 135.28, 11.6]
LAT = [-80.0, -69.64, -71.3]
NAME = ['DC', 'ASUMA Stop0', 'IC10NAB5']

# ice_core_list = {'DC': {'lon': 122.0, 'lat': -80.0},
#             'ASUMA Stop0': {'lon': 135.28, 'lat': -69.64},
#             'IC10NAB5': {'lon': 11.6, 'lat': -71.3}}

#======================================================================================================
# Plot Map of accu
#======================================================================================================

mean_accu = prec_LMDZ.sum(dim='time') / 46
# Niveaux de contour spécifiés pour les altitudes (m)
contour_levels = [10, 1000, 2000, 3000]

fig, ax = plt.subplots(subplot_kw={'projection': ccrs.SouthPolarStereo()})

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

for i in range(len(NAME)):
    plt.plot(LON[i], LAT[i],'ro', markersize=5, markeredgecolor='black', linewidth=1, transform=ccrs.Geodetic())
    plt.text(LON[i], LAT[i], NAME[i], fontweight='bold', transform=ccrs.Geodetic())

#===========================================
# selecting grid point:

prec_LMDZ = prec_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
sp_LMDZ = sp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
temp_LMDZ = temp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
precipd18_LMDZ = precipd18_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
precipdD_LMDZ = precipdD_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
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
for i in range(len(NAME)):

    prec = prec_LMDZ.isel(lon=i, lat=i)
    sp = sp_LMDZ.isel(lon=i, lat=i)
    temp = temp_LMDZ.isel(lon=i, lat=i)
    d18Op = precipd18_LMDZ.isel(lon=i, lat=i)
    precipdD = precipdD_LMDZ.isel(lon=i, lat=i)
    rho = rho_array.isel(lon=i, lat=i)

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
    plt.figure(i+2)

    plt.plot(depth, d18O, color='black', linestyle='-', label='interm. + dens.')
    plt.plot(depth, d18O_diff, color='red', linestyle='-', label='interm. + dens. + diff.')

    plt.title(NAME[i] + ' | ' + 'mean annual accu (mm of we): ' + str(np.round(mean_accu.sel(lon = LON[i], lat = LAT[i], method="nearest").values)))

    plt.ylabel("d18O")
    plt.xlabel('depth (m)')

    plt.legend()

#================================================================================
plt.show()
