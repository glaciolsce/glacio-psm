import xarray as xr
import numpy as np
from glacio_psm import VFC_generator
from data import extract_LMDZiso
import scipy.stats
import matplotlib.pyplot as plt
import datetime as dt
from numba import guvectorize
import time as tm
import pickle

def convert_to_datetime(timestamp_dates):
    res = dt.datetime(1900, 1, 1)
    if ~np.isnan(timestamp_dates):
        res = dt.datetime.fromtimestamp(float(timestamp_dates))
    return res

fonction_convert_to_datetime = np.vectorize(convert_to_datetime)

#===============================================================
# For an indivudal core
#===============================================================

#===============================================================
# load data
#===============================================================

# path = './data/'
# data_input = 'pickle' # 'pickle' or 'nc'
#
# # option 1: embedded files (pickle) -> requires the same version of pandas
# # TODO : add variable description and units
# if data_input == 'pickle':
#     with open(path + 'prec_LMDZ', 'rb') as fichier:
#         # precipitation amount in kg.m2.day-1
#         prec_LMDZ = pickle.load(fichier)
#     with open(path + 'sp_LMDZ', 'rb') as fichier:
#         # mean surface pressure in hPa
#         sp_LMDZ = pickle.load(fichier)
#     with open(path + 'temp_LMDZ', 'rb') as fichier:
#         # mean daily surface temperature in Kelvin
#         temp_LMDZ = pickle.load(fichier)
#     with open(path + 'precipd18_LMDZ', 'rb') as fichier:
#         # mean isotopique composition of precipitation in per mil
#         precipd18_LMDZ = pickle.load(fichier)
#     with open(path + 'precipdD_LMDZ', 'rb') as fichier:
#         # mean isotopique composition of precipitation in per mil
#         precipdD_LMDZ = pickle.load(fichier)
#     with open(path + 'mask_ocean_LMDZ', 'rb') as fichier:
#         # boolean mask for Antarctique definition
#         mask_ocean_LMDZ = pickle.load(fichier)
#     with open(path + 'elevation', 'rb') as fichier:
#         # high resolution elevation measurements in meters
#         elevation = pickle.load(fichier)
#
# elif data_input == 'nc':
#     extract_LMDZiso.extract_and_save(path)
#     with open(path + 'prec_LMDZ', 'rb') as fichier:
#         # precipitation amount in kg.m2.day-1
#         prec_LMDZ = pickle.load(fichier)
#     with open(path + 'sp_LMDZ', 'rb') as fichier:
#         # mean surface pressure in hPa
#         sp_LMDZ = pickle.load(fichier)
#     with open(path + 'temp_LMDZ', 'rb') as fichier:
#         # mean daily surface temperature in Kelvin
#         temp_LMDZ = pickle.load(fichier)
#     with open(path + 'precipd18_LMDZ', 'rb') as fichier:
#         # mean isotopique composition of precipitation in per mil
#         precipd18_LMDZ = pickle.load(fichier)
#     with open(path + 'precipdD_LMDZ', 'rb') as fichier:
#         # mean isotopique composition of precipitation in per mil
#         precipdD_LMDZ = pickle.load(fichier)
#     with open(path + 'mask_ocean_LMDZ', 'rb') as fichier:
#         # boolean mask for Antarctique definition
#         mask_ocean_LMDZ = pickle.load(fichier)
#     with open(path + 'elevation', 'rb') as fichier:
#         # high resolution elevation measurements in meters
#         elevation = pickle.load(fichier)
# #     # TODO : message d'erreur
# else:
#     raise ValueError("data not found: see zenodo for LMDZ_iso_outputs : (https://zenodo.org/records/17779965) AND Pangea for topography (https://doi.pangaea.de/10.1594/PANGAEA.741917) ")


path = 'C:/Users/cleroy/PycharmProjects/glacio-psm/data/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

#===========================================
# selecting grid point:
#===========================================
# 1 by index
#===========================================
# k = 10
# start = 2
#
# prec = prec_LMDZ.isel(lon=slice(start, int(prec_LMDZ['lon'].shape[0] / k)), lat=slice(start, int(prec_LMDZ['lat'].shape[0] / k)))
# sp = sp_LMDZ.isel(lon=slice(start, int(sp_LMDZ['lon'].shape[0] / k)), lat=slice(start, int(sp_LMDZ['lat'].shape[0] / k)))
# temp = temp_LMDZ.isel(lon=slice(start, int(temp_LMDZ['lon'].shape[0] / k)), lat=slice(start, int(temp_LMDZ['lat'].shape[0] / k)))
# precipd18O = precipd18O_LMDZ.isel(lon=slice(start, int(precipd18O_LMDZ['lon'].shape[0] / k)), lat=slice(start, int(precipd18O_LMDZ['lat'].shape[0] / k)))
# precipdD = precipdD_LMDZ.isel(lon=slice(start, int(precipdD_LMDZ['lon'].shape[0] / k)), lat=slice(start, int(precipdD_LMDZ['lat'].shape[0] / k)))
#
# #===========================================
#2 by coordinates:
#===========================================
lat = slice(-72, -78)
lon = slice(120, 125)

prec = prec_LMDZ.sel(lat=lat, lon=lon)
sp = sp_LMDZ.sel(lat=lat, lon=lon)
temp = temp_LMDZ.sel(lat=lat, lon=lon)
precipd18O = prec_d18.sel(lat=lat, lon=lon)
precipdD = prec_dD.sel(lat=lat, lon=lon)

#===========================================
# Define surface density OR density function
rho = xr.DataArray([400.0], dims="poly")
rho = rho.broadcast_like(sp)

#=============================================
# Define computation resolution of the VFC script
# OPTION : Resolution variable selon le point de grille
# depth_max = (prec.sum(dim='time') / rho.isel(poly=-1) * 997) / 1000 #total amount of snow in m
# res = depth_max/2000 #snow resolution for calculation of the VFC (m)
# depth_comput = np.arange(0, depth_max, res)

depth_max = np.nanmax((prec.sum(dim='time') / rho.isel(poly=-1) * 997) / 1000) #total amount of snow in m
#Attention pour les longues carottes (type 150 metres): très grande taille de matrice ! (OPTION: resolution variable OU impose une taille max plus petite)
res = 1e-3 #snow resolution of calculation of the VFC (m)
depth_comput = np.arange(0, depth_max, res)

depth_comput = xr.DataArray(depth_comput, dims="z")
depth_comput = depth_comput.broadcast_like(sp)

#=========================================
# define stratigraphic noise:

noise_scale = xr.DataArray(0.)
noise_scale = noise_scale.broadcast_like(sp)

noise_level = xr.DataArray(0.)
noise_level = noise_level.broadcast_like(sp)

#========================================================================================================================

time = prec.time.values
time = time.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

time = xr.DataArray(time, dims="time")

# temp = temp.sel(time=time)
# prec = prec.sel(time=time)
# precipd18O = precipd18O.sel(time=time)
# precipdD = precipdD.sel(time=time)

time = time.broadcast_like(sp)
time = time.transpose("time", "lat", "lon")

#=====================================================================================================================
#Parrallelisation of the code
@guvectorize("(float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:], float64[:])",
             "(n), (n), (n), (n), (n), (), (), (), (m) -> (m), (m), (m), (m), (m), (m), (m), (m), (m)")
             # nopython=True, target='parallel'), target='parallel'
def profile_gufunc(time, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput, depth_out, time_out, d18O_out, d18O_diff_out, dD_out, dD_diff_out, rho_out, sigma18_out, sigmaD_out):
    depth_out[:], time_out[:], d18O_out[:], d18O_diff_out[:], dD_out[:], dD_diff_out[:], rho_out[:], sigma18_out[:], sigmaD_out[:] = \
        VFC_generator.Virtual_Firn_Core_generator_1D(time, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput)

#=================================================
# chunk size might be a way to optimise the // of the code
#=================================================
# chunk_size = 20
# time = time.chunk({'lon': chunk_size, 'lat': chunk_size, 'time': -1})
# temp = temp_LMDZ.chunk({'lon': chunk_size, 'lat': chunk_size, 'time': -1})
# prec = prec_LMDZ.chunk({'lon': chunk_size, 'lat': chunk_size, 'time': -1})
# precipd18O = precipd18O.chunk({'lon': chunk_size, 'lat': chunk_size, 'time': -1})
# precipdD = precipdD_LMDZ.chunk({'lon': chunk_size, 'lat': chunk_size, 'time': -1})
# sp = sp_LMDZ.chunk({'lon': chunk_size, 'lat': chunk_size})
# rho = rho.chunk({'lon': chunk_size, 'lat': chunk_size, 'poly': -1})
# noise_level = noise_level.chunk({'lon': chunk_size, 'lat': chunk_size})
# noise_scale = noise_scale.chunk({'lon': chunk_size, 'lat': chunk_size})
# depth_comput = depth_comput.chunk({'lon': chunk_size, 'lat': chunk_size, 'z': -1})

#============================================================================================
# GO !
start_time = tm.time()

depth_out, time_out, d18O_out, d18O_diff_out, dD_out, dD_diff_out, rho_out, sigma18_out, sigmaD_out = xr.apply_ufunc(
    profile_gufunc,
    time.load(),
    temp.load(),
    prec.load(),
    precipd18O.load(),
    precipdD.load(),
    sp.load(),
    # rho.load(),
    noise_level.load(),
    noise_scale.load(),
    depth_comput.load(),
    input_core_dims=[["time"], ["time"], ["time"], ["time"], ["time"], [], [], [], ["z"]],
    output_core_dims=[["z"], ["z"], ["z"], ["z"], ["z"], ["z"], ["z"], ["z"], ["z"]],
    exclude_dims=set(["time"]),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64"), np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)


end_time = tm.time()

elapsed_time = end_time - start_time
print(f"Temps écoulé : {elapsed_time} secondes")
# results with full Antarctica (resulting in cores of 150m...) 17398.510841608047 sec


LON = [123.3]
LAT = [-75.1]
NAME = ['DC']
depth = depth_comput.sel(lon=LON, lat=LAT, method="nearest").values.squeeze()
time = time_out.sel(lon = LON, lat = LAT, method="nearest").values.squeeze()
d18O = d18O_out.sel(lon = LON, lat = LAT, method="nearest").values.squeeze()
d18O_diff = d18O_diff_out.sel(lon = LON, lat = LAT, method="nearest").values.squeeze()

from glacio_psm.utils import utils
time = utils.convert_to_datetime_vectorize(time)
time = utils.convert_to_decimalyear_vectorize(time)

plt.figure(1)
plt.title('Test calculation at DC')
plt.plot(depth, d18O, label = 'd18O ')
plt.plot(depth, d18O_diff, label = 'd18O + diff.')

plt.xlabel('depth (m)')
plt.ylabel('d18O (per mil)')
plt.legend()

plt.figure(2)
plt.title('Test calculation at DC')
plt.plot(time, d18O, label = 'd18O ')
plt.plot(time, d18O_diff, label = 'd18O + diff.')

plt.xlabel('time')
plt.ylabel('d18O (per mil)')
plt.legend()


plt.show()
#===========================================
# Saving outputs icecore in pickle
#===========================================
# path_out = 'D:/Data/VFC_Antarctica_full/'
#
# depth_out.to_netcdf(path_out +'depth_out_1mm_noise_0.nc')
# sigma18_out.to_netcdf(path_out +'sigma18_out_1mm_noise_0.nc')
# sigmaD_out.to_netcdf(path_out +'sigmaD_out_1mm_noise_0.nc')
# d18O_out.to_netcdf(path_out +'d18O_out_1mm_noise_0.nc')
# d18O_diff_out.to_netcdf(path_out +'d18O_diff_out_1mm_noise_0.nc')
# time_out.to_netcdf(path_out +'time_out_1mm_noise_0.nc')
# dD_out.to_netcdf(path_out +'dD_out_1mm_noise_0.nc')
# dD_diff_out.to_netcdf(path_out +'dD_diff_out_1mm_noise_0.nc')
# rho_out.to_netcdf(path_out +'rho_out_1mm_noise_0.nc')

#
# model = '1mm_noise_0'
#
# nb_script = 'a'
#
# with open(path_out + 'depth_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(depth_out, fichier)
#
# with open(path_out + 'time_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(time_out, fichier)
#
# with open(path_out + 'd18O_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_out, fichier)
#
# with open(path_out + 'd18O_diff_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_diff_out, fichier)
#
# with open(path_out + 'dD_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(dD_out, fichier)
#
# with open(path_out + 'dD_diff_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(dD_diff_out, fichier)
#
# with open(path_out + 'rho_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(rho_out, fichier)
#
# with open(path_out + 'sigma18_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(sigma18_out, fichier)
#
# with open(path_out + 'sigmaD_out' + '_' + model,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(sigmaD_out, fichier)

# #===========================================
# # Resampling icecore TODO: the resampling does not take into account the non-constant density (so mass) of each 1mm !
# TODO: Working on Resampling package
# #===========================================
# resolution = 0.005 #in meters of snow
# #  m of snow :
# depth_max = 10
# depth_out = np.arange(resolution, depth_max, resolution)
#
# time_resampled = scipy.stats.binned_statistic(depth_out, time, bins=depth_out)[0]
# d18O_resampled = scipy.stats.binned_statistic(depth_out, d18O, bins=depth_out)[0]
# d18O_diff_resampled = scipy.stats.binned_statistic(depth, d18O_diff, bins=depth_out)[0]
# dD_resampled = scipy.stats.binned_statistic(depth, dD, bins=depth_out)[0]
# dD_diff_resampled = scipy.stats.binned_statistic(depth, dD_diff, bins=depth_out)[0]
# rho_resampled = scipy.stats.binned_statistic(depth, rho, bins=depth_out)[0]
# sigma18_resampled = scipy.stats.binned_statistic(depth, sigma18, bins=depth_out)[0]
# sigmaD_resampled = scipy.stats.binned_statistic(depth, sigmaD, bins=depth_out)[0]
#
# time_dt = fonction_convert_to_datetime(time)
# time_resampled_dt = fonction_convert_to_datetime(time_resampled)
#
# plt.figure(2)
# plt.title('Time vs isotopic signal')
# plt.plot(time_dt, d18O_diff, label='interm. + compaction + diffusion')
# plt.plot(time_resampled_dt, d18O_diff_resampled, label='interm. + compaction + diffusion + resampling')
# plt.xlabel('depth(m)')
# plt.ylabel('d18 (per mil)')
#
# #==========================================================================================================
# # Parallélisation
# #========================================================================================================
#
