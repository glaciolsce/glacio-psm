import xarray as xr
import numpy as np
from glacio_psm import VFC_generator
import matplotlib.pyplot as plt
import datetime as dt
import time as tm
import pandas as pd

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
#path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'
path = '/home/aooms/THESE/data/glacio-psm-dataclds/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

evap_DC = pd.read_csv(path +'lmdz_DC2.csv')
evap_DC["time_counter"] = pd.to_datetime(evap_DC["time_counter"])
evap_DC = evap_DC.set_index("time_counter")
evap_DC = evap_DC['evap']

#===========================================
# selecting grid point:
LON = [123.3 ]
LAT = [-75.1 ]
NAME = ['DC']

# LON = [0.1]
# LAT = [-75.0 ]
# NAME = ['EDML']

prec_LMDZ = prec_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
sp_LMDZ = sp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
temp_LMDZ = temp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
precipd18_LMDZ = prec_d18.sel(lon = LON, lat = LAT, method="nearest")
precipdD_LMDZ = prec_dD.sel(lon = LON, lat = LAT, method="nearest")
#========================================================================================================================

time_LMDZ = prec_LMDZ.time.values
time_in = time_LMDZ.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

#=====================================================================================================================
# delete unused dimensions
temp = temp_LMDZ.squeeze()
prec = prec_LMDZ.squeeze()
precipd18O = precipd18_LMDZ.squeeze()
precipdD = precipdD_LMDZ.squeeze()
sp = sp_LMDZ.squeeze()

#convert into ndarray
temp = temp.values.astype('float64')
prec = prec.values.astype('float64')
precipd18O = precipd18O.values.astype('float64')
precipdD = precipdD.values.astype('float64')
sp = sp.values.astype('float64')


evap_DC = evap_DC.values*2*3600*24 #passage en kg.m2.day (factor 2 is a correction for LMDZ outputs to fit obs.)

#===============================================================================
#VFC
#===============================================================================
start_time = tm.time()

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = VFC_generator.Virtual_Firn_Core_generator_1D(
#     time, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput)

depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    # precipd18O=precipd18O,
    # precipdD=precipdD,
    res = 1e-3,
    sp=sp,
    rho_profil='HL'))

dexc = dD - 8 * d18O

depth_diff, time, d18O_diff, dD_diff, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    # precipd18O=precipd18O,
    # precipdD=precipdD,
    res = 1e-3,
    sp=sp,
    rho_profil='HL',
    diffusion='seasonal'))

dexc_diff = dD_diff - 8 * d18O_diff

depth_meta, time, d18O_meta, dD_meta, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    # precipd18O=precipd18O,
    # precipdD=precipdD,
    res = 1e-3,
    sp=sp,
    rho_profil='HL',
    metamorphism = 'timeloop',
    firn_temperature_profile = 'analytic',
    diffusion='seasonal'))

end_time = tm.time()
dexc_meta = dD_meta - 8 * d18O_meta

elapsed_time = end_time - start_time
print(f"Temps écoulé : {elapsed_time} secondes")
#==================================================================
#plot
#==================================================================

# if needed for maps:
# # ========================================================
# # Mask ocean:
# # ========================================================
# # path_model_outputs = 'C:/Users/cleroy/Documents/donnees_temp/'
# mask_ocean = xr.open_mfdataset(path_model_outputs + 'pourc_lic_LMDZ6iso-nd144climato_201608_day_ANT.nc')[
#     'pourc_lic'].mean('time_counter')
# mask_ocean = mask_ocean > 0
# mask_ocean = mask_ocean.assign_coords(lon=(mask_ocean.lon + 180) % 360 - 180)
# mask_ocean = mask_ocean.transpose('lon', 'lat')
#
# # ========================================================
# # elevation:
# # ========================================================
#
# file_path_surface_height = path_topography + 'Antarctica_topo_data_Timmermann.nc'
# elevation = xr.open_dataset(file_path_surface_height)

fig,ax = plt.subplots()

plt.title('isotopic signal vs Depth')
plt.plot(depth, d18O, label='interm. + compaction',alpha=.5)
plt.plot(depth_diff, d18O_diff, label='interm. + compaction + diffusion')
plt.plot(depth_meta, d18O_meta, label='interm. + compaction + diffusion + meta')

plt.xlabel('depth(m)')
plt.ylabel('d18 (per mil)')
plt.legend()

fig,ax = plt.subplots()

plt.title('isotopic signal vs Depth')
plt.plot(depth, dexc, label='interm. + compaction',alpha=.5)
plt.plot(depth_diff, dexc_diff, label='interm. + compaction + diffusion')
plt.plot(depth_meta, dexc_meta, label='interm. + compaction + diffusion + meta')

plt.xlabel('depth(m)')
plt.ylabel('d-excess (per mil)')
plt.legend()

#===========================================
# Resampling icecore
#===========================================
# resolution = 0.005 #in meters of snow
# #  m of snow :
# depth_max = 10
# depth_out = np.arange(resolution, depth_max, resolution)
#
# time_resampled = scipy.stats.binned_statistic(depth, time, bins=depth_out)[0]
# d18O_resampled = scipy.stats.binned_statistic(depth, d18O, bins=depth_out)[0]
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
# plt.legend()

plt.show()