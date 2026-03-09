import xarray as xr
import numpy as np
from src import VFC_generator
from data import extract_LMDZiso
import scipy.stats
import matplotlib.pyplot as plt
import datetime as dt
import pickle
import time as tm

def delta_from_q(iso, qiso, qtot):
    Rsmow = {'18O': 2005.2e-6, 'D': 155.76e-6}
    """
    return delta for isotope "iso"
    :param iso: string, '18O' or 'D'
    :param qiso: array, in kg kg-1 or kg m-2
    :param qtot: array, in kg kg-1 or kg m-2
    :return: delta, unity
    """
    Riso = qiso / qtot
    delta = (Riso / Rsmow[iso] - 1.) * 1000.
    return delta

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
# path = 'D:/data/LMDZ_iso_NEW/'
# outputs = './data/'
# extract_LMDZiso.extract_and_save(path, outputs)

path = 'C:/Users/cleroy/PycharmProjects/glacio-psm/data/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

#
#
#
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

#===========================================
# selecting grid point:
LON = [122.0, ]
LAT = [-80.0, ]
NAME = ['DC']
prec_LMDZ = prec_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
sp_LMDZ = sp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
temp_LMDZ = temp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
precipd18_LMDZ = prec_d18.sel(lon = LON, lat = LAT, method="nearest")
precipdD_LMDZ = prec_dD.sel(lon = LON, lat = LAT, method="nearest")
#========================================================================================================================

time_LMDZ = prec_LMDZ.time.values
time = time_LMDZ.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

#=====================================================================================================================
# delete unused dimensions
temp = temp_LMDZ.squeeze()
prec = prec_LMDZ.squeeze()
precipd18O = precipd18_LMDZ.squeeze()
precipdD = precipdD_LMDZ.squeeze()
sp = sp_LMDZ.squeeze()

#convert into ndarray
temp = temp.values
prec = prec.values
precipd18O = precipd18O.values
precipdD = precipdD.values
sp = sp.values
rho = [400.] #ou un polynome

# rho = rho*np.ones(len(time))
# rho = np.random.uniform(350, 450, len(time))


depth_max = (np.sum(prec) / np.mean(rho) * 997) /1000 #total amount of snow in m
res = 1e-3 #snow resolution for calculation of the VFC (m)
depth_comput = np.arange(0, depth_max, res) #computation grid for VFC (mètre)

#define stratigraphic noise:
noise_level = 0
noise_scale = 0

#===============================================================================
#VFC
#===============================================================================
start_time = tm.time()

depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = VFC_generator.Virtual_Firn_Core_generator_1D(
    time, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput,
    rho_surface = None,
    rho_profil = None,
    rho_profil_model='Snowpack')

end_time = tm.time()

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

plt.figure(1)
plt.title('isotopic signal vs Depth')
plt.plot(depth, d18O, label='interm. + compaction')
plt.plot(depth, d18O_diff, label='interm. + compaction + diffusion')
plt.xlabel('depth(m)')
plt.ylabel('d18 (per mil)')
plt.legend()
#===========================================
# Resampling icecore
#===========================================
resolution = 0.005 #in meters of snow
#  m of snow :
depth_max = 10
depth_out = np.arange(resolution, depth_max, resolution)

time_resampled = scipy.stats.binned_statistic(depth, time, bins=depth_out)[0]
d18O_resampled = scipy.stats.binned_statistic(depth, d18O, bins=depth_out)[0]
d18O_diff_resampled = scipy.stats.binned_statistic(depth, d18O_diff, bins=depth_out)[0]
dD_resampled = scipy.stats.binned_statistic(depth, dD, bins=depth_out)[0]
dD_diff_resampled = scipy.stats.binned_statistic(depth, dD_diff, bins=depth_out)[0]
rho_resampled = scipy.stats.binned_statistic(depth, rho, bins=depth_out)[0]
sigma18_resampled = scipy.stats.binned_statistic(depth, sigma18, bins=depth_out)[0]
sigmaD_resampled = scipy.stats.binned_statistic(depth, sigmaD, bins=depth_out)[0]

time_dt = fonction_convert_to_datetime(time)
time_resampled_dt = fonction_convert_to_datetime(time_resampled)

plt.figure(2)
plt.title('Time vs isotopic signal')
plt.plot(time_dt, d18O_diff, label='interm. + compaction + diffusion')
plt.plot(time_resampled_dt, d18O_diff_resampled, label='interm. + compaction + diffusion + resampling')
plt.xlabel('depth(m)')
plt.ylabel('d18 (per mil)')
plt.legend()

plt.show()