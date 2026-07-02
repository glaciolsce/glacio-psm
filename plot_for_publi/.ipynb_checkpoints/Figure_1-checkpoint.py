import xarray as xr
import numpy as np
from glacio_psm import VFC_generator
# from src.utils import utils
# from scipy.signal import welch
import scipy.stats
import nitime
import matplotlib.pyplot as plt
# from scipy.interpolate import interp1d
import pandas as pd
import matplotlib as mpl

#===================================================================

def resample(parameter, axis, weight, newaxis):

    if newaxis[0] > newaxis[-1]:

        newaxis = np.concatenate([newaxis, [0]])

        newaxis = np.flip(newaxis)
        axis = np.flip(axis)
        parameter = np.flip(parameter)
        weight = np.flip(weight)

        ind = np.argwhere(~np.isnan(parameter))

        sum_yz, _ = np.histogram(axis[ind], bins=newaxis, weights=parameter[ind] * weight[ind])
        sum_z, _ = np.histogram(axis[ind], bins=newaxis, weights=weight[ind])

        # sum_yz, _ = np.histogram(axis, bins=newaxis, weights=parameter * weight)
        # sum_z, _ = np.histogram(axis, bins=newaxis, weights=weight)

        parameter_res = sum_yz / sum_z

        parameter_res = np.flip(parameter_res)

    else:
        if newaxis[0] > 0:
            newaxis = np.concatenate([[0], newaxis])
        else:
            diff = np.mean(np.diff(newaxis))
            newaxis = np.concatenate([newaxis, [newaxis[-1] + diff]])

        ind = np.argwhere(~np.isnan(parameter))

        sum_yz, _ = np.histogram(axis[ind], bins=newaxis, weights=parameter[ind] * weight[ind])
        sum_z, _ = np.histogram(axis[ind], bins=newaxis, weights=weight[ind])

        # sum_yz, _ = np.histogram(axis, bins=newaxis, weights=parameter * weight)
        # sum_z, _ = np.histogram(axis, bins=newaxis, weights=weight)

        parameter_res = sum_yz / sum_z

    return parameter_res[:]

def mtm_psd(signal, fs=1., detrend=True, NW=2.5):
    # a simple wrapper for nitime multi-taper-method-psd

    # linear detrending
    if detrend:
        xs = np.array(range(len(signal)))
        a, b = scipy.stats.linregress(xs, signal, alternative='two-sided')[:2]
        trend = a * xs + b
        signal = signal - trend

    ff, psd = nitime.algorithms.multi_taper_psd(
        signal, NW=NW, adaptive=False, jackknife=False, Fs=fs, sides='onesided'
    )[:2]

    return ff, psd

def logsmooth_python(psd, f, dflog=0.005):
    psd_smooth = np.zeros_like(psd)

    for i in range(len(f)):
        sigma = f[i] * (np.exp(dflog) - np.exp(-dflog))

        # éviter division par zéro
        if sigma == 0:
            psd_smooth[i] = psd[i]
            continue

        w = np.exp(-(f - f[i])**2 / (2 * sigma**2))

        w /= np.sum(w)
        psd_smooth[i] = np.sum(psd * w)

    return psd_smooth

#===================================================================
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

evap_DC = 2**(evap_DC.values>0)*evap_DC.values*3600*24 #passage en kg.m2.day (factor 2 is a correction for LMDZ outputs to fit obs.)

rho = [300] #ou un polynome

# rho = rho*np.ones(len(time))
# rho = np.random.uniform(350, 450, len(time))

depth_max = (np.sum(prec) / np.mean(rho) * 997) /1000 #total amount of snow in m
res = 1e-2 #snow resolution for calculation of the VFC (m)
depth_comput = np.arange(0, 10, res) #computation grid for VFC (mètre)

#define stratigraphic noise:
noise_level = 0
noise_scale_m = 0

NW_range = [2]
rho_profil = [0, 350]
#===================================================================
# thinning_file = pd.read_excel('C:/Users/cleroy/Documents/Thinning_temp_EDC.xlsx')
#
# start = pd.to_datetime(time_LMDZ[0]).year
# end = pd.to_datetime(time_LMDZ[-1]).year
#
# n_years = end - start + 1  # = 46
# factor = int(500000 / n_years)
#
# prec = np.tile(prec, factor)
# temp = np.tile(temp, factor)
# precipd18O = np.tile(precipd18O, factor)
# precipdD = np.tile(precipdD, factor)
#
# time_in = np.arange(len(precipdD), dtype=np.int64) * 86400
#===================================================================
# Test de thining
#===================================================================
# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D(
#     time_in, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput, d18_from_temp=True,
#     rho_profil=None, thinning_profil=None))
#
# plt.figure(1)
# plt.plot(depth, d18O_from_temp_diff, label='basic thinning model and borehole temp = cte')
# plt.figure(2)
# plt.plot(depth, sigma18)
# # plt.plot(depth, sigma18_ice, label='ice')
# # plt.plot(depth, sigma18_firn, label='firn')
# plt.legend()
# # #===================================================================
# # # Test de thining
# # #===================================================================
# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD =(
#     VFC_generator.Virtual_Firn_Core_generator_1D(
#     time_in, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput, d18_from_temp=True,
#     rho_profil=None, thinning_profil=thinning_file))
#
# plt.figure(1)
# plt.plot(depth, d18O_from_temp_diff, label='thinning model from AL')
# plt.ylabel('d18')
# plt.xlabel('depth (m)')
# # plt.plot(depth, sigma18_ice, label='ice')
# # plt.plot(depth, sigma18_firn, label='firn')
# plt.legend()
#
# plt.show()
#
# plt.figure(3)
# plt.plot(depth, sigma18)
# plt.ylabel('d18')
# plt.xlabel('depth (m)')
# # plt.plot(depth, sigma18_ice, label='ice')
# # plt.plot(depth, sigma18_firn, label='firn')
# plt.legend()


# #===============================================================================
# #VFC
# #===============================================================================

# x = time_in
# y = temp
#
# i = 2.5
#
# fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
# for ax in ax_fig:
#     ax.set_box_aspect(1)  # chaque subplot devient carré
# ax = ax_fig[0]
#
# nan_mask = ~np.isnan(y)
#
# ax.plot(x[nan_mask], y[nan_mask],
#          color='red')
#
# ax.set_xlabel('Depth (m s.e.)')
# ax.set_ylabel('δ¹⁸O (per mil)')
# ax.legend()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
#
# frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (time_in[1] - time_in[0]), detrend=True, NW=i)
#
# psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
#
# ax = ax_fig[1]
#
# ax.loglog(frequencies, psd_smooth, linewidth=2, label="climatic signal", color='red')
# ax.set_xlabel('Frequency (1/m)')
# ax.set_ylabel('PSD')
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# plt.tight_layout()
# plt.legend()
# plt.savefig("figure_1_a.pdf",
#             format='pdf',
#             dpi=300,
#             bbox_inches='tight')



res = 1e-2

# #============================================================================
# #Temperature at cte precip
# #============================================================================
print("TEMPERATURE AT CONSTANT PRECIP")

prec_cte = np.mean(prec)*np.ones(np.shape(prec))


depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec_cte,
    res = res,
    sp=sp))

x = depth
y = d18O

NW_range = [2]

#pd.DataFrame(y,index=x).to_csv('1a.csv')

for i in NW_range:

    fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
    for ax in ax_fig:
        ax.set_box_aspect(1)  # chaque subplot devient carré
    ax = ax_fig[0]

    nan_mask = ~np.isnan(y)

    ax.plot(x[nan_mask], y[nan_mask],
             color='red')

    ax.set_xlabel('Depth (m s.e.)')
    ax.set_ylabel('δ¹⁸O (per mil)')
    ax.set_ylim([-70, -42])
    ax.set_xlim([0, 3])
    #ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)

    psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

    ax = ax_fig[1]

    ax.loglog(frequencies, psd_smooth, linewidth=2, label="climatic signal", color='red')
    ax.set_xlabel('Frequency (1/m)')
    ax.set_ylabel('PSD')
    ax.set_xlim([0.1, 100])
    ax.set_ylim([0.001, 11])
    ax.set_ylim([0.001, 40])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend()
    plt.savefig("figure_1_a.pdf",
                format='pdf',
                dpi=300,
                bbox_inches='tight')

# # # #============================================================================
# # # #precip interm.
# # # #============================================================================
print("PRECIP INTERMITENCY")

# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D_meta_simu(
#     time_in, temp, prec, precipd18O, precipdD,  0.5, 2, depth_comput, sp, d18_from_temp=True,
#     rho_profil=rho_profil))

depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    res = res,
    sp=sp
    ))

x = depth
y = d18O

#pd.DataFrame(y,index=x).to_csv('1b.csv')


for i in NW_range:

    fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
    for ax in ax_fig:
        ax.set_box_aspect(1)  # chaque subplot devient carré
    ax = ax_fig[0]

    nan_mask = ~np.isnan(y)

    ax.plot(x[nan_mask], y[nan_mask],
             color='green')

    ax.set_xlabel('Depth (m s.e.)')
    ax.set_ylabel('δ¹⁸O (per mil)')
    ax.set_ylim([-70, -42])
    ax.set_xlim([0, 3])
    #ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)

    psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

    ax = ax_fig[1]

    ax.loglog(frequencies, psd_smooth, linewidth=2, label="Intermittent virtual core", color='green')
    ax.set_xlabel('Frequency (1/m)')
    ax.set_ylabel('PSD')
    ax.set_xlim([0.1, 100])
    ax.set_ylim([0.001, 40])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend()

    plt.tight_layout()
    plt.legend()
    plt.savefig("figure_1_b.pdf",
                format='pdf',
                dpi=300,
                bbox_inches='tight')

# # #============================================================================
# # # stratigraphic noise + sublimation + metamorphism
# # #============================================================================
# #todo un FVC_generator uniquement pour ajouter un metamorphism simulé
print("STRAT. NOISE + SUBL. + META")

rho_profil = [0, 350] #densité cte de 350 (comme à la surface)

# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D_meta_simu(
#     time_in, temp, prec, precipd18O, precipdD,  0.5, 2, depth_comput, sp, d18_from_temp=True,
#     rho_profil=None, evap=evap_DC, metamorphism=True))

depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    res = res,
    sp=sp,
    noise_level=0.5,
    noise_scale_m=2e-2,
    evap_flux=evap_DC,
    sublimation = 'timeloop',
    metamorphism = 'timeloop',
    firn_temperature_profile = 'analytic'))

x = depth
y = d18O

#pd.DataFrame(y,index=x).to_csv('1c.csv')


for i in NW_range:

    fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
    for ax in ax_fig:
        ax.set_box_aspect(1)  # chaque subplot devient carré
    ax = ax_fig[0]

    nan_mask = ~np.isnan(y)

    ax.plot(x[nan_mask], y[nan_mask],
             color='orange')

    ax.set_xlabel('Depth (m s.e.)')
    ax.set_ylabel('δ¹⁸O (per mil)')
    ax.set_ylim([-70, -42])
    ax.set_xlim([0, 3])
    #ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)

    psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

    ax = ax_fig[1]

    ax.loglog(frequencies, psd_smooth, linewidth=2, label="Surface module", color='orange')
    ax.set_xlabel('Frequency (1/m)')
    ax.set_ylabel('PSD')
    ax.set_xlim([0.1, 100])
    ax.set_ylim([0.001, 40])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend()

    plt.tight_layout()
    plt.legend()
    plt.savefig("figure_1_c.pdf",
                format='pdf',
                dpi=300,
                bbox_inches='tight')

# # #============================================================================
# # #densification:
# # #============================================================================
print("DENSIFICATION")
# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D_meta_simu(
#     time_in, temp, prec, precipd18O, precipdD,  0.5, 2, depth_comput, sp, d18_from_temp=True,
#     rho_profil=None, evap=evap_DC, metamorphism=True))

depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    res = res,
    sp=sp,
    noise_level=0.5,
    noise_scale_m=2e-2,
    evap_flux=evap_DC,
    metamorphism='timeloop',
    sublimation='timeloop',
    rho_profil='HL')) # Herron-Langway densification

x = depth
y = d18O

#pd.DataFrame(y,index=x).to_csv('1d.csv')


for i in NW_range:

    fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
    for ax in ax_fig:
        ax.set_box_aspect(1)  # chaque subplot devient carré
    ax = ax_fig[0]

    nan_mask = ~np.isnan(y)

    ax.plot(x[nan_mask], y[nan_mask],
             color='green')

    ax.set_xlabel('Depth (m s.e.)')
    ax.set_ylabel('δ¹⁸O (per mil)')
    ax.set_ylim([-70, -42])
    ax.set_xlim([0, 3])
    #ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)

    psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

    ax = ax_fig[1]

    ax.loglog(frequencies, psd_smooth, linewidth=2, label="firn densification", color='green')
    ax.set_xlabel('Frequency (1/m)')
    ax.set_ylabel('PSD')
    ax.set_xlim([0.1, 100])
    ax.set_ylim([0.001, 40])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend()

    plt.tight_layout()
    plt.legend()
    plt.savefig("figure_1_d.pdf",
                format='pdf',
                dpi=300,
                bbox_inches='tight')

# # #============================================================================
# # #firn diffusion:
# # #============================================================================
print("FIRN DIFFUSION")
# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D_meta_simu(
#     time_in, temp, prec, precipd18O, precipdD,  0.5, 2, depth_comput, sp, d18_from_temp=True,
#     rho_profil=None, evap=evap_DC, metamorphism=True))
depth, time, d18O, dD, rho = (
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in,
    temp,
    prec,
    res = res,
    rho_profil='HL',
    #diffusion = 'mean',
    diffusion = 'seasonal',
    sp=sp,
    noise_level=0.5,
    noise_scale_m=2e-2,
    evap_flux=evap_DC,
    metamorphism='timeloop',
    sublimation='timeloop'))


x = depth
y = d18O

#pd.DataFrame(y,index=x).to_csv('1e.csv')


for i in NW_range:

    fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
    for ax in ax_fig:
        ax.set_box_aspect(1)  # chaque subplot devient carré
    ax = ax_fig[0]

    nan_mask = ~np.isnan(y)

    ax.plot(x[nan_mask], y[nan_mask],
             color='orange', rasterized=False)

    ax.set_xlabel('Depth (m s.e.)')
    ax.set_ylabel('δ¹⁸O (per mil)')
    ax.set_ylim([-70, -42])
    ax.set_xlim([0, 3])
    #ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)

    psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

    ax = ax_fig[1]

    ax.loglog(frequencies, psd_smooth, linewidth=2, label="firn diffusion", color='orange', rasterized=False)
    ax.set_xlabel('Frequency (1/m)')
    ax.set_ylabel('PSD')
    ax.set_xlim([0.1, 100])
    ax.set_ylim([0.001, 40])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.legend()

    plt.tight_layout()
    plt.legend()
    plt.savefig("figure_1_e.pdf",
                format='pdf',
                dpi=300,
                bbox_inches='tight')

#============================================================================
# ice thinning and diffusion:
#============================================================================
# print('thinning')
# path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/Documents/Thinning_temp_EDC.xlsx'
#
# thinning_file = pd.read_excel(path)
#
# start = pd.to_datetime(time_LMDZ[0]).year
# end = pd.to_datetime(time_LMDZ[-1]).year
#
# n_years = end - start + 1  # = 46
# factor = int(40000 / n_years)
#
# prec = np.tile(prec, factor)
# temp = np.tile(temp, factor)
# precipd18O = np.tile(precipd18O, factor)
# precipdD = np.tile(precipdD, factor)
# evap_DC = np.tile(evap_DC, factor)
#
# time_in = np.arange(len(precipdD), dtype=np.int64) * 86400
#
# res = 1e-2 #snow resolution for calculation of the VFC (m)
# depth_comput = np.arange(0, 2000, res) #computation grid for VFC (mètre)
#
# # depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
# #     VFC_generator.Virtual_Firn_Core_generator_1D_meta_simu(
# #     time_in, temp, prec, precipd18O, precipdD,  0.5, 2, depth_comput, sp, d18_from_temp=True,
# #     rho_profil=None, evap=evap_DC, metamorphism=True, thinning_profil=thinning_file))
#
# depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD = (
#     VFC_generator.Virtual_Firn_Core_generator_1D(
#     time_in,
#     temp,
#     prec,
#     depth_comput = depth_comput,
#     sp=sp,
#     noise_level=0.5,
#     noise_scale_m=2e-2,
#     evap_flux=evap_DC,
#     thinning_profil = thinning_file))
#
# x = depth
# y = d18O_from_temp_diff
#
# for i in NW_range:
#
#     fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))
#
#     for ax in ax_fig:
#         ax.set_box_aspect(1)  # chaque subplot devient carré
#
#     ax = ax_fig[0]
#
#     nan_mask = ~np.isnan(y)
#
#     ax.plot(x[nan_mask], y[nan_mask],
#              color='orange')
#
#     ax.set_xlabel('Depth (m s.e.)')
#     ax.set_ylabel('δ¹⁸O (per mil)')
#     ax.set_xlim([625, 628])
#     ax.set_ylim([-70, -42])
#     ax.legend()
#     ax.spines['top'].set_visible(False)
#     ax.spines['right'].set_visible(False)
#
#     frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True, NW=i)
#
#     psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
#
#     ax = ax_fig[1]
#
#     ax.loglog(frequencies, psd_smooth, linewidth=2, label="ice thinning and diffusion", color='orange')
#     ax.set_xlabel('Frequency (1/m)')
#     ax.set_ylabel('PSD')
#     ax.set_xlim([0.1, 100])
#     ax.set_ylim([0.001, 40])
#     ax.spines['top'].set_visible(False)
#     ax.spines['right'].set_visible(False)
#     plt.tight_layout()
#     plt.legend()
#
#     plt.tight_layout()
#     plt.legend()
#     plt.savefig("figure_1_f.pdf",
#                 format='pdf',
#                 dpi=300,
#                 bbox_inches='tight')

#============================================================================

plt.show()


