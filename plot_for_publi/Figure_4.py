import xarray as xr
import numpy as np
from glacio_psm import glacio_psm
import scipy.stats
import nitime
import matplotlib.pyplot as plt
import pandas as pd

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
    signal = np.array(signal, copy=True)

    # linear detrending
    if detrend:
        xs = np.array(range(len(signal)))
        a, b = scipy.stats.linregress(xs, signal, alternative='two-sided')[:2]
        trend = a * xs + b
        signal -= trend

    ff, psd = nitime.algorithms.multi_taper_psd(
        signal, NW=NW, adaptive=False, jackknife=False, Fs=fs, sides='onesided'
    )[:2]

    return ff, psd

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'
# path = '/home/aooms/THESE/data/glacio-psm-dataclds/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

LON = [137.4]
LAT = [-68.7 ]
NAME = 'ASUMA'
last_snow_flake = np.datetime64('2017-01','D')

prec_LMDZ = prec_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
prec_LMDZ = prec_LMDZ.sel(time=slice(None, last_snow_flake))
sp_LMDZ = sp_LMDZ.sel(lon = LON, lat = LAT, method="nearest").mean()
temp_LMDZ = temp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
temp_LMDZ = temp_LMDZ.sel(time=slice(None, last_snow_flake))
precipd18_LMDZ = prec_d18.sel(lon = LON, lat = LAT, method="nearest")
precipd18_LMDZ = precipd18_LMDZ.sel(time=slice(None, last_snow_flake))
precipdD_LMDZ = prec_dD.sel(lon = LON, lat = LAT, method="nearest")
precipdD_LMDZ = precipdD_LMDZ.sel(time=slice(None, last_snow_flake))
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
temp = temp.values
prec = prec.values
precipd18O = precipd18O.values
precipdD = precipdD.values
sp = sp.values

accu_LMDZ = np.sum(prec_LMDZ) / ((time_in[-1] - time_in[0]) / (365.25 * 24 * 3600))
accu_LMDZ = accu_LMDZ.values/1000 #=> m of we / year

rho = [300]
depth_max = (np.sum(prec) / np.mean(rho) * 997) /1000 #total amount of snow in m
res = 1e-2 #snow resolution for calculation of the VFC (m)
depth_comput = np.arange(0, 50, res) #computation grid for VFC (mètre)

#define stratigraphic noise:
noise_level = 0
noise_scale = 0
#========================================================================================================================

path = '/Volumes/LSCE/Data/ASUMA/stack_Stop0.xlsx'
Stop_0 = pd.read_excel(path)
# path = '/Volumes/LSCE/Data/ASUMA/stack_Stop5.xlsx'
# Stop_5 = pd.read_excel("D:/Data/ASUMA/stack_Stop5.xlsx")

# time_month = pd.date_range(start="1979-01-31", end="2024-12-31", freq="M")
# time_month = np.flip(time_month.astype('int64') // 1_000_000_000)

rho_profil = np.array([6e-12, -5e-08, 0.0002, 0.3624])*1000
accu_stop0 = 0.22 #m of we / an

precip_factor = accu_LMDZ / accu_stop0

#===================================================================
# d18 from TEMP + diff
#===================================================================

depth, time, d18O_from_temp, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, sp=sp, rho_profil=rho_profil, diffusion='mean')

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O_from_temp)

x = time[ind_nan]
y = d18O_from_temp[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_6_O18_permil'], color='orange', linewidth=1, label="Stop0 #6")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_7_O18_permil'], color='palegreen', linewidth=1, label="Stop0 #7")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_8_O18_permil'], color='cornflowerblue', linewidth=1, label="Stop0 #8")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['ASUMA2016_6_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
frequencies_6, psd_6 = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_7_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_7, psd_7  = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_8_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_8, psd_8  = mtm_psd(signal, fs=fs, detrend=True)


ax.plot(time, d18O_from_temp, color='black', linewidth=1, label="d18 from temp")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

psd_smooth = logsmooth_python(psd_6, frequencies_6, dflog=0.01)
ax.loglog(frequencies_6, psd_smooth, linewidth=0.5, label="Stop0 #6 spectrum", color='orange')
psd_smooth = logsmooth_python(psd_7, frequencies_7, dflog=0.01)
ax.loglog(frequencies_7, psd_smooth, linewidth=0.5, label="Stop0 #7 spectrum", color='palegreen')
psd_smooth = logsmooth_python(psd_8, frequencies_8, dflog=0.01)
ax.loglog(frequencies_8, psd_smooth, linewidth=0.5, label="Stop0 #8 spectrum", color='cornflowerblue')

psd = np.mean(np.column_stack([psd_6, psd_7, psd_8]),1)
frequencies = np.mean(np.column_stack([frequencies_6, frequencies_7, frequencies_8]),1)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=2, label="Mean of individual spectrums", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, label="d18 from temp", color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

plt.suptitle("Interm. + Diffusion")
#===================================================================
# d18 from LMDZ + diff
#===================================================================

depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean')

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_6_O18_permil'], color='orange', linewidth=1, label="Stop0 #6")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_7_O18_permil'], color='palegreen', linewidth=1, label="Stop0 #7")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_8_O18_permil'], color='cornflowerblue', linewidth=1, label="Stop0 #8")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['ASUMA2016_6_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
frequencies_6, psd_6 = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_7_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_7, psd_7  = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_8_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_8, psd_8  = mtm_psd(signal, fs=fs, detrend=True)

ax.plot(time, d18O, color='black', linewidth=1, label="d18 from LMDZ precip.")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

psd_smooth = logsmooth_python(psd_6, frequencies_6, dflog=0.01)
ax.loglog(frequencies_6, psd_smooth, linewidth=0.5, label="Stop0 #6 spectrum", color='orange')
psd_smooth = logsmooth_python(psd_7, frequencies_7, dflog=0.01)
ax.loglog(frequencies_7, psd_smooth, linewidth=0.5, label="Stop0 #7 spectrum", color='palegreen')
psd_smooth = logsmooth_python(psd_8, frequencies_8, dflog=0.01)
ax.loglog(frequencies_8, psd_smooth, linewidth=0.5, label="Stop0 #8 spectrum", color='cornflowerblue')

psd = np.mean(np.column_stack([psd_6, psd_7, psd_8]),1)
frequencies = np.mean(np.column_stack([frequencies_6, frequencies_7, frequencies_8]),1)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=2, label="Mean of individual spectrums", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, label="d18 from temp", color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

plt.suptitle("Interm. + Diffusion")

#===================================================================
# d18 from TEMP + diff + strat. noise
#===================================================================

depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_scale_m=3e-2, noise_level=0.6)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_6_O18_permil'], color='orange', linewidth=1, label="Stop0 #6")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_7_O18_permil'], color='palegreen', linewidth=1, label="Stop0 #7")
ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_8_O18_permil'], color='cornflowerblue', linewidth=1, label="Stop0 #8")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['ASUMA2016_6_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
frequencies_6, psd_6 = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_7_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_7, psd_7  = mtm_psd(signal, fs=fs, detrend=True)

signal = Stop_0['ASUMA2016_8_O18_permil'].to_numpy(copy=True)
fs = 1.0 / period
frequencies_8, psd_8  = mtm_psd(signal, fs=fs, detrend=True)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ precip.")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

psd_smooth = logsmooth_python(psd_6, frequencies_6, dflog=0.01)
ax.loglog(frequencies_6, psd_smooth, linewidth=0.5, label="Stop0 #6 spectrum", color='orange')
psd_smooth = logsmooth_python(psd_7, frequencies_7, dflog=0.01)
ax.loglog(frequencies_7, psd_smooth, linewidth=0.5, label="Stop0 #7 spectrum", color='palegreen')
psd_smooth = logsmooth_python(psd_8, frequencies_8, dflog=0.01)
ax.loglog(frequencies_8, psd_smooth, linewidth=0.5, label="Stop0 #8 spectrum", color='cornflowerblue')

psd = np.mean(np.column_stack([psd_6, psd_7, psd_8]),1)
frequencies = np.mean(np.column_stack([frequencies_6, frequencies_7, frequencies_8]),1)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=2, label="Mean of individual spectrums", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, label="d18 from temp", color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

plt.title("d18 from LMDZ + diff + strat.")
#===================================================================
#
# depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_level=0.6, noise_scale_m=3e-2)
#     # time_in, temp, prec/precip_factor, precipd18O, precipdD,  0.5, 2, depth_comput, sp,
#     # rho_profil=rho_profil)
#
# time = time/(365.5*24*3600) + 1970
#
# ind_nan = ~np.isnan(d18O)
#
# x = time[ind_nan]
# y = d18O[ind_nan]
# rho = rho[ind_nan]
#
# y = resample(y, x, rho, Stop_0['date_year'].values)
# x = Stop_0['date_year'].values
#
# fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))
#
# for ax in ax_fig:
#     ax.set_box_aspect(1)  # chaque subplot devient carré
#
# ax = ax_fig[0]
#
# # nan_mask = ~np.isnan(y)
#
# ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_6_O18_permil'], color='orange', linewidth=1, label="Stop0 #7")
# ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_7_O18_permil'], color='palegreen', linewidth=1, label="Stop0 #8")
# ax.plot(Stop_0['date_year'], Stop_0['ASUMA2016_8_O18_permil'], color='cornflowerblue', linewidth=1, label="Stop0 #9")
#
# period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
# signal = Stop_0['ASUMA2016_6_O18_permil'].to_numpy(copy=True)
# ind_nan = ~np.isnan(signal)
# signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
#                                             fill_value='extrapolate')(Stop_0['date_year'].values)
# fs = 1.0 / period
# frequencies_6, psd_6 = mtm_psd(signal, fs=fs, detrend=True)
#
# signal = Stop_0['ASUMA2016_7_O18_permil'].to_numpy(copy=True)
# fs = 1.0 / period
# frequencies_7, psd_7  = mtm_psd(signal, fs=fs, detrend=True)
#
# signal = Stop_0['ASUMA2016_8_O18_permil'].to_numpy(copy=True)
# fs = 1.0 / period
# frequencies_8, psd_8  = mtm_psd(signal, fs=fs, detrend=True)
#
# psd = np.mean(np.column_stack([psd_6, psd_7, psd_8]),1)
# frequencies = np.mean(np.column_stack([frequencies_6, frequencies_7, frequencies_8]),1)
#
# psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
#
# ax.plot(x, y, color='black', linewidth=1, label="d18 from temp")
#
# ax.set_xlabel('Age (years)')
# ax.set_ylabel('δ¹⁸O (per mil)')
# # ax.set_xlim([625, 628])
# # ax.set_ylim([-70, -42])
# ax.legend()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
#
# ax = ax_fig[1]
#
# ax.loglog(frequencies, psd_smooth, linewidth=1, label="aMean of individual spectrums", color='red')
#
# y = y[~np.isnan(y)]
#
# frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
# psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
# ax.loglog(frequencies, psd_smooth, linewidth=1, label="d18 from LMDZ + strat. noise + diff.", color='black')
#
# ax.set_xlabel('Frequency (1/years)')
# ax.set_ylabel('PSD')
# # ax.set_xlim([0.1, 100])
# # ax.set_ylim([0.001, 40])
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# plt.tight_layout()
# plt.legend()
#
# plt.tight_layout()
# plt.legend()
# plt.savefig("figure_2_d.pdf",
#             format='pdf',
#             dpi=300,
#             bbox_inches='tight')

#===================================================================
# VERSION WITH STACK
#===================================================================
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean')

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O, precipdD, noise_level, noise_scale, depth_comput, sp, rho_profil=rho_profil)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['stack_O18_permil'], color='red', linewidth=1, label="Stop0 Stack")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['stack_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
(frequencies, psd) = mtm_psd(signal, fs=fs, detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=1, label="Spectrum of stack", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_d.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

plt.title("d18 from LMDZ + diff ")
#===================================================================
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_level=0.5, noise_scale_m=2e-2)

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O, precipdD, 0.5, 2, depth_comput, sp, rho_profil=rho_profil)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['stack_O18_permil'], color='red', linewidth=1, label="Stop0 Stack")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['stack_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
(frequencies, psd) = mtm_psd(signal, fs=fs, detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ + strat. noise")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=1, label="Spectrum of stack", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_e.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

#===================================================================

depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_level=0.5, noise_scale_m=2e-2)

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O, precipdD, noise_level, noise_scale, depth_comput, sp, rho_profil=rho_profil)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['stack_O18_permil'], color='red', linewidth=1, label="Stop0 Stack")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['stack_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
(frequencies, psd) = mtm_psd(signal, fs=fs, detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ + diff.")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=1, label="Spectrum of stack", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_f.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

#===================================================================

depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_level=0.5, noise_scale_m=2e-2)

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O, precipdD, 0.5, 2, depth_comput, sp, rho_profil=rho_profil)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['stack_O18_permil'], color='red', linewidth=1, label="Stop0 Stack")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['stack_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
(frequencies, psd) = mtm_psd(signal, fs=fs, detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ + strat. noise +  diff.")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=1, label="Spectrum of stack", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_g.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')
#===================================================================
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(
    time_in, temp, prec/precip_factor, precipd18O=precipd18O, precipdD=precipdD, sp=sp, rho_profil=rho_profil, diffusion='mean', noise_level=0.5, noise_scale_m=2e-2)

# depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = glacio_psm.glacio_psm_1D(
#     time_in, temp, prec/precip_factor, precipd18O, precipdD, 0, 0, depth_comput, sp, rho_profil=rho_profil)

time = time/(365.5*24*3600) + 1970

ind_nan = ~np.isnan(d18O)

x = time[ind_nan]
y = d18O[ind_nan]
rho = rho[ind_nan]

y = resample(y, x, rho, Stop_0['date_year'].values)
x = Stop_0['date_year'].values

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré

ax = ax_fig[0]

# nan_mask = ~np.isnan(y)

ax.plot(Stop_0['date_year'], Stop_0['stack_O18_permil'], color='red', linewidth=1, label="Stop0 Stack")

period = np.abs(np.mean(np.diff(Stop_0['date_year'].values)))
signal = Stop_0['stack_O18_permil'].to_numpy(copy=True)
ind_nan = ~np.isnan(signal)
signal = scipy.interpolate.interp1d(Stop_0['date_year'][ind_nan].values, signal[ind_nan], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(Stop_0['date_year'].values)
fs = 1.0 / period
(frequencies, psd) = mtm_psd(signal, fs=fs, detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.plot(x, y, color='black', linewidth=1, label="d18 from LMDZ + strat. noise +  diff.")

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([625, 628])
# ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=1, label="Spectrum of stack", color='red')

y = y[~np.isnan(y)]

frequencies, psd  = mtm_psd(y, fs=fs, detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
ax.loglog(frequencies, psd_smooth, linewidth=1, color='black')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_2_h.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')


plt.show()