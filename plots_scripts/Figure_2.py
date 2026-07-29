import xarray as xr
import numpy as np

from glacio_psm.extract_LMDZiso import extract_and_save
from glacio_psm import glacio_psm
import pickle
import scipy.stats
import nitime
import matplotlib.pyplot as plt
import pandas as pd

#===================================================================
# Change this to True in order to prepare the input/output pickle files
# for the unit tests.
SAVE_UNIT_TEST_RESULTS = False
def save_unit_test_data(filename: str, variables: tuple) -> None:
    """Save tuple of variables to a pickle file.

    The saved variables will be later used in unit tests to test, if
    the glacio_psm_1D() method is not diverging from the reference
    implementation.
    """
    if SAVE_UNIT_TEST_RESULTS:
        with open(filename, "wb") as f:
            pickle.dump(variables, f)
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

# extract_and_save('/Volumes/LSCE/Data/LMDZ_iso_NEW/' ,'/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/')

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'t2m_LMDZ.nc')

evap_DC = pd.read_csv(path +'lmdz_DC2.csv')
evap_DC["time_counter"] = pd.to_datetime(evap_DC["time_counter"])
evap_DC = evap_DC.set_index("time_counter")
evap_DC = evap_DC['evap']

#===========================================
# selecting grid point:
LON = [123.3 ]
LAT = [-75.1 ]
NAME = ['DC']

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

#===================================================================

res = 1e-2 # centimeter

#============================================================================
#Temperature at cte precip rate
#============================================================================
print("TEMPERATURE AT CONSTANT PRECIP")

prec_cte = np.mean(prec)*np.ones(np.shape(prec))

# Prepare input arguments only once, so that we can reuse them when
# saving unit-test data and in the preparation of the first figure
args = {
    "time": time_in,
    "surf_temp": temp,
    "precip_amount": prec_cte,
    "res": res,
    "sp": np.mean(sp),
}
save_unit_test_data("fig2_01_const_precip_input.pkl", args)
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(**args)
save_unit_test_data("fig2_01_const_precip_output.pkl", (depth, time, d18O, dD, rho))

x = depth
y = d18O

RGB = (217, 22, 41)
color = tuple(x / 255 for x in RGB)

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask],
         color=color)

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-70, -42])
ax.set_xlim([0, 3])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=2, label="Climatic signal", color=color)
ax.set_xlabel('Frequency (1/m)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 11])
ax.set_ylim([0.001, 40])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()
plt.savefig("figure_2_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

# # # #============================================================================
# # # #precip interm.
# # # #============================================================================
print("PRECIP INTERMITENCY")

args = {
    "time": time_in,
    "surf_temp": temp,
    "precip_amount": prec,
    "res": res,
    "sp": sp,
}
save_unit_test_data("fig2_02_precip_intermitency_input.pkl", args)
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(**args)
save_unit_test_data(
    "fig2_02_precip_intermitency_output.pkl", (depth, time, d18O, dD, rho)
)

x = depth
y = d18O

RGB = (0, 181, 72)
color = tuple(x / 255 for x in RGB)


fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask],
         color=color)

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-70, -42])
ax.set_xlim([0, 3])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=2, label="Precipitation intermittency", color=color)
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
plt.savefig("figure_2_b.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

# # #============================================================================
# # # stratigraphic noise + sublimation + metamorphism
# # #============================================================================
print("STRAT. NOISE + SUBL. + META")

args = {
    "time": time_in,
    "surf_temp": temp,
    "precip_amount": prec,
    "res": res,
    "sp": sp,
    "evap_flux": evap_DC,
    "noise_level": 0.5,
    "noise_scale_m": 2e-2,
    "sublimation": "timeloop",
    "metamorphism": "timeloop",
    "firn_temperature_profile": "analytic",
}
save_unit_test_data("fig2_03_stratigraphic_noise_input.pkl", args)
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(**args)
save_unit_test_data(
    "fig2_03_stratigraphic_noise_output.pkl", (depth, time, d18O, dD, rho)
)

x = depth
y = d18O

RGB = (255, 165, 0)
color = tuple(x / 255 for x in RGB)

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask],
         color=color)

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-70, -42])
ax.set_xlim([0, 3])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=2, label="Surface module", color=color)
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
plt.savefig("figure_2_c.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

# # #============================================================================
# # #densification:
# # #============================================================================
print("DENSIFICATION + Mixing")

args = {
    "time": time_in,
    "surf_temp": temp,
    "precip_amount": prec,
    "res": res,
    "sp": sp,
    "evap_flux": evap_DC,
    "noise_level": 0.5,
    "noise_scale_m": 2e-2,
    "mixing_scale_m": 5e-2,
    "metamorphism": "timeloop",
    "sublimation": "timeloop",
    "firn_temperature_profile": 'analytic',
    "rho_profil": "HL"  # Herron-Langway densification
}

save_unit_test_data("fig2_04_densification_input.pkl", args)
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(**args)
save_unit_test_data("fig2_04_densification_output.pkl", (depth, time, d18O, dD, rho))

x = depth
y = d18O

#pd.DataFrame(y,index=x).to_csv('1d.csv')

RGB = (5, 160, 160)
color = tuple(x / 255 for x in RGB)

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask],
         color=color)

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-70, -42])
ax.set_xlim([0, 3])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=2, label="firn densification + mixing", color=color)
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
plt.savefig("figure_2_d.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

# # #============================================================================
# # #firn diffusion:
# # #============================================================================
print("FIRN DIFFUSION")

args = {
    "time": time_in,
    "surf_temp": temp,
    "precip_amount": prec,
    "res": res,
    "sp": sp,
    "evap_flux": evap_DC,
    "diffusion": "seasonal",
    "noise_level": 0.5,
    "noise_scale_m": 2e-2,
    "metamorphism": "timeloop",
    "sublimation": "timeloop",
    "firn_temperature_profile": 'analytic',
    "mixing_scale_m": 5e-2,
    "rho_profil": 'HL',
}
save_unit_test_data("fig2_05_firn_diffusion_input.pkl", args)
depth, time, d18O, dD, rho = glacio_psm.glacio_psm_1D(**args)
save_unit_test_data("fig2_05_firn_diffusion_output.pkl", (depth, time, d18O, dD, rho))

x = depth
y = d18O

RGB = (21, 88, 153)
color = tuple(x / 255 for x in RGB)


fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask],
         color=color, rasterized=False)

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-70, -42])
ax.set_xlim([0, 3])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax = ax_fig[1]

ax.loglog(frequencies, psd_smooth, linewidth=2, label="firn diffusion", color=color, rasterized=False)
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
plt.savefig("figure_2_e.pdf",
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
# path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/TRACEoutputs_data.csv'
# trace_output = pd.read_csv(path)
#
# time_paleo = trace_output.iloc[:,0].values
# T_paleo = trace_output.iloc[:,1].values
# T_anomaly = T_paleo - np.mean(T_paleo)
# time_paleo = (time_paleo - time_paleo[0])*(3600*24*365)
#
# start = pd.to_datetime(time_LMDZ[0]).year
# end = pd.to_datetime(time_LMDZ[-1]).year
#
# n_years = end - start + 1  # = 46
# factor = int(10000 / n_years)
#
# prec = np.tile(prec, factor)
# temp = np.tile(temp, factor)
# precipd18O = np.tile(precipd18O, factor)
# precipdD = np.tile(precipdD, factor)
# evap_DC = np.tile(evap_DC, factor)
#
# time_in = np.arange(len(precipdD), dtype=np.int64) * 86400
#
# T_long = np.interp(
#     time_in,
#     time_paleo,
#     T_anomaly
# )
#
# window = 365
# kernel = np.ones(window) / window
#
# T_smooth = np.convolve(T_long, kernel, mode="same")
#
# temp = temp + T_smooth
#
# depth, time, d18O, dD, rho = (
#     glacio_psm.glacio_psm_1D(
#     time_in,
#     temp,
#     prec,
#     res = res,
#     sp=np.mean(sp),
#     noise_level=0.5,
#     noise_scale_m=2e-2,
#     evap_flux=evap_DC,
#     metamorphism='timeloop',
#     sublimation='timeloop',
#     firn_temperature_profile='analytic',
#     mixing_scale_m = 5e-2,
#     rho_profil='HL',
#     diffusion='seasonal',
#     thinning_profil = thinning_file,
#     output_format = 'vfc'))
#
# x = depth
# y = d18O
#
# RGB = (187, 62, 143)
# color = tuple(x / 255 for x in RGB)
#
# fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
#
# for ax in ax_fig:
#     ax.set_box_aspect(1)  # chaque subplot devient carré
#
# ax = ax_fig[0]
#
# nan_mask = ~np.isnan(y)
#
# ax.plot(x[nan_mask], y[nan_mask],
#          color=color)
#
# ax.set_xlabel('Depth (m s.e.)')
# ax.set_ylabel('δ¹⁸O (per mil)')
# ax.set_xlim([300, 303])
# ax.set_ylim([-70, -42])
# ax.legend()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
#
# frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)
#
# psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)
#
# ax = ax_fig[1]
#
# ax.loglog(frequencies, psd_smooth, linewidth=2, label="ice thinning and diffusion", color=color)
# ax.set_xlabel('Frequency (1/m)')
# ax.set_ylabel('PSD')
# ax.set_xlim([0.1, 100])
# ax.set_ylim([0.001, 40])
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# plt.tight_layout()
# plt.legend()
#
# plt.tight_layout()
# plt.legend()
# plt.savefig("figure_2_f.pdf",
#             format='pdf',
#             dpi=300,
#             bbox_inches='tight')

#============================================================================

plt.show()


