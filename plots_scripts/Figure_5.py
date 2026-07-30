import xarray as xr
import numpy as np
from glacio_psm import glacio_psm
import scipy.stats
import nitime
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import interp1d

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

def _sa(y, smoothwidth, tol=0.5):
    """Sliding average ignoring NaNs (équivalent MATLAB sa)."""

    y = np.asarray(y, dtype=float)

    if smoothwidth == 1:
        return y.copy()

    tol = np.clip(tol, 0, 1)

    w = int(round(smoothwidth))
    halfw = w // 2
    L = len(y)

    s = np.zeros(L)
    npoints = np.zeros(L)

    if w % 2 == 1:  # fenêtre impaire
        sum_points = np.nansum(y[:halfw + 1])
        num_points = np.sum(~np.isnan(y[:halfw + 1]))

        s[0] = sum_points
        npoints[0] = num_points

        for k in range(1, L):
            if k > halfw and not np.isnan(y[k - halfw - 1]):
                sum_points -= y[k - halfw - 1]
                num_points -= 1

            if k <= L - halfw - 1 and not np.isnan(y[k + halfw]):
                sum_points += y[k + halfw]
                num_points += 1

            s[k] = sum_points
            npoints[k] = num_points

    else:  # fenêtre paire
        sum_points = np.nansum(y[:halfw]) + 0.5 * y[halfw]
        num_points = np.sum(~np.isnan(y[:halfw])) + 0.5

        s[0] = sum_points
        npoints[0] = num_points

        for k in range(1, L):

            if k > halfw and not np.isnan(y[k - halfw - 1]):
                sum_points -= 0.5 * y[k - halfw - 1]
                num_points -= 0.5

            if k > halfw - 1 and not np.isnan(y[k - halfw]):
                sum_points -= 0.5 * y[k - halfw]
                num_points -= 0.5

            if k <= L - halfw - 1 and not np.isnan(y[k + halfw]):
                sum_points += 0.5 * y[k + halfw]
                num_points += 0.5

            if k <= L - halfw and not np.isnan(y[k + halfw - 1]):
                sum_points += 0.5 * y[k + halfw - 1]
                num_points += 0.5

            s[k] = sum_points
            npoints[k] = num_points

    threshold = max(w * (1 - tol), 1)
    npoints[npoints < threshold] = np.nan

    return s / npoints

def nanfastsmooth(y, w, smooth_type=1, tol=0.5):
    """
    Python version of MATLAB nanfastsmooth.

    Parameters
    ----------
    y : array-like
    w : int
        Window width.
    smooth_type : int
        1 = rectangular
        2 = triangular (2 passes)
        3 = pseudo-Gaussian (3 passes)
    tol : float
        NaN tolerance (0-1).
    """

    y = np.asarray(y, dtype=float)

    if smooth_type == 1:
        return _sa(y, w, tol)
    elif smooth_type == 2:
        return _sa(_sa(y, w, tol), w, tol)
    elif smooth_type == 3:
        return _sa(_sa(_sa(y, w, tol), w, tol), w, tol)
    else:
        raise ValueError("smooth_type must be 1, 2 or 3.")

def make_equidistant(x, y, step=None):
    """
    Create an equidistant time series.

    Parameters
    ----------
    x : array-like
        Coordinates (time).
    y : array-like
        Values.
    step : float, optional
        Desired spacing. If None, uses the mean spacing of x.

    Returns
    -------
    x_out : ndarray
        Equidistant coordinates.
    y_out : ndarray
        Averaged values.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Reverse if decreasing
    reverse = np.nanmean(np.diff(x)) < 0
    if reverse:
        x = x[::-1]
        y = y[::-1]

    if step is None:
        step = abs(np.nanmean(np.diff(x)))

    # Fill NaNs by interpolation (équivalent MATLAB)
    valid = ~np.isnan(y)
    f = interp1d(
        np.flatnonzero(valid),
        y[valid],
        bounds_error=False,
        fill_value="extrapolate"
    )
    y_fill = f(np.arange(len(y)))

    # Fine interpolation grid
    x_int = np.arange(np.nanmin(x), np.nanmax(x) + step/10, step/10)

    f = interp1d(
        x,
        y_fill,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate"
    )
    y_int = f(x_int)

    # Smooth
    y_int = nanfastsmooth(y_int, 10, smooth_type=1, tol=1)

    # Output grid
    x_out = np.arange(np.nanmin(x) - step/2,
                      np.nanmax(x) + step,
                      step)

    y_out = np.empty(len(x_out))
    y_out[:] = np.nan

    for i in range(len(x_out)-1):
        mask = (x_int >= x_out[i]) & (x_int < x_out[i+1])
        if np.any(mask):
            y_out[i] = np.nanmean(y_int[mask])

    mask = x_int >= x_out[-1]
    if np.any(mask):
        y_out[-1] = np.nanmean(y_int[mask])

    x_out = x_out + step/2

    if reverse:
        x_out = x_out[::-1]
        y_out = y_out[::-1]

    return x_out, y_out
#===================================================================
path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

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

#===================================================================

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/DC_22pbag_sections.xlsx'
DC_highres = pd.read_excel(
    path,
    sheet_name="DC22pbag_561_578"
)

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/Documents/Thinning_temp_EDC.xlsx'

thinning_file = pd.read_excel(path)

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/TRACEoutputs_data.csv'
trace_output = pd.read_csv(path)

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/Synthetic_data_Trace.csv'
synthetic_trace_output = pd.read_csv(path)

synthetic_trace_output.iloc[:,1] = synthetic_trace_output.iloc[:,1] * np.std(trace_output.iloc[:,1].values)/np.std(synthetic_trace_output.iloc[:,1].values)
synthetic_trace_output.iloc[:,1] = synthetic_trace_output.iloc[:,1] + np.mean(trace_output.iloc[-2000*12:,1].values)

synthetic_trace_output.iloc[:,0] = synthetic_trace_output.iloc[:,0]*(3600*24*365)

time_paleo_syn = synthetic_trace_output.iloc[:,0]
T_anomaly_syn = synthetic_trace_output.iloc[:,1] - np.mean(synthetic_trace_output.iloc[:,1].values)

time_paleo = (trace_output.iloc[:,0].values)
T_paleo = trace_output.iloc[:,1].values
T_anomaly = T_paleo - np.mean(T_paleo)
time_paleo = (time_paleo - time_paleo[0])*(3600*24*365)

start = pd.to_datetime(time_LMDZ[0]).year
end = pd.to_datetime(time_LMDZ[-1]).year

n_years = end - start + 1  # = 46
factor = int(30000 / n_years)

prec = np.tile(prec, factor)
temp = np.tile(temp, factor)
precipd18O = np.tile(precipd18O, factor)
precipdD = np.tile(precipdD, factor)

time_in = np.arange(len(precipdD), dtype=np.int64) * 86400

time_paleo = time_paleo + (np.max(time_in) - np.max(time_paleo))

time_paleo_syn = time_paleo_syn - np.abs(np.max(time_paleo_syn) - np.min(time_paleo))

time_paleo = np.concat([time_paleo_syn, time_paleo])
T_anomaly = np.concat([T_anomaly_syn, T_anomaly])

ind = time_paleo >= 0

time_paleo = time_paleo[ind]
T_anomaly = T_anomaly[ind]

T_long = np.interp(
    time_in,
    time_paleo,
    T_anomaly
)

window = 365
kernel = np.ones(window) / window

T_smooth = np.convolve(T_long, kernel, mode="same")

temp = temp + T_smooth

depth, time, d18O, dD, rho = (
    glacio_psm.glacio_psm_1D(
    time_in,
    temp,
    prec,
    res = 2.5e-2,
    diffusion = 'mean',
    sp = np.mean(sp),
    # noise_level = 0.5,
    # noise_scale_m = 2e-2,
    thinning_profil = thinning_file,
    output_format = 'vfc',
    rho_profil='HL'))

ind = (depth > 308) & (depth < 318)

x = depth[ind]
y = d18O[ind]

x = depth
y = d18O

fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

ax = ax_fig[0]

ax.plot(DC_highres.Depth, DC_highres.d18, label='ice core')

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask], label='glacio-psm', color='black')

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_xlim([308, 318])
ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, label="ice thinning and diffusion")

ic_age, ic_d18 = make_equidistant(DC_highres.Depth, DC_highres.d18, 0.025)
nan_mask = ~np.isnan(ic_d18)

frequencies, psd  = mtm_psd(ic_d18[nan_mask], fs=1.0 / (0.025), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

ax.set_xlabel('Frequency (1/m)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.savefig("figure_5_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

#=========================================================================================================================
path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/DC_22pbag_sections.xlsx'
DC_highres = pd.read_excel(
    path,
    sheet_name="DC22pbag_1125_1142"
)

ind = (depth > 618) & (depth < 628)

x = depth[ind]
y = d18O[ind]

print('Figure2')
fig, ax_fig = plt.subplots(1, 2, figsize=(6, 6))

ax = ax_fig[0]

ax.plot(DC_highres.Depth, DC_highres.d18, label='ice core')

nan_mask = ~np.isnan(y)

ax.plot(x[nan_mask], y[nan_mask], label='glacio-psm', color='black')

ax.set_xlabel('Depth (m s.e.)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_xlim([618, 628])
ax.set_ylim([-70, -42])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

frequencies, psd  = mtm_psd(y[nan_mask], fs=1.0 / (depth[1] - depth[0]), detrend=True)

psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, label="ice thinning and diffusion")

ic_age, ic_d18 = make_equidistant(DC_highres.Depth, DC_highres.d18, 0.025)
nan_mask = ~np.isnan(ic_d18)

frequencies, psd  = mtm_psd(ic_d18[nan_mask], fs=1.0 / (0.025), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

ax.set_xlabel('Frequency (1/m)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 40])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.savefig("figure_5_b.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

plt.show()