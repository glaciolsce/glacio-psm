import xarray as xr
import numpy as np
import scipy.stats
import nitime
import matplotlib.pyplot as plt
import pandas as pd
from glacio_psm import glacio_psm
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

#==================================================
# function to plot spectre
#=================================================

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

#==================================================
# Loading data (observations) from snowpit 2 to compare with
#=================================================
file_path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/Documents/DC data/Data_daté.xlsx'

snowpit = pd.read_excel(
    file_path,
    sheet_name="S2 snowpit",
    header=2
)
# print(snowpit.columns.tolist())
snowpit = snowpit[['Depth ', 'Age', 'δ18O', 'd-ex']]
snowpit.rename(columns={'Depth ': 'depth'}, inplace=True)
snowpit.rename(columns={'δ18O': 'd18O'}, inplace=True)
snowpit.rename(columns={'d-ex': 'dx'}, inplace=True)

snowpit['depth'] = snowpit['depth']/100

#Environ ~2 | 2.5 cm of we / an

#==================================================
# Loading data (model) at snowpit_2 location from LMDZ
#=================================================

#Snowpit S2 coord.
lon = 120
lat = -76.3

#DC coordinates
# LON = [123.3 ]
# LAT = [-75.1 ]


path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'

precip = xr.open_dataarray(path + 'prec_LMDZ.nc')
precip = precip.sel(lon=lon, lat=lat, method='nearest')
precip = precip.sel(time=slice("1979", "2012"))

temp = xr.open_dataarray(path +'t2m_LMDZ.nc')
temp = temp.sel(lon=lon, lat=lat, method='nearest')
temp = temp.sel(time=slice("1979", "2012"))

temp_sol = xr.open_dataarray(path +'tsol_LMDZ.nc')
temp_sol = temp_sol.sel(lon=lon, lat=lat, method='nearest')
temp_sol = temp_sol.sel(time=slice("1979", "2012"))

sp = xr.open_dataarray(path +'sp_LMDZ.nc')
sp = sp.sel(lon=lon, lat=lat, method='nearest')
sp = sp.sel(time=slice("1979", "2012"))

precipd18 = xr.open_dataarray(path +'precipd18_LMDZ.nc')
precipd18 = precipd18.sel(lon=lon, lat=lat, method='nearest')
precipd18 = precipd18.sel(time=slice("1979", "2012"))

evap_DC = pd.read_csv(path + 'lmdz_DC2.csv')
evap_DC["time_counter"] = pd.to_datetime(evap_DC["time_counter"])
evap_DC = evap_DC.set_index("time_counter")
evap_DC = evap_DC['evap']
evap_DC = evap_DC.loc["1979":"2012"]

evap_DC = 2**(evap_DC.values>0)*evap_DC.values*3600*24

time_LMDZ = precip.time.values
time_in = time_LMDZ.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

#=================================================

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/ERA_snowpit/Snowpit2_temp.nc'
ds = xr.open_dataset(
    path,
    engine="cfgrib"
)
ds = ds.sel(time=slice(None, "2012-12-31"))
# ds = ds.sel(time=slice("1979-01-01", "2012-12-31"))
temp_era = np.squeeze(ds.t2m.values)
time_era = ds.time.astype('int64').values // 1e9
time_era_in = time_era - time_era[0]

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/ERA_snowpit/Snowpit2_evap.nc'
ds = xr.open_dataset(
    path,
    engine="cfgrib"
)
ds = ds.sel(time=slice(None, "2012-12-31"))
# ds = ds.sel(time=slice("1979-01-01", "2012-12-31"))
evap_era = np.squeeze(ds.e.values) * 86400 / 2.5

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/ERA_snowpit/Snowpit2_precip.nc'
ds = xr.open_dataset(
    path,
    engine="cfgrib"
)
ds = ds.sel(time=slice(None, "2012-12-31"))
# ds = ds.sel(time=slice("1979-01-01", "2012-12-31"))
precip_era = np.squeeze(ds.tp.values) * 86400 / 2.5

path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/ERA_snowpit/Snowpit2_sp.nc'
ds = xr.open_dataset(
    path,
    engine="cfgrib"
)
ds = ds.sel(time=slice(None, "2012-12-31"))
# ds = ds.sel(time=slice("1979-01-01", "2012-12-31"))
sp_era = np.squeeze(ds.sp.values)/100

#=============================================================
# From TEMP
#=============================================================
# LMDZ
depth, time, d18O, dD, rho = (
    glacio_psm.glacio_psm_1D(
    time_in,
    temp.values,
    precip.values,
    res = 3e-2,
    rho_profil='HL',
    #diffusion = 'mean',
    diffusion = 'seasonal',
    noise_level=0.8,
    noise_scale_m=3e-2,
    sp=sp.values.mean(),
    evap_flux = evap_DC,
    metamorphism='timeloop',
    sublimation='timeloop',
    ))


x = time / (24*3600*365.25) + 1970
y = d18O

#===========================
#ERA5

depth_era, time_era, d18O_era, dD_era, rho_era = (
    glacio_psm.glacio_psm_1D(
    time_era_in,
    temp_era,
    precip_era,
    res = 3e-2,
    rho_profil='HL',
    #diffusion = 'mean',
    diffusion = 'seasonal',
    noise_level=0.8,
    noise_scale_m=3e-2,
    sp=np.mean(sp_era),
    evap_flux = evap_era,
    metamorphism='timeloop',
    sublimation='timeloop',
    ))


x_era = time_era / (24*3600*365.25) + 1940
y_era = d18O_era

# plt.plot(x, y, label = 'glacio-psm | temperature based')

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(snowpit.Age, snowpit.d18O, label='Snowpit 2 Obs.', color='black')
ax.plot(x[nan_mask], y[nan_mask], label = 'glacio-psm | temperature based LMDZ', color='red')

nan_mask = ~np.isnan(y_era)
ax.plot(x_era[nan_mask], y_era[nan_mask], label = 'glacio-psm | temperature based ERA', color='blue')

ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-62, -45])
ax.set_xlim([1960, 2012])
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

snowpit_age, snowpit_d18 = make_equidistant(snowpit.Age, snowpit.d18O, 0.03)

nan_mask = ~np.isnan(snowpit_d18)

frequencies, psd  = mtm_psd(snowpit_d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

#===========================

age, d18 = make_equidistant(x, y, 0.03)

nan_mask = ~np.isnan(d18)

frequencies, psd  = mtm_psd(d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='red')


age, d18 = make_equidistant(x_era, y_era, 0.03)

nan_mask = ~np.isnan(d18)

frequencies, psd  = mtm_psd(d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='blue')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 11])
ax.set_ylim([0.001, 40])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

#=============================================================
# From ISO PRECIP
#=============================================================

depth, time, d18O, dD, rho = (
    glacio_psm.glacio_psm_1D(
    time_in,
    temp.values,
    precip.values,
    precipd18O= precipd18.values,
    res = 3e-2,
    rho_profil='HL',
    diffusion = 'seasonal',
    noise_level=0.8,
    noise_scale_m=3e-2,
    sp=sp.values.mean(),
    evap_flux = evap_DC,
    metamorphism='timeloop',
    sublimation='timeloop',
    ))

x = time / (24*3600*365.25) + 1970
y = d18O

# plt.plot(x, y, label = 'glacio-psm | temperature based')

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y)

ax.plot(snowpit.Age, snowpit.d18O, label='Snowpit 2 Obs.', color='black')
ax.plot(x[nan_mask], y[nan_mask], label = 'glacio-psm | iso prec.', color='red')
ax.legend()
ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-62, -45])
ax.set_xlim([1960, 2012])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

snowpit_age, snowpit_d18 = make_equidistant(snowpit.Age, snowpit.d18O, 0.03)

nan_mask = ~np.isnan(snowpit_d18)

frequencies, psd  = mtm_psd(snowpit_d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

#==============

age, d18 = make_equidistant(x, y, 0.03)

nan_mask = ~np.isnan(d18)

frequencies, psd  = mtm_psd(d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='red')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 11])
ax.set_ylim([0.001, 40])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()


#=================================================================

depth_era, time_era, d18O_era, dD_era, rho_era = (
    glacio_psm.glacio_psm_1D(
    time_era_in,
    temp_era,
    precip_era,
    res = 3e-2,
    rho_profil='HL',
    diffusion = 'seasonal',
    noise_level=0.8,
    noise_scale_m=3e-2,
    sp=np.mean(sp_era),
    evap_flux = evap_era,
    metamorphism='timeloop',
    sublimation='timeloop',
    ))


x_era = time_era / (24*3600*365.25) + 1940
y_era = d18O_era

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y_era)

ax.plot(snowpit.Age, snowpit.d18O, label='Snowpit 2 Obs.', color='black')
ax.plot(x_era[nan_mask], y_era[nan_mask], label = 'glacio-psm | Temp. from era 5', color='red')
ax.legend()
ax.set_xlabel('Age (years)')
ax.set_ylabel('δ¹⁸O (per mil)')
ax.set_ylim([-62, -45])
ax.set_xlim([1960, 2012])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

snowpit_age, snowpit_d18 = make_equidistant(snowpit.Age, snowpit.d18O, 0.03)

nan_mask = ~np.isnan(snowpit_d18)

frequencies, psd  = mtm_psd(snowpit_d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

#==============

age, d18 = make_equidistant(x_era, y_era, 0.03)

nan_mask = ~np.isnan(d18)

frequencies, psd  = mtm_psd(d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='red')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 11])
ax.set_ylim([0.001, 40])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_3_a.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')

#===========================================================================================================
# d-excess

y_era = dD_era - 8*d18O_era

fig, ax_fig = plt.subplots(1, 2, figsize=(10, 4))
for ax in ax_fig:
    ax.set_box_aspect(1)  # chaque subplot devient carré
ax = ax_fig[0]

nan_mask = ~np.isnan(y_era)

ax.plot(snowpit.Age, snowpit.dx, label='Snowpit 2 Obs.', color='black')
ax.plot(x_era[nan_mask], y_era[nan_mask], label = 'glacio-psm | Temp. from era 5', color='red')
ax.legend()
ax.set_xlabel('Age (years)')
ax.set_ylabel('d-ex (per mil)')
# ax.set_ylim([-62, -45])
ax.set_xlim([1960, 2012])
#ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = ax_fig[1]

snowpit_age, snowpit_dx = make_equidistant(snowpit.Age, snowpit.dx, 0.03)

nan_mask = ~np.isnan(snowpit_dx)

frequencies, psd  = mtm_psd(snowpit_dx[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='black')

#==============

age, dx = make_equidistant(x_era, y_era, 0.03)

nan_mask = ~np.isnan(d18)

frequencies, psd  = mtm_psd(d18[nan_mask], fs=1.0 / (0.03), detrend=True)
psd_smooth = logsmooth_python(psd, frequencies, dflog=0.01)

ax.loglog(frequencies, psd_smooth, linewidth=2, color='red')

ax.set_xlabel('Frequency (1/years)')
ax.set_ylabel('PSD')
ax.set_xlim([0.1, 100])
ax.set_ylim([0.001, 11])
ax.set_ylim([0.001, 40])

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.legend()

plt.tight_layout()
plt.legend()
plt.savefig("figure_3_b.pdf",
            format='pdf',
            dpi=300,
            bbox_inches='tight')


plt.show()