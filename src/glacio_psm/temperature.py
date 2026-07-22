import numpy as np
import scipy
from tqdm.notebook import tqdm
import time
import xarray as xr


# routines for working with temperature profiles:
# crank nicolson solver for temperature and analytic solution for temperature profiles

def get_daily_cycle_amplitudes(date, temp):
    # computes the amplitudes of the daily cycle for each month
    # used as a first order estimate of the daily temperature profile in the analytic solution
    # works best if input time-series is 3-hourly or less. 6 hourly might under-estimate the amplitude.

    series = pd.Series(temp, index=date)
    amplitudes = []
    for month in range(1, 13):
        bob = series.where(series.index.month == month).groupby(series.index.hour).mean()
        amplitudes.append(np.round((np.nanmax(bob) - np.nanmin(bob)) / 2, 2))
        # plt.plot(bob)

    return amplitudes

def CN_RHS(T, alpha, a, b):
    # right hand side for crank-nicolson linear system with fixed boundary conditions

    out = np.full(len(T), np.nan)

    out[0] = a
    out[-1] = b

    out[1:-1] = alpha / 2 * T[2:] + (1 - alpha) * T[1:-1] + alpha / 2 * T[:-2]

    return out

def CN_matrix(n, alpha):
    # a standard crank-nicolson matrick for fixed boundary conditions

    cnmatrix = np.diagflat([-alpha / 2 for i in range(n - 2)] + [0.], -1) + \
               np.diagflat([1.] + [1. + alpha for i in range(n - 2)] + [1.]) + \
               np.diagflat([0.] + [-alpha / 2 for i in range(n - 2)], 1)

    return cnmatrix


def CN_step(T, alpha, cnmatrix, a, b):
    RHS = CN_RHS(T, alpha, a, b)
    out = np.linalg.solve(cnmatrix, RHS)
    return out


def Tsolver(tsurf, dt, depth_array=None, Dtherm=None, t0=None):
    # a numerical solver based on crank nicholson method

    if t0 is None:
        t0 = np.datetime64('1970-01-01')

    if depth_array is None:
        depth_array = np.arange(0, 5, 1e-2)  # down to 5 meters at 1cm resolution

    if Dtherm is None:
        Dtherm = 20 / 3600 / 24 / 365.25  # 20m2/year thermal diffusivity of snow in seconds

    dz = np.diff(depth_array)[0]

    alpha = Dtherm * dt / (dz) ** 2

    cap = int(40 * 365.25 * 3600 * 24 / dt)  # only compute Tanalytic on 40 years max
    Tanalytic = get_tanalytic(tsurf[:cap], dt, Dtherm)  # dt  en sec.

    # temperature at depth of 5 meters is approximated with the analytic solution
    tbottom = Tanalytic(max(depth_array), np.arange(len(tsurf)) * dt)

    T0 = Tanalytic(depth_array, 0.)  # temperature profile at time 0 = analaytic solution
    Ti = T0  # initial conditions
    cnmatrix = CN_matrix(len(Ti), alpha)

    out = np.full((len(tsurf), len(depth_array)), np.nan)
    for i in tqdm(range(len(tsurf))):
        Ti = CN_step(Ti, alpha, cnmatrix, tsurf[i],
                     tbottom[i])  # use the analytic solution as boundary condition for the bottom
        out[i] = Ti

    date = np.datetime64(t0) + (np.arange(len(tsurf)) * dt * 1e9).astype('timedelta64[ns]')

    out = xr.DataArray(out,
                       coords=dict(
                           time=date,
                           depth=depth_array)
                       )
    out.attrs['Dtherm'] = Dtherm

    return out


def make_tanalytic_fast(Tanalytic, depth_array=np.arange(0, 5., 1e-3), dt=None):
    # since Tanalytic is by definition yearly periodic
    # it is overkill to call again for different years
    # this wrapper than will save the temperature profile for each timestep
    # in the first year, and store a (1year x depth) array of temperature profiles

    # Tanalytic = get_tanalytic(tsurf,dt,D)
    if dt is None:
        dt = 24 * 3600  # daily

    Tprofile_array = np.full((int(365.25 * 24 * 3600 / dt), len(depth_array)), np.nan)

    # print(Tprofile_array.shape)
    # print('initialize temperature profile fast')
    # for i in tqdm(range(len(Tprofile_array))):
    for i in range(len(Tprofile_array)):
        tt = i * dt
        Tprofile_array[i] = Tanalytic(depth_array, tt)

    def Tanalytic(tt):
        i = int(tt / dt) % len(Tprofile_array)  # bring back the index to a timestamp in the first year
        # the default behaviour of numpy interp is to fill the array at depth
        # with the last value which will be the good behaviour at depth (t constant after a certain depth)
        return Tprofile_array[i]

    return Tanalytic

def Tdaily(depth_array, time_array, Dtherm, Tamplitude_daily=7.5):
    # computes a daily cycle for a depth array (in meters) and thermal diffusivity (in m2/s)
    # daily amplitude cycle is set to 7.5 by default but can be modulated
    # time_array should be a time array in seconds spanning 24*3600 seconds
    # but with number of time points to be determined (hourly, 6-hourly ok)

    fdaily = 1 / 24 / 3600

    dd = np.sqrt(Dtherm / np.pi / fdaily)

    zz, tt = np.meshgrid(depth_array, time_array)

    tfirndaily = Tamplitude_daily * np.exp(-zz / dd) * np.sin(2 * np.pi * fdaily * tt - zz / dd)

    return tfirndaily

# analytic t profile
def get_tanalytic(tsurf, dt, D, showdetails=False):
    time0 = time.time()
    # tsurf: time series of surface temperature
    # dt: timestep in seconds
    # D: diffusivity in m2/s
    # this function is called once at the beginning for the VFC call

    # computes the fourier transform of the temperature time series
    # extracts the 4 coefficients of yearly, 6monthly 4monthly cycles and daily cycle

    N = len(tsurf)

    T = dt

    xf = scipy.fft.fftfreq(N, T)

    yf = scipy.fft.fft(tsurf)

    # plt.loglog(xf[:N//2], 2.0/N * np.abs(yf[0:N//2]),alpha=.2)

    # m = [0,  21,   42  , 63 ,7670]

    # get indices of yearly, 6monthly 4monthly and daily cycles
    # if dt <= 6 * 3600:  # if timestep are 6-hourly (or lower):
    #    counts = [0, 1, 2, 3, 365.25]
    # else:
    #    # don't try to extract a daily cycle if the resolution is only daily...
    #    counts = [0, 1, 2, 3]

    # counts = [0, 1, 2, 3] # constant, yearly, 6-monthly and 4-monthly

    counts = [0, 1, 2]  # constant, yearly and 6-monthly

    m = [np.argmin(np.abs(xf * 24 * 365.25 * 3600 - count)) for count in counts]

    aacst = np.abs(yf[0]) / N  # constant coefficient
    ww = [2 * np.pi * xf[mi] for mi in m[1:]]  # frequencies
    aare = [np.real(yf[mi]) / N for mi in m[1:]]  # real part of fourier coeffs
    aaim = [np.imag(yf[mi]) / N for mi in m[1:]]  # imaginary part of fourier coeffs
    dd = [np.sqrt(2 * D / wwi) for wwi in ww]  # skin temperature width

    if showdetails:
        print('period targets and match for tsurf_analytic (units of per year)', counts,
              np.concatenate([np.round((np.array(ww) / 2. / np.pi) * 24 * 3600 * 365.25, 6)]))
        print('skin depths for each periods (m)', np.round(dd, 2))

    # define a function from these coefficients:
    def Tanalytic(zz, tt):
        # tt = ti * dt
        # zz and tt can both be either float, 1D or 2D arrays (meshgrids)
        # tt should be given in multiples of dt, since index 0 of timeseries
        # temperature profiles of the 4 harmonics
        return aacst + np.sum(np.array(
            [np.exp(-zz / dd[i]) * (2 * aare[i] * np.cos(ww[i] * tt - zz / dd[i])
                                    - 2 * aaim[i] * np.sin(ww[i] * tt - zz * dd[i]))
             for i in range(len(dd))]), axis=0)

    # def Tanalytic_and_surface(zz, ti, zmin):
    #    tt = ti * dt
    #    # temperature profile
    #    # linear interpolation with surface until zmin and then tanalytic
    #    # suggested value is the depth of the daily cycle (around 8-9cm)
    #    # in the future, an exponential penetration should be used instead of a lienar fit
    #    return (zz < zmin) * ((zz / zmin) * (Tanalytic(zmin, ti) - tsurf[ti]) + tsurf[ti]) + (zz >= zmin) * Tanalytic(zz, ti)

    # print('compute tanalytic took: {0} s'.format(time.time()-time0))

    return Tanalytic