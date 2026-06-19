import numpy as np
import scipy

# routines for working with temperature profiles:
# crank nicolson solver for temperature and analytic solution for temperature profiles

def CN_RHS(T,alpha,a,b):
    
    # right hand side for crank-nicolson linear system with fixed boundary conditions
    
    out = np.full(len(T),np.nan)
    
    out[0] = a
    out[-1] = b 
    
    out[1:-1] = alpha/2*T[2:] + (1-alpha) * T[1:-1] + alpha/2 * T[:-2]
    
    return out

def CN_matrix(n,alpha):
    
    # a standard crank-nicolson matrick for fixed boundary conditions
 
    cnmatrix = np.diagflat([-alpha/2 for i in range(n-2)]+[0.], -1) +\
          np.diagflat([1.]+[1.+alpha for i in range(n-2)]+[1.]) +\
          np.diagflat([0.]+[-alpha/2 for i in range(n-2)], 1)
    
    return cnmatrix

def CN_step(T,alpha,cnmatrix,a,b):
    RHS = CN_RHS(T,alpha,a,b)
    out = np.linalg.solve(cnmatrix,RHS)
    return out


# analytic t profile
def get_tanalytic(tsurf, dt, D):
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
    if dt <= 6 * 3600:  # if timestep are 6-hourly (or lower):
        counts = [0, 1, 2, 3, 365.25]
    else:
        # don't try to extract a daily cycle if the resolution is only daily...
        counts = [0, 1, 2, 3]

    m = [np.argmin(np.abs(xf * 24 * 365.25 * 3600 - count)) for count in counts]

    aacst = np.abs(yf[0]) / N  # constant coefficient
    ww = [2 * np.pi * xf[mi] for mi in m[1:]]  # frequencies
    aa = [2 * np.real(yf[mi]) / N for mi in m[1:]]  # real part of fourier coeffs
    aaim = [2 * np.imag(yf[mi]) / N for mi in m[1:]]  # imaginary part of fourier coeffs
    dd = [np.sqrt(2 * D / wwi) for wwi in ww]  # skin temperature width

    print(np.concatenate([['inf'], np.round(1 / xf[m][1:] / 24 / 3600, 2)]))
    print(dd)

    # define a function from these coefficients:
    def Tanalytic(zz, tt):
        #tt = ti * dt
        # zz and tt can both be either float, 1D or 2D arrays (meshgrids)
        # tt should be given in multiples of dt, since index 0 of timeseries
        # temperature profiles of the 4 harmonics
        return aacst + np.sum(np.array(
            [np.exp(-zz / dd[i]) * (aa[i] * np.cos(ww[i] * tt - zz / dd[i]) - aaim[i] * np.sin(ww[i] * tt - zz * dd[i]))
             for i in range(len(dd))]), axis=0)

    #def Tanalytic_and_surface(zz, ti, zmin):
    #    tt = ti * dt
    #    # temperature profile
    #    # linear interpolation with surface until zmin and then tanalytic
    #    # suggested value is the depth of the daily cycle (around 8-9cm)
    #    # in the future, an exponential penetration should be used instead of a lienar fit
    #    return (zz < zmin) * ((zz / zmin) * (Tanalytic(zmin, ti) - tsurf[ti]) + tsurf[ti]) + (zz >= zmin) * Tanalytic(zz, ti)

    return Tanalytic