import numpy as np
from glacio_psm.utils.utils import seconds_to_date
from glacio_psm.iso_physics import Dv
from glacio_psm.iso_physics import Frac_eq
from glacio_psm.diffuse_record import Diffuse_record_1D_noloop as Diffuse_record_1D
from glacio_psm.temperature import CN_matrix, CN_step
# from glacio_psm.temperature import get_tanalytic
import glacio_psm.isotopes as isotopes
from glacio_psm.iso_physics import kdiff, Diff_ratio_air
from tqdm.notebook import tqdm
from glacio_psm.temperature import make_tanalytic_fast, Tdaily, get_daily_cycle_amplitudes
import xarray as xr
import pandas as pd
from glacio_psm.utils.utils import seconds_to_date, get_monthind

# from glacio_psm.utils.utils import moving_average_nan


def np_block_average(myArray, N=2):
    # provenance stack overflow
    # 10 times faster than block averaging with scipy stats

    cum = np.cumsum(myArray, 0)
    result = cum[N - 1::N] / float(N)
    result[1:] = result[1:] - result[:-1]

    # remainder = myArray.shape[0] % N
    # if remainder != 0:
    #    if remainder < myArray.shape[0]:
    #        lastAvg = (cum[-1]-cum[-1-remainder])/float(remainder)
    #    else:
    #        lastAvg = cum[-1]/float(remainder)
    #    result = np.vstack([result, lastAvg])

    return result


# ===============================================================================================
# SUBLIMATION AND METAMORPHISM:
# ===============================================================================================


def Deff(T, rho):
    rhoice = 917

    # Deff = Dv(T) * (3 / 2 * (1 - rho / rhoice) - 1 / 2)

    Deff = Dv(T)  # in the end we just use vapor diffusivity in air

    # Deff = Deff/10

    return Deff


def Cv(T):
    # saturation vapour pressure
    Cv0 = 2.173 * 1e-3
    Rv = 462
    Lsub = 2.6 * 1e9
    rhoice = 917
    T0 = 273.16

    return Cv0 * np.exp(Lsub / Rv / rhoice * (1 / T0 - 1 / T))


def finitediff(y, dx=1.):
    # O(∆x2) finite differences

    # centered difference
    # f'(x) : {f (x + ∆x) − f (x − ∆x)}/(2∆x)
    # f ′′(x) : {f (x + ∆x) − 2f (x) + f (x − ∆x)}/∆x2

    # forward difference
    # f ′(x) : {−3f (x) + 4f (x + ∆x) − f (x + 2∆x)}/(2∆x)
    # f ′′(x) : {2f (x) − 5f (x + ∆x) + 4f (x + 2∆x) − f (x + 3∆x)}/∆x3

    # backward difference
    # f'(x) : {3f (x) − 4f (x − ∆x) + f (x − 2∆x)}/(2∆x)
    # f ′′(x) : {2f (x) − 5f (x − ∆x) + 4f (x − 2∆x) − f (x − 3∆x)}/∆x3

    # it is appropriate to use a forward difference at the left endpoint x = x1, a backward difference at the right endpoint x = xn, and centered difference formulas for the interior points.

    # right hand point

    diffy = np.full(y.shape, np.nan)
    diffy[1:-1] = (y[2:] - y[:-2]) / 2 / dx  # interior points
    diffy[0] = (-3 * y[0] + 4 * y[1] - y[2]) / 2 / dx
    diffy[-1] = (3 * y[-1] - 4 * y[-2] + y[-3]) / 2 / dx

    return diffy


def get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, ndiff=1., equilibmodel='Maj', kinemodel='Merlivat'):
    # compute all the change of mass in the vapor

    # here equilibmodel determines the isotopic ratio of the isotopic flux

    cv = Cv(tprofile)  # get saturation vapour pressure at equilibrium

    deff = Dv(tprofile)  # water vapour diffusivity in air

    flux = - deff * finitediff(cv, dz)  # mass flux in unit of kg / m2 / s
    flux[-3:] = flux[
        -3]  # homogeneous flux at the bottom -> no mass change (cancels unwanted border effects at the bottom)

    deltacv = - dt * finitediff(flux, dz)  # total flux over timestep

    diffratio18 = Diff_ratio_air(kinemodel, '18')
    diffratioD = Diff_ratio_air(kinemodel, 'D')

    alphaeq18O = Frac_eq(equilibmodel, '18', tprofile)
    alphaeqD = Frac_eq(equilibmodel, 'D', tprofile)

    # for the condensation scheme, the vapour is assumed to originate
    # from parts of the profile where vapour is sublimating
    # the temperature used for the sublimation alphaeq is the average T where we have sublimation
    # if np.sum(deltacv<0)>0:

    # note that using Tsubl or T+10 or T has very little impact
    # note that using the isotopic ratio of where it sublimates has little impact

    if np.sum(deltacv < 0) > 0:
        Tsubl = np.nanmean(tprofile[deltacv < 0])

        R18Osnowsubl = np.nanmean(R18Osnow[deltacv < 0])
        RDsnowsubl = np.nanmean(RDsnow[deltacv < 0])
    else:
        Tsubl = tprofile

        R18Osnowsubl = R18Osnow
        RDsnowsubl = RDsnow

    # alphaeq18Osubl = Frac_eq(equilibmodel, '18', tprofile+deltaT)
    # alphaeqDsubl = Frac_eq(equilibmodel, 'D', tprofile+deltaT)

    alphaeq18Osubl = Frac_eq(equilibmodel, '18', Tsubl)
    alphaeqDsubl = Frac_eq(equilibmodel, 'D', Tsubl)

    rhoice = 917
    vfrac = (1. - rho / rhoice)

    mvapexcess = vfrac * dz * deltacv  # excess vapor mass

    # casado 2021 formula

    # base case (initialize array, equilibrium fractionation will only be applied when deltacv <=0 (sublimation))

    R18Ovapexcess = np.array(R18Osnow / alphaeq18O)
    RDvapexcess = np.array(RDsnow / alphaeq18O)

    # SUBLIMATION

    # R18Ovapexcess[deltacv<0] = R18Osnow[deltacv<0] # no fractionation at sublimation
    # RDvapexcess[deltacv<0] = RDsnow[deltacv<0]

    # R18Ovapexcess[deltacv<0] = (R18Osnow/alphaeq18O)[deltacv<0]
    # RDvapexcess[deltacv<0] = (RDsnow/alphaeq18O)[deltacv<0]

    # CONDENSATION
    # R18Ovapexcess[deltacv>0] = R18Osnow[deltacv>0] # no fractionation at condensation
    # RDvapexcess[deltacv>0] = RDsnow[deltacv>0]

    # R18Osnowsubl = R18Osnow
    # RDsnowsubl = RDsnow

    R18Ovapexcess[deltacv > 0] = (R18Osnowsubl * diffratio18 ** ndiff * alphaeq18O / alphaeq18Osubl)[deltacv > 0]
    RDvapexcess[deltacv > 0] = (RDsnowsubl * diffratioD ** ndiff * alphaeqD / alphaeqDsubl)[deltacv > 0]

    return mvapexcess, R18Ovapexcess, RDvapexcess, flux


def meta_step(rho, R18Osnow, RDsnow, tprofile, dz, dt, ndiff=1., equilibmodel='Maj', kinemodel='Merlivat',
              meta_flux_boost=1.):
    mvapexcess, R18Ovapexcess, RDvapexcess, flux = get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt,
                                                                 ndiff, equilibmodel, kinemodel)

    mvapexcess *= meta_flux_boost
    flux *= meta_flux_boost  # only for monitoring purposes

    Msnow0 = rho * dz
    # mvapini = cv1*dz*(1-rho1/rhoice) # in units of kg/m2
    # Msnow = Msnow0 - mvapini

    Msnowfinal = Msnow0 + mvapexcess

    R18Osnowfinal = (R18Osnow * Msnow0 + mvapexcess * R18Ovapexcess) / Msnowfinal

    RDsnowfinal = (RDsnow * Msnow0 + mvapexcess * RDvapexcess) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal, mvapexcess, flux


##################
# SUBLIMATION

def get_vapor_flux_Riso(R18Osnow, RDsnow, tsurf, R18Ovap, RDvap, h=0.8, ndiff=0.4,
                        equilibmodel='Maj', kinemodel='Merlivat'):
    k18O = kdiff(kinemodel, '18', ndiff)
    kD = kdiff(kinemodel, 'D', ndiff)

    alphaeq18O = Frac_eq(equilibmodel, '18', tsurf)
    alphaeqD = Frac_eq(equilibmodel, 'D', tsurf)

    if R18Ovap is None:
        # closure assumption formula
        R18Osf = 1 / alphaeq18O * (1 - k18O) / (1 - h * k18O) * R18Osnow
        RDsf = 1 / alphaeqD * (1 - kD) / (1 - h * kD) * RDsnow

    else:  # and assume RD is also not None
        # closure assumption formula
        R18Osf = (1 - k18O) / (1 - h) * (1 / alphaeq18O * R18Osnow - h * R18Ovap)
        RDsf = (1 - kD) / (1 - h) * (1 / alphaeqD * RDsnow - h * RDvap)

    # return isotopic composition of sublimation flux
    return R18Osf, RDsf


#########################################
# =======================================================================================
# Sublimation ONE step
# =======================================================================================

def sublimation_one_step(rho, R18O, RD, tsurf, surfind, evap, weight, dz,
                         R18Ovap=None, RDvap=None, ndiff=0.4,
                         equilibmodel='Maj', kinemodel='Merlivat', h=0.8):
    # tsurf is a timeseries
    # evap is a timeseries
    # surfind is a timeseries
    # weight is the physical extend of sublimation

    evapz_inst = np.bincount(surfind, weights=evap)[
        :-1]  # total evaporation affecting each depth cell in the interpolated array
    evapz = np.convolve(evapz_inst, weight, mode='full')[
        :len(rho)]  # mean temperature during evap in each cell # cut convolution at len (depthwe)

    # what is important when summing up is the product of evap and 1/alphaeq

    alphaeq18O = Frac_eq(equilibmodel, '18', tsurf)
    alphaeqD = Frac_eq(equilibmodel, 'D', tsurf)

    evapalphaeq18Oz_inst = np.bincount(surfind, weights=evap * 1 / alphaeq18O)[:-1]
    evapalphaeq18Oz = np.convolve(evapalphaeq18Oz_inst, weight, mode='full')[
        :len(rho)]  # mean temperature during evap in each cell

    evapalphaeqDz_inst = np.bincount(surfind, weights=evap * 1 / alphaeqD)[:-1]
    evapalphaeqDz = np.convolve(evapalphaeqDz_inst, weight, mode='full')[
        :len(rho)]  # mean temperature during evap in each cell

    k18O = kdiff(kinemodel, '18', ndiff)
    kD = kdiff(kinemodel, 'D', ndiff)

    if R18Ovap is None:
        # closure assumption formula
        TExR18Osf = (1 - k18O) / (1 - h * k18O) * evapalphaeq18Oz * R18O
        TExRDsf = (1 - kD) / (1 - h * kD) * evapalphaeqDz * RD

    else:  # and assume RD is also not None
        # closure assumption formula
        print('not implemented')
        # R18Osf = (1 - k18O) / (1 - h) * (1 / alphaeq18O * R18O - h * R18Ovap)
        # RDsf = (1 - kD) / (1 - h) * (1 / alphaeqD * RDsnow - h * RDvap)

        TExR18Osf = np.full(R18O.shape, np.nan)
        TExRDsf = np.full(RD.shape, np.nan)

    Msnow0 = rho * dz

    Msnowfinal = Msnow0 - evapz

    R18Ofinal = (Msnow0 * R18O - TExR18Osf) / Msnowfinal

    RDfinal = (Msnow0 * RD - TExRDsf) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Ofinal, RDfinal


#################################################
#################################################
### Sublimation

def sublimation_step(rho, R18Osnow, RDsnow, tsurf, TE, dz, R18Ovap=None, RDvap=None, ndiff=0.4, equilibmodel='Maj',
                     h=0.8, kinemodel='Merlivat'):
    # TE = evap * dt which is why this loop doesn't take dt as input

    # spec = 18O or D
    # R = isotopes vs depth at step i
    # TE = evaporation profile at step i (sum(TE) = te[i] total evaporation at step i in the model)
    # M = mass vs depth at stempep i
    # alphaeq = equilibrium fractionation coefficient at surface
    # k = diffusion ratio coefficient

    Msnow0 = rho * dz

    R18Osf, RDsf = get_vapor_flux_Riso(R18Osnow, RDsnow, tsurf, R18Ovap, RDvap, h, ndiff, equilibmodel, kinemodel)

    Msnowfinal = Msnow0 - TE

    R18Osnowfinal = (Msnow0 * R18Osnow - TE * R18Osf) / Msnowfinal

    RDsnowfinal = (Msnow0 * RDsnow - TE * RDsf) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal


def sublimation_profile(deptharray, subl_depth_m, sublprofile='triangle'):
    # create a 1D array that has just the sublimation values at time Ti

    if sublprofile == 'triangle':
        weight = np.maximum(subl_depth_m - deptharray, 0)
        weight /= np.sum(weight)

    elif sublprofile == 'square':
        weight = (deptharray < subl_depth_m)
        weight /= np.sum(weight)

    elif sublprofile == 'exponential':
        weight = np.exp(-deptharray / subl_depth_m)
        weight /= np.sum(weight)

    return weight


##################################################
##################################################
### THE MAIN LOOP
##################################################
##################################################

def sublimation_metamorphism(d18O,
                             dD,
                             rho,
                             depth,
                             time,
                             tsurf,
                             depth_raw_snow_uncompacted,
                             evap_flux,
                             metamorphism,
                             sublimation,
                             Tanalytic,
                             Dtherm,  # thermal diffusivity of snow
                             meta_flux_multiplier=250,
                             firn_temperature_profile='analytic',
                             Tamplitude_daily=7.5,
                             save_surface=False,
                             output_format=None):  # +-7.5K for the daily cycle at Dome C in summer
    ## Initialization

    # kinemodel = 'Cappa' # 'Cappa','Merlivat' # kinetic fractionation coeff for subl and meta

    # equilibmodel = 'Maj' # 'Maj','El' # kinetic fractionation coeff for subl and meta

    kinemodel = 'Merlivat'
    equilibmodel = 'Maj'

    progressbar = (output_format == 'full')  # if output is full, show progress bar

    dt = np.diff(time)[0]
    res = np.mean(np.diff(depth))
    nyears = int((time[-1] - time[0]) / 24 / 365.25 / 3600)

    # Version TEMP pour article à TODO: à suprimer avant publication
    ##########################################################
    ##########################################################


    # start block: the goal of this block is to go from Tamplitude_daily (several inputs possible)
    #              -> to a 1-D array of length(time) with amplitude for each day

    # Tamplitude_daily is either
    # a string 'from input' -> computes from input and input should be AT LEAST 6 hourly
    # a float -> constant daily amplitude cycle, should be representative of summer
    # a list/array of size 12
    # (if input is otherwise daily) a pandas series with 6-hourly input or less to compute
    #                               the daily amplitude to be used for daily analytic temperature profiles

    if type(Tamplitude_daily) == str and Tamplitude_daily == 'input':
        if nyears > 1000:
            raise ValueError(
                "Tamplitude_daily as 'input' only available on input less than 1000 years (requires datetime libraries)")

        if dt > 6 * 3600:

            raise ValueError(" Tamplitude_daily was set as 'input': Please provide input at resolution higher or equal to 6-hourly.\
            Alternatively, provide daily temperature amplitudes as a list of length 12 with amplitudes for each month")

        else:
            date = np.datetime64('1970-01-01') + (time * 1e9).astype('timedelta64[ns]')
            Tamplitudes12 = get_daily_cycle_amplitudes(date, tsurf)
            # an array of length(time) which associate each day to the daily amplitude of the day's month

    elif type(Tamplitude_daily) == float:
        Tamplitudes12 = np.full(12, Tamplitude_daily)

    elif type(Tamplitude_daily) == list:
        if len(Tamplitude_daily) != 12:
            raise ValueError(" Tamplitude_daily should be a list of length 12 with amplitudes for each month")
        else:
            Tamplitudes12 = np.array(Tamplitude_daily)

    elif type(Tamplitude_daily) == pd.Series:
        temphourly = Tamplitude_daily.values
        datehourly = Tamplitude_daily.index
        Tamplitudes12 = get_daily_cycle_amplitudes(datehourly, temphourly)

    elif Tamplitude_daily == 'DC':
        # default values for Dome C calculated from the observational Dataset of Ollivier et al. 2025 for 2018-2021.
        Tamplitudes12 = [7.5, 7.5, 5, 1, 0.0, 0.0, 0.0, 0.0, 3, 7, 7.5, 7.5]

    print('Daily temperature amplitudes for Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec = ', Tamplitudes12)

    # monthind: an array of length(time) which associate each day with the day's month
    monthind = get_monthind(time)

    # end block
    ######################################################
    ######################################################

# Version DEF
    # ##########################################################
    # ##########################################################
    # # start block: the goal of this block is to go from Tamplitude_daily (several inputs possible)
    # #              -> to a 1-D array of length(time) with amplitude for each day
    #
    # # Tamplitude_daily is either
    # # a string 'from input' -> computes from input and input should be AT LEAST 6 hourly
    # # a float -> constant daily amplitude cycle, should be representative of summer
    # # a list/array of size 12
    # # (if input is otherwise daily) a pandas series with 6-hourly input or less to compute
    # #                               the daily amplitude to be used for daily analytic temperature profiles
    #
    # date = np.datetime64('1970-01-01') + (time * 1e9).astype('timedelta64[ns]')
    #
    # if type(Tamplitude_daily) == str and Tamplitude_daily == 'input':
    #
    #     if dt > 6 * 3600:
    #
    #         raise ValueError(" Tamplitude_daily was set as 'input': Please provide input at resolution higher or equal to 6-hourly.\
    #         Alternatively, provide daily temperature amplitudes as a list of length 12 with amplitudes for each month")
    #
    #     else:
    #
    #         Tamplitudes12 = get_daily_cycle_amplitudes(date, tsurf)
    #         # an array of length(time) which associate each day to the daily amplitude of the day's month
    #
    # elif type(Tamplitude_daily) == float:
    #     Tamplitudes12 = np.full(12, Tamplitude_daily)
    #
    # elif type(Tamplitude_daily) == list:
    #     if len(Tamplitude_daily) != 12:
    #         raise ValueError(" Tamplitude_daily should be a list of length 12 with amplitudes for each month")
    #     else:
    #         Tamplitudes12 = np.array(Tamplitude_daily)
    #
    # elif type(Tamplitude_daily) == pd.Series:
    #     temphourly = Tamplitude_daily.values
    #     datehourly = date.index
    #     Tamplitudes12 = get_daily_cycle_amplitudes(datehourly, temphourly)
    #
    # elif Tamplitude_daily == 'DC':
    #     # default values for Dome C calculated from the observational Dataset of Ollivier et al. 2025 for 2018-2021.
    #     Tamplitudes12 = [7.5, 7.5, 5, 1, 0.0, 0.0, 0.0, 0.0, 3, 7, 7.5, 7.5]
    #
    # # print('Daily temperature amplitudes for Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec = ', Tamplitudes12)
    #
    # # monthind: an array of length(time) which associate each day with the day's month
    # monthind = pd.DatetimeIndex(date).month.values - 1
    #
    # # end block
    # ######################################################
    # ######################################################

    # on va simplifier tout ça plus tard

    run_meta = (metamorphism == 'timeloop')

    run_subl = (evap_flux is not None and sublimation == 'timeloop')

    if Tamplitude_daily != 'Dome C' and dt != 24 * 3600:  # 'Dome C' is the default value

        print('Warning: daily amplitude was specified but dt is not daily')

    if dt < 6 * 3600 and type(firn_temperature_profile) == str and firn_temperature_profile == 'numeric':
        print('Warning: numeric temperature profiles on 6hourly timesteps or less is S.L.O.W.')

    # get position of depth of day i in the equidistant array
    # notice the inversion here again because we are running forward in time and depth_raw was flipped
    # (everything would be more natural in reversed "elevation" scale, maybe..
    surfind = np.digitize(depth_raw_snow_uncompacted[::-1], depth)

    ##!!! the meat

    minind = np.argmax(
        surfind < len(depth))  # before this index, nothing has build up, we would manipulate empty arrays

    meta_window = 3.  # start with 2 meters
    meta_depth_array = np.arange(0, meta_window, res)
    meta_depth_e = int(np.ceil(meta_window / res))

    susl = slice(0, int(1.5e-2 / res))  # surface slice: 1.5cm from surface
    # condition for applying condensation is that the surface is colder than the subsurface
    # the sublimation zone in the sub-surface is located around the inflexion point of the daily cycle
    # in the metamorphism sub-routine we will compute the average gradient between this zone
    # and the surface zone defined as 5cm in vertical span

    fdaily = 1 / 24 / 3600
    dd = np.sqrt(Dtherm / np.pi / fdaily)  # skin depth of the daily cycle
    ip = np.pi / 2 * dd  # inflexion point of sin(2 pi f t - z/d ) when z = pi/2 * d
    ip_ind = np.argmin(np.abs(meta_depth_array - ip))  # index of the sublimation depth
    ipsl = slice(ip_ind - int(2.5e-2 / res), ip_ind + int(2.5e-2 / res))  # inflexion point slice: 5cm around ip
    susl = slice(0, int(5e-2 / res))  # surface slice: 5cm from surface
    # print(dd, ip_ind, ipsl, susl)

    if dt == 24 * 3600:

        nstep = 4  # decompose the daily 24 hours cycle in four 6-hourly timesteps
        dth = int(24 / nstep) * 3600

    else:
        dth = dt

    # prepare a daily temperature array for each month
    # tdaily = np.full((12,nstep,len(meta_depth_array)),np.nan) # 12 months x 4 steps x length of meta_depth_array
    tdaily = []

    for month in np.arange(0, 12):
        all_tprofiles = Tdaily(meta_depth_array, np.arange(0, 24 * 3600, int(24 / nstep) * 3600),
                               Dtherm, Tamplitudes12[month])

        selected_tprofiles = [tdailyi for tdailyi in all_tprofiles
                              # if tdailyi[0]<0 # surface colder than sub-surface
                              # if np.nanmean(tdailyi[ipsl])-np.nanmean(tdailyi[susl])>0
                              # subsurface warmer than surface
                              ]
        # print(month, len(selected_tprofiles))
        tdaily.append(np.array(selected_tprofiles))

    # sublimation depth

    subl_depth = 3e-2  # 5 centimeters
    subl_window = 5 * subl_depth

    subl_depth_array = np.arange(0, subl_window, res)
    weight = sublimation_profile(subl_depth_array, subl_depth, sublprofile='exponential')
    subl_depth_e = int(np.ceil(subl_window / res))

    # surface window depth
    # 2d view to save upper surface
    if save_surface:
        surf_window_m = 0.5  # a window to extract top 30cm of uncompacted snow
        surf_window_e = int(np.ceil(surf_window_m / res))
        # surf_depth = depth[:surf_window_e]
        surf_depth = np.arange(surf_window_e) * res

        R18O_array = np.full((len(time), surf_window_e), np.nan)
        RD_array = np.full((len(time), surf_window_e), np.nan)
        rho_array = np.full((len(time), surf_window_e), np.nan)
        temp_array = np.full((len(time), surf_window_e), np.nan)
        masschange_array = np.full((len(time), surf_window_e), np.nan)
        flux_array = np.full((len(time), surf_window_e), np.nan)

    # temperature solver runs at centimeter resolution
    # initialization relative to temperature
    # (only runs if metamorphism is needed)

    # NUMERIC SOLVER
    if run_meta and type(firn_temperature_profile) == str and firn_temperature_profile == 'numeric':
        temp_depth_array = np.arange(0, 5, 1e-2)  # down to 5 meters at 1cm resolution

        alpha = Dtherm * dt / (1e-2) ** 2

        # temperature at depth of 5 meters is approximated with the analytic solution
        tbottom = Tanalytic(max(temp_depth_array), np.arange(len(tsurf)) * dt)

        T0 = Tanalytic(temp_depth_array, 0)  # temperature profile at time 0 = analaytic solution
        Ti = T0  # initial conditions
        cnmatrix = CN_matrix(len(Ti), alpha)

    # ANALYTIC SOLVER
    if run_meta and type(firn_temperature_profile) == str and firn_temperature_profile == 'analytic':
        # pre-evalutate the daily analytic temperature profiles
        # and store the value in a numpy array
        Tanalyticfast = make_tanalytic_fast(Tanalytic,
                                            depth_array=meta_depth_array)

        # TEMPERATURE PROFILE GIVEN AS INPUT
    if run_meta and type(firn_temperature_profile) == xr.DataArray:
        ## if firn_temperature_profile is given as a xr dataset
        # cast depth to meta_depth_array and
        # datarray should have a coordinate "time" in np.datetime64
        # and a coordinate "depth" in meters (float)
        # print('process input firn temperature prior to loop')

        date = seconds_to_date(time)
        date_in = firn_temperature_profile['time'].values

        if date_in[0] > date[0] or date_in[-1] < date[-1]:
            print('!!! Warning !!! input firn temperature does not cover date range')
            print('timeinput: {0} - {1}, firn temp input: {2} - {3}'.format(date[0],
                                                                            date[-1],
                                                                            date_in[0],
                                                                            date_in[-1]))

        other = xr.DataArray(
            np.full((len(time), len(meta_depth_array)), np.nan),
            [("time", date), ("depth", meta_depth_array)],
        )
        temp = firn_temperature_profile.interp_like(other).values
        # print('conversion succesfull')

    # indices to iterate over in the time loop

    timeloop = range(minind, len(time))

    if not (save_surface or run_meta or run_subl):
        timeloop = []  # skip timeloop

    elif progressbar:
        timeloop = tqdm(range(minind, len(time)))

    # we go through the timeloop in isotopic ratios
    R18O = isotopes.delta_to_R(d18O, '18')
    RD = isotopes.delta_to_R(dD, 'D')

    ## TIMELOOP
    for i in timeloop:

        surfindi = surfind[i]

        ### !!! DAILY TEMPERATURE PROFILE !!!

        if run_meta:
            # now, we only compute temperature profile if we need it for metamorphism
            # but this could change in the future

            if type(firn_temperature_profile) == xr.DataArray:

                # the depth array of tprofile is assumed to be aligned with meta depth array
                # the time indexing of tprofile is assumed to be aligned with the time loop

                tprofilei0 = temp[i]

            elif firn_temperature_profile == 'analytic':

                # tprofilei0 = Tanalyticfast(meta_depth_array,i*dt)
                tprofilei0 = Tanalyticfast(i * dt)

            elif firn_temperature_profile == 'numeric':

                Ti = CN_step(Ti, alpha, cnmatrix, tsurf[i], tbottom[
                    i])  # use the analytic solution as boundary condition for the bottom
                tprofilei0 = np.interp(meta_depth_array, temp_depth_array, Ti)

        ### IOmixing ZONE!!!

        if False:
            # ines ollivier a.k.a input output mixing
            iodepth = 1e-2  # 4cm mixing
            ioslice = slice(surfindi, surfindi + int(iodepth / res))
            R18O[ioslice] = np.nansum(R18O[ioslice] * rho[ioslice]) / np.nansum(rho[ioslice])
            RD[ioslice] = np.nansum(RD[ioslice] * rho[ioslice]) / np.nansum(rho[ioslice])
            rho[ioslice] = np.nanmean(rho[ioslice])  # rho = mass on an even grid

        ############################
        ############################
        ### !!! SUBLIMATION ZONE !!!
        ############################
        ############################

        if run_subl:
            sublsli = slice(surfindi, surfindi + subl_depth_e)

            R18Oi = R18O[sublsli]
            RDi = RD[sublsli]
            rhoi = rho[sublsli]

            TEi = evap_flux[i] * weight
            TEi = TEi[:len(rhoi)]  # truncate TEi for the bottom part

            # for j,hh in enumerate(amplitudes):
            #   tsurfi = tsurf[i] + hh
            #    rhoi, R18Oi, RDi = sublimation_step(rhoi, R18Oi, RDi, tsurfi, TEi/H, res,
            #                                        R18Ovap=None,
            #                                        RDvap=None,
            #                                        ndiff=0.4,
            #                                        equilibmodel='Maj',
            #                                        kinemodel='Merlivat',
            #                                        h=0.8)

            # decomposing sublimation in timesteps with daily cycle
            # has little to no effect

            rhoi, R18Oi, RDi = sublimation_step(rhoi, R18Oi, RDi, tsurf[i], TEi, res,
                                                R18Ovap=None,
                                                RDvap=None,
                                                ndiff=0.4,
                                                equilibmodel=equilibmodel,
                                                kinemodel=kinemodel,
                                                h=0.8)

            R18O[sublsli] = R18Oi

            RD[sublsli] = RDi

            rho[sublsli] = rhoi

        #############################
        #############################
        ### !!! METAMORPHISM ZONE !!!
        #############################
        #############################

        if run_meta:

            metasli = slice(surfindi, surfindi + meta_depth_e)

            R18Oi = R18O[metasli]
            RDi = RD[metasli]
            rhoi = rho[metasli]

            tprofilei0 = tprofilei0  # [:len(rhoi)]
            mvapexcessi = np.full(rhoi.shape, 0.)
            fluxi = np.full(rhoi.shape, 0.)

            if len(R18Oi) > 4 :  # required to apply forward finite difference in meta flux

                mvapexcessi = []
                fluxi = []

                for j, tdailyi in enumerate(tdaily[monthind[i]]):

                    # conditions on tdailyi, such as night only condensation

                    tprofilei = (tprofilei0 + tdailyi)
                    # [Tcondition]
                    if tdailyi[0] <= 0 and np.diff(tprofilei0)[0] > 0:
                        # if np.nanmean(tprofilei[ipsl]-tprofilei[susl])>0:
                        tprofilei = tprofilei[:len(rhoi)]
                        rhoi, R18Oi, RDi, mvapexcessj, fluxj = meta_step(rhoi,
                                                                            R18Oi,
                                                                            RDi,
                                                                            tprofilei,
                                                                            dz=res,
                                                                            dt=dth,
                                                                            ndiff=1.,
                                                                            equilibmodel=equilibmodel,
                                                                            kinemodel=kinemodel,
                                                                            # blocksize=metabs,
                                                                            meta_flux_boost=meta_flux_multiplier)

                        mvapexcessi.append(mvapexcessj)
                        fluxi.append(fluxj)

                if len(mvapexcessi) > 0:
                    mvapexcessi = np.nansum(np.array(mvapexcessi), axis=0)
                    fluxi = np.nansum(np.array(fluxi), axis=0)

                else:
                    mvapexcessi = np.full(R18Oi.shape, 0.)
                    fluxi = np.full(R18Oi.shape, 0.)

            R18O[metasli] = R18Oi

            RD[metasli] = RDi

            rho[metasli] = rhoi

        if np.min(rho) < 0:
            print('warning, fluxes exceeded snow layer content')

        ### !!! Surface zone !!! ####
        # now save the master array from surface to bottom
        if save_surface:
            surfsli = slice(surfindi, surfindi + surf_window_e)
            L = len(R18O[surfsli])
            R18O_array[i][:L] = np.array(R18O[surfsli])
            RD_array[i][:L] = np.array(RD[surfsli])
            rho_array[i][:L] = np.array(rho[surfsli])
            # temp_array has length meta_depth_m
            # and meta_depth_m>surf_depth_m so this should be ok
            if run_meta:
                temp_array[i][:len(tprofilei0)] = np.array(tprofilei0)[:temp_array.shape[1]]
                masschange_array[i][:L][:len(mvapexcessi)] = mvapexcessi[:L]
                flux_array[i][:L][:len(mvapexcessi)] = fluxi[:L]

    if evap_flux is not None and sublimation == 'onestep':
        rho, R18O, RD = sublimation_one_step(rho, R18O, RD, tsurf, surfind, evap_flux, weight, dz=res,
                                             R18Ovap=None, RDvap=None, ndiff=0.4,
                                             equilibmodel=equilibmodel, kinemodel=kinemodel, h=0.8)

    # post timeloop
    # revert back to delta values... if you prefer this

    if metamorphism == 'mockup':
        sigmameta = np.full(len(d18O), 1e-2)  # 2 centimeters
        R18O = Diffuse_record_1D(R18O, sigmameta / res)
        RD = Diffuse_record_1D(RD, sigmameta / res)

    d18O = isotopes.R_to_delta(R18O, '18')
    dD = isotopes.R_to_delta(RD, 'D')

    if save_surface:
        d18O_array = isotopes.R_to_delta(R18O_array, '18')
        dD_array = isotopes.R_to_delta(RD_array, 'D')

    if save_surface:
        return d18O, dD, rho, surf_depth, d18O_array, dD_array, rho_array, temp_array, masschange_array, flux_array
    else:
        return d18O, dD, rho, None, None, None, None, None, None, None