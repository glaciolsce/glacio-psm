import numpy as np
import scipy.interpolate
import scipy.stats
import pandas as pd
# from src.utils.utils import utils
import src.snow_physic as physics
import src.init_snowpack as snow_pack

def Virtual_Firn_Core_generator_1D(time, temp, prec, precipd18O, precipdD, sp,
                                   noise_level, noise_scale, depth_comput, d18_from_temp=False,
                                   rho_profil = None, rho_surface = None, thinning_profil = None):
    """
    VFC (Virtual Firn Core) calculation from model outputs and VFC parameters. The VFC generation is decomposed into differents STEPs for each
    physical processe. Most of STEPs call then functions grouped in "snow_physics" where physical processes are modeled.
    :param time: 1D ndarray: timestamp: seconds since 1970-01-01
    :param temp: 1D ndarray: temperature in Kelvins
    :param prec: 1D ndarray: precipiation amount in kg.m-2
    :param precipd18O: 1D ndarray: d18O of precipitation
    :param precipdD: 1D ndarray: dD of precipitation
    :param sp: 1D ndarray: surface pressure in hPa
    :param rho_profil: polynomial representation of density vs. depth [X^n , ..., X^0]
    :param rho_surface: list : single density of surface snow constant OR same size as time IF 'None' => use of init_snowpack.py to determine
    :param noise_level: scalar float: the relative amount of noise compared to the input signal (0 % to 100 % here [0,1])
    :param noise_scale: scalar float: the length at which the noise impacts the signal (from 1 to 10 cm of snow)
    :param depth_comput: 1D ndarray : reglar grid on which the firncore is computed in meters of snow
    :param thining_profil: panda dataframe containing 3 columns: depth(m), thinning(1 - 0), temperature (°C)
    :return: 1D arrays correspind to:
    depth_even
    time_even
    d18O_even
    d18O_diff
    dD_even
    dD_diff
    rho_even
    sigma18
    sigmaD
    """

    # rho_profil = None
    rho_profil_model = 'HL'
    dom = 'Ant'

    # =======================================================================================
    #STEP 0: preparation
    # =======================================================================================

    #domaine to use for surface snow or density profil calculation
    if dom == 'Ant':
        # param_snowtemperature = snow_pack.default_param_snowtemperature_antarctica()
        param_logaccu = snow_pack.default_param_logaccu_antarctica()
        param_surfacedensity = snow_pack.default_param_surfacedensity_antarctica()

    elif dom == 'Green':
        # param_snowtemperature = snow_pack.default_param_snowtemperature_greenland()
        param_logaccu = snow_pack.default_param_logaccu_greenland()
        param_surfacedensity = snow_pack.default_param_surfacedensity_greenland()

    if rho_surface is None:
        # rho_surface = [snow_pack.init_surfacedensity(np.nanmean(temp)-273.15,
        #                               param_surfacedensity)]
        rho_surface = [350.]

    # accu : mean annual accumulation in mm w.e. yr-1 = kg m-2 yr-1)
    accu = np.sum(prec) / ((time[-1] - time[0]) / (365.25 * 24 * 3600))

    # Negative precipitation cannot be taken into account
    # set prec_snow_threshold (in m day-1 snow equivalent)

    prec_threshold = 1e-10
    mask_prec = prec >= prec_threshold
    prec = np.where(mask_prec, prec, 0)

    temp_mean = np.nanmean(temp)

    temp = np.where(mask_prec, temp, np.nan)
    d18O = np.where(mask_prec, precipd18O, np.nan)
    dD = np.where(mask_prec, precipdD, np.nan)

    if d18_from_temp:
        d18O = np.where(mask_prec, temp-273.15, np.nan)*0.49 -30.79 #0.46 ‰ ◦C−1

    # =======================================================================================
    # STEP 1 ACCUMULATION in mass
    # reverse time axis for computing cumsum of depth from present
    # =======================================================================================

    if len(rho_surface) > 1:
        depth_raw = np.cumsum(np.flip(prec*(rho_surface/np.mean(rho_surface)))) / 997
    elif len(rho_surface) == 1:
        depth_raw = np.cumsum(np.flip(prec)) / 997  # converted to mmwe equivalent

    # flip arrays to go from 'past to present' timeseries to 'surface to bottom' ice core
    time_raw = np.flip(time)
    d18O_raw = np.flip(d18O)
    dD_raw = np.flip(dD)

    res = depth_comput[1]

    rho_surface = np.mean(rho_surface)
    depthwe = depth_comput * rho_surface / 997

    # if len(rho_surface) > 1:
    #     rho_surface = np.mean(rho_surface)
    #     depthwe = depth_comput * rho_surface / 997
    #
    # elif len(rho_surface) == 1:
    #     rho_surface = rho_surface[0]
    #     depthwe = depth_comput * rho_surface / 997

    # =======================================================================================
    # STEP 2 INTERPOLATION (mass conservation)
    # =======================================================================================

    mask_prec = ~np.isnan(d18O_raw)

    d18O_interp = scipy.interpolate.interp1d(depth_raw[mask_prec], d18O_raw[mask_prec],
                                             kind='next', bounds_error=False,
                                             fill_value="nan")(depthwe)
    dD_interp = scipy.interpolate.interp1d(depth_raw[mask_prec], dD_raw[mask_prec],
                                           kind='next', bounds_error=False,
                                           fill_value="nan")(depthwe)
    # time_interp = scipy.interpolate.interp1d(depth_raw[mask_prec], time_raw[mask_prec],
    #                                          kind='next', bounds_error=False,
    #                                          fill_value="nan")(depthwe)

    time_interp = scipy.interpolate.interp1d(depth_raw[mask_prec], time_raw[mask_prec],
                                             kind='linear', bounds_error=False,
                                             fill_value="extrapolate")(depthwe)

    # cleaning
    mask_nan = ~np.isnan(d18O_interp)
    d18O_interp = d18O_interp[mask_nan]
    dD_interp = dD_interp[mask_nan]
    time_interp = time_interp[mask_nan]
    depthwe = depthwe[mask_nan]

    # delete useless variables
    del d18O_raw
    del dD_raw
    del depth_raw
    del mask_prec
    del prec
    del temp

    #=======================================================================================
    # STEP 3 (POST DEPOSITION)
    # =======================================================================================

    if noise_level > 0:
        d18O_interp = physics.stratigraphic_noise(d18O_interp, noise_scale, noise_level, rho_surface, depthwe)

    # =======================================================================================
    # STEP 4 densification (+"interpolation" to even snow depth)
    # =======================================================================================


    if rho_profil == None:

        if rho_profil_model == 'HL':

            depth_snow, rhod = physics.DensityHL_we(depthwe, rho_surface, temp_mean,
                                                    accu)  # depth snow is just the mapping from we to snow,  not equidistant yet
        elif rho_profil_model == 'Snowpack':

            snowpack_init = snow_pack.init_logaccu(temp_mean, param_logaccu)

            depth_snow, rhod = physics.Density_from_Snowpack(depthwe, temp_mean-273.15, snowpack_init, rho_surface)

        depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW
        # depth_even = depth_bins

        # we now regroup the array according to snow depth in an even grid
        # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass

        d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
        dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
        time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
        rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]

        depth_even = depth_bins[
            :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    else:  # we apply a polynomial model of densification

        depth_snow, rhod = physics.Density_from_rho_poly(depthwe, rho_profil)

        depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW

        d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
        dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
        time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
        rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]

        depth_even = depth_bins[
            :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    # cleaning
    mask_nan = ~np.isnan(time_even)
    d18O_even = d18O_even[mask_nan]
    dD_even = dD_even[mask_nan]
    time_even = time_even[mask_nan]
    rho_even = rho_even[mask_nan]
    depth_even = depth_even[mask_nan]

    # =======================================================================================
    # STEP 6 thining
    # =======================================================================================

    try:

        if thinning_profil == None:
            #Thinning is calculated  from the top to the bottom through a basic model

            thinning = physics.thinning_basic(depth_even)
            thinning[0] = 1. #

            borehole_temperature = temp_mean
            borehole_temperature = np.ones(np.shape(thinning), dtype=float) * (temp_mean)
            # ice_mask = rho_even >= 916
            # thining = np.ones(np.shape(ice_mask), dtype=float)
            #
            # if np.sum(ice_mask) > 0:
            #
            #     thickness_ice = np.diff(depth_even[ice_mask])
            #     thickness_ice = np.concatenate([[0], thickness_ice])
            #     depth_ice = np.cumsum(thickness_ice)
            #
            #     H = np.max(depth_ice)
            #     tA = depth_ice
            #     thining[ice_mask] = H*(1-np.exp(-tA/H))/depth_ice
            #     thining[np.isnan(thining)] = 1. #gerer la singulatiré / continuité
            #
            #     thickness_full = np.diff(depth_even)
            #     thickness_full = np.concatenate([[0], thickness_full])
            #     thickness_full = thickness_full*thining
            #     depth_even = np.cumsum(thickness_full)

    except:
        thinning = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.thinning,
                                                 kind='linear', bounds_error=False,
                                                 fill_value="nan")(depth_even)
        borehole_temperature = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.temperature,
                                              kind='linear', bounds_error=False,
                                              fill_value="nan")(depth_even) + 273.15

    #Apply the thinning to data series.

    thickness_full = np.diff(depth_even)
    thickness_full = np.concatenate([[0], thickness_full]) #final resolution
    thickness_full = thickness_full / thinning #final resolution unthinned
    depth_unthinned = np.cumsum(thickness_full) #depth of icecore unthinned
    thinning_to_apply = np.interp(depth_even, depth_unthinned, thinning) # thinning to apply to

    thickness_full = np.diff(depth_even)
    thickness_full = np.concatenate([[0], thickness_full])  # final resolution
    thickness_full = thickness_full * thinning_to_apply
    depth_thinned = np.cumsum(thickness_full)
    # now we are in 1mm resolution in SNOW

    depth_even = np.concatenate([[0], depth_even])

    d18O_even = scipy.stats.binned_statistic(depth_thinned, d18O_even, bins=depth_even)[0]
    dD_even = scipy.stats.binned_statistic(depth_thinned, dD_even, bins=depth_even)[0]
    time_even = scipy.stats.binned_statistic(depth_thinned, time_even, bins=depth_even)[0]
    rho_even = scipy.stats.binned_statistic(depth_thinned, rho_even, bins=depth_even)[0]

    depth_even = depth_even[
        :-1]

    # cleaning
    mask_nan = ~np.isnan(time_even)
    d18O_even = d18O_even[mask_nan]
    dD_even = dD_even[mask_nan]
    time_even = time_even[mask_nan]
    rho_even = rho_even[mask_nan]
    depth_even = depth_even[mask_nan]
    thinning = thinning[mask_nan]
    borehole_temperature = borehole_temperature[mask_nan]
 # =======================================================================================
    # STEP 5 diffusion
    # =======================================================================================

    #firn diffusion:
    sp = np.mean(sp)
    sigma18_firn, sigmaD = physics.Diffusionlength_1D(depth_even, rho_even, temp_mean, sp, accu)

    #icediffusion
    dt = np.abs(np.diff(time_even))
    dt = np.concatenate([[0], dt])
    sigma18_ice = physics.Diffusionlength_ice(depth_even, thinning, borehole_temperature, dt)

    #total diffusion
    sigma18 = np.sqrt( (sigma18_firn * thinning)**2 + (sigma18_ice)**2)

    del sp
    del temp_mean
    del depth_bins
    del depth_snow
    del rhod

    # ===================================================================================================================================

    d18O_diff = physics.Diffuse_record_1D(d18O_even, sigma18 / 100, res)  # sigma/100 because sigma is in centimeters
    dD_diff = physics.Diffuse_record_1D(dD_even, sigmaD / 100, res)

    # ===================================================================================================================================
    # Fill output arrays:

    depth_even = depth_comput

    d18O_diff_nan = np.empty(depth_even.shape)
    d18O_diff_nan[:] = np.nan
    d18O_diff_nan[:len(d18O_diff)] = d18O_diff
    d18O_diff = d18O_diff_nan

    d18O_even_nan = np.empty(depth_even.shape)
    d18O_even_nan[:] = np.nan
    d18O_even_nan[:len(d18O_even)] = d18O_even
    d18O_even = d18O_even_nan

    dD_diff_nan = np.empty(depth_even.shape)
    dD_diff_nan[:] = np.nan
    dD_diff_nan[:len(dD_diff)] = dD_diff
    dD_diff = dD_diff_nan

    dD_even_nan = np.empty(depth_even.shape)
    dD_even_nan[:] = np.nan
    dD_even_nan[:len(dD_even)] = dD_even
    dD_even = dD_even_nan

    time_even_nan = np.empty(depth_even.shape)
    time_even_nan[:] = np.nan
    time_even_nan[:len(time_even)] = time_even
    time_even = time_even_nan

    rho_even_nan = np.empty(depth_even.shape)
    rho_even_nan[:] = np.nan
    rho_even_nan[:len(rho_even)] = rho_even
    rho_even = rho_even_nan

    sigma18_nan = np.empty(depth_even.shape)
    sigma18_nan[:] = np.nan
    sigma18_nan[:len(sigma18)] = sigma18
    sigma18 = sigma18_nan

    sigmaD_nan = np.empty(depth_even.shape)
    sigmaD_nan[:] = np.nan
    sigmaD_nan[:len(sigmaD)] = sigmaD
    sigmaD = sigmaD_nan

    # sigma18_firn_nan = np.empty(depth_even.shape)
    # sigma18_firn_nan[:] = np.nan
    # sigma18_firn_nan[:len(sigma18_firn)] = sigma18_firn
    # sigma18_firn = sigma18_firn_nan
    #
    # sigma18_ice_nan = np.empty(depth_even.shape)
    # sigma18_ice_nan[:] = np.nan
    # sigma18_ice_nan[:len(sigma18_ice)] = sigma18_ice
    # sigma18_ice = sigma18_ice_nan

    # ===================================================================================================================================

    return depth_even, time_even, d18O_even, d18O_diff, dD_even, dD_diff, rho_even, sigma18, sigmaD