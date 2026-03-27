import numpy as np
import scipy.interpolate
import scipy.stats

import glacio_psm.init_snowpack as snow_pack

# from src.utils.utils import utils
import glacio_psm.snow_physics as physics


def Virtual_Firn_Core_generator_1D(
    time: np.ndarray,
    temp: np.ndarray,
    prec: np.ndarray,
    precipd18O: np.ndarray,
    precipdD: np.ndarray,
    sp: np.ndarray,
    noise_level: float,
    noise_scale: float,
    depth_comput: np.ndarray,
    rho_surface=None,
    rho_profil=None,
    rho_profil_model: str = "Snowpack",
    dom: str = "Ant",
):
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
    if time.ndim != 1:
        raise ValueError(f"Expected `time` as array of shape (n), got {time.shape}")
    if temp.ndim != 1:
        raise ValueError(f"Expected `temp` as array of shape (n), got {temp.shape}")
    if prec.ndim != 1:
        raise ValueError(f"Expected `prec` as array of shape (n), got {prec.shape}")
    if precipd18O.ndim != 1:
        raise ValueError(
            f"Expected `precipd18O` as array of shape (n), got {precipd18O.shape}"
        )
    if precipdD.ndim != 1:
        raise ValueError(
            f"Expected `precipdD` as array of shape (n), got {precipdD.shape}"
        )
    if (
        time.shape[0]
        != temp.shape[0]
        != prec.shape[0]
        != precipd18O.shape[0]
        != precipdD.shape[0]
    ):
        raise ValueError(
            f"Expected `time`, `temp`, `prec`, `precipd18O`, and `precipdD` arrays to have the same size, got {time.shape}, {temp.shape}, {prec.shape}, {precipd18O.shape}, and {precipdD.shape}"
        )
    # =======================================================================================
    # STEP 0: preparation
    # =======================================================================================

    # domaine to use for surface snow or density profil calculation
    if dom == "Ant":
        # param_snowtemperature = snow_pack.default_param_snowtemperature_antarctica()
        param_logaccu = snow_pack.default_param_logaccu_antarctica()
        param_surfacedensity = snow_pack.default_param_surfacedensity_antarctica()

    elif dom == "Green":
        # param_snowtemperature = snow_pack.default_param_snowtemperature_greenland()
        param_logaccu = snow_pack.default_param_logaccu_greenland()
        param_surfacedensity = snow_pack.default_param_surfacedensity_greenland()

    if rho_surface is None:
        rho_surface = [
            snow_pack.init_surfacedensity(np.mean(temp) - 273.15, param_surfacedensity)
        ]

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

    # =======================================================================================
    # STEP 1 ACCUMULATION in mass
    # reverse time axis for computing cumsum of depth from present
    # =======================================================================================

    if len(rho_surface) > 1:
        depth_raw = (
            np.cumsum(np.flip(prec * (rho_surface / np.mean(rho_surface)))) / 997
        )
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

    d18O_interp = scipy.interpolate.interp1d(
        depth_raw[mask_prec],
        d18O_raw[mask_prec],
        kind="next",
        bounds_error=False,
        fill_value="nan",
    )(depthwe)
    dD_interp = scipy.interpolate.interp1d(
        depth_raw[mask_prec],
        dD_raw[mask_prec],
        kind="next",
        bounds_error=False,
        fill_value="nan",
    )(depthwe)
    time_interp = scipy.interpolate.interp1d(
        depth_raw[mask_prec],
        time_raw[mask_prec],
        kind="next",
        bounds_error=False,
        fill_value="nan",
    )(depthwe)

    # delete useless variables
    del d18O_raw
    del dD_raw
    del depth_raw
    del mask_prec
    del prec
    del temp

    # =======================================================================================
    # STEP 3 (POST DEPOSITION)
    # =======================================================================================

    if noise_level > 0:
        d18O_interp = physics.stratigraphic_noise(
            d18O_interp, noise_scale, noise_level, rho_surface, depthwe
        )

    # =======================================================================================
    # STEP 4 densification (+"interpolation" to even snow depth)
    # =======================================================================================

    if rho_profil == None:
        if rho_profil_model == "HL":
            depth_snow, rhod = physics.DensityHL_we(
                depthwe, rho_surface, temp_mean, accu
            )  # depth snow is just the mapping from we to snow,  not equidistant yet
        elif rho_profil_model == "Snowpack":
            snowpack_init = snow_pack.init_logaccu(temp_mean, param_logaccu)

            depth_snow, rhod = physics.Density_from_Snowpack(
                depthwe, temp_mean - 273.15, snowpack_init, rho_surface
            )

        depth_bins = np.arange(
            0, np.nanmax(depth_snow) + res, res
        )  # now we are in 1mm resolution in SNOW
        # depth_even = depth_bins

        # we now regroup the array according to snow depth in an even grid
        # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass

        d18O_even = scipy.stats.binned_statistic(
            depth_snow, d18O_interp, bins=depth_bins
        )[0]
        dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[
            0
        ]
        time_even = scipy.stats.binned_statistic(
            depth_snow, time_interp, bins=depth_bins
        )[0]
        rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]

        depth_even = depth_bins[
            :-1
        ]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    else:  # we apply a polynomial model of densification
        depth_snow, rhod = physics.Density_from_rho_poly(depthwe, rho_profil)

        depth_bins = np.arange(
            0, np.nanmax(depth_snow) + res, res
        )  # now we are in 1mm resolution in SNOW

        d18O_even = scipy.stats.binned_statistic(
            depth_snow, d18O_interp, bins=depth_bins
        )[0]
        dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[
            0
        ]
        time_even = scipy.stats.binned_statistic(
            depth_snow, time_interp, bins=depth_bins
        )[0]
        rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]

        depth_even = depth_bins[
            :-1
        ]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    # =======================================================================================
    # STEP 5 diffusion
    # =======================================================================================

    sp = np.mean(sp)
    sigma18, sigmaD = physics.Diffusionlength_1D(
        depth_even, rho_even, temp_mean, sp, accu
    )

    del sp
    del temp_mean
    del depth_bins
    del depth_snow
    del rhod

    # ===================================================================================================================================

    d18O_diff = physics.Diffuse_record_1D(
        d18O_even, sigma18 / 100, res
    )  # sigma/100 because sigma is in centimeters
    dD_diff = physics.Diffuse_record_1D(dD_even, sigmaD / 100, res)

    # ===================================================================================================================================
    # Fill output arrays:

    depth_even = depth_comput

    d18O_diff_nan = np.empty(depth_even.shape)
    d18O_diff_nan[:] = np.nan
    d18O_diff_nan[: len(d18O_diff)] = d18O_diff
    d18O_diff = d18O_diff_nan

    d18O_even_nan = np.empty(depth_even.shape)
    d18O_even_nan[:] = np.nan
    d18O_even_nan[: len(d18O_even)] = d18O_even
    d18O_even = d18O_even_nan

    dD_diff_nan = np.empty(depth_even.shape)
    dD_diff_nan[:] = np.nan
    dD_diff_nan[: len(dD_diff)] = dD_diff
    dD_diff = dD_diff_nan

    dD_even_nan = np.empty(depth_even.shape)
    dD_even_nan[:] = np.nan
    dD_even_nan[: len(dD_even)] = dD_even
    dD_even = dD_even_nan

    time_even_nan = np.empty(depth_even.shape)
    time_even_nan[:] = np.nan
    time_even_nan[: len(time_even)] = time_even
    time_even = time_even_nan

    rho_even_nan = np.empty(depth_even.shape)
    rho_even_nan[:] = np.nan
    rho_even_nan[: len(rho_even)] = rho_even
    rho_even = rho_even_nan

    sigma18_nan = np.empty(depth_even.shape)
    sigma18_nan[:] = np.nan
    sigma18_nan[: len(sigma18)] = sigma18
    sigma18 = sigma18_nan

    sigmaD_nan = np.empty(depth_even.shape)
    sigmaD_nan[:] = np.nan
    sigmaD_nan[: len(sigmaD)] = sigmaD
    sigmaD = sigmaD_nan

    # ===================================================================================================================================

    return (
        depth_even,
        time_even,
        d18O_even,
        d18O_diff,
        dD_even,
        dD_diff,
        rho_even,
        sigma18,
        sigmaD,
    )


def resample_ice_cores(depth, time, d18O_diff, resolution=0.005, depth_max=10):
    depth_out = np.arange(resolution, depth_max, resolution)

    time_resampled = scipy.stats.binned_statistic(depth, time, bins=depth_out)[0]
    d18O_diff_resampled = scipy.stats.binned_statistic(
        depth, d18O_diff, bins=depth_out
    )[0]
    return time_resampled, d18O_diff_resampled
