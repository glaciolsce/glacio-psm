import numpy as np
import scipy.interpolate
import scipy.stats
import pandas as pd

import glacio_psm.utils.utils as utils
import glacio_psm.init_snowpack as snow_pack
import glacio_psm.diffusion_lengths as dl
import glacio_psm.modules as mod
import glacio_psm.surface_module as surfmod
from glacio_psm.temperature import get_tanalytic,make_tanalytic_fast

from glacio_psm.diffuse_record import Diffuse_record_1D_noloop as Diffuse_record_1D

import xarray as xr

#TODO: default value pour sp et depth_comput
def Virtual_Firn_Core_generator_1D(time,
                                   surf_temp,
                                   precip_amount,
                                   precipd18O = None,
                                   precipdD = None,
                                   sp=650,
                                   rho_surface = None,
                                   noise_level= 0,
                                   noise_scale_m = 0,
                                   mixing_scale_m = 0,
                                   rho_profil = False,
                                   rho_profil_model = 'HL',
                                   thinning_profil = None,
                                   domaine  = 'Ant',
                                   diffusion=False,
                                   evap_flux = None,
                                   metamorphism=None,
                                   sublimation = None,
                                   save_surface = False,
                                   firn_temperature_profile = 'analytic',
                                   Tamplitude_daily = 7.5,
                                   res = None, # why call it "res_output" if its the working res?
                                   depth_output = None,
                                   output_format = 'vfc',
                                   ):

    #TODO: fichier parametrisation
    ## todo remove '#' param sections, here just for presentation purposes
    
    """
    # model input
    VFC (Virtual Firn Core) calculation from model outputs and VFC parameters. The VFC generation is decomposed into differents STEPs for each
    physical processe. Most of STEPs call then functions grouped in "modules" where physical processes are modeled.
    :param time: 1D ndarray: timestamp: seconds since 1970-01-01
    :param surf_temp: 1D ndarray: surface air temperature (in K)
    :param precip_amount: 1D ndarray: precipiation amount in kg.m-2.day-1
    :param precipd18O: 1D ndarray: d18O of precipitation (per mil)
    :param precipdD: 1D ndarray: dD of precipitation (per mil)
    :param sp: scalar: mean surface pressure (hPa)
    :param rho_surface: 1D ndarray: time series of snow density at the surface (kg. m-3)
    # archival parameters
    :param noise_level: scalar float: the relative amount of noise compared to the input signal (0 % to 100 % here [0,1])
    :param noise_scale_m: scalar float: the length at which the noise impacts the signal (in m, from 1e-2 to 1e-1 m of snow)
    :param mixing_scale_m: scalar: width of the mixing surface layer (in m)
    :param rho_profil: False, None or polynomial (False => no densification | None => densification from model (see rho_profil_model) | polynomilal representation of density vs. depth [X^n , ..., X^0]
    :param rho_profil_model: string: 'HL' (Heron-Langway) or 'SP' (SNOWPACK)
    :param domaine : string: 'Ant' or 'Green' : Antarctica or Greenland domaine used to compute surface density or/and density profil using SNOWPACK
    :param thinning_profil: [None, True, files] panda dataframe containing 3 columns: depth(m), thinning(1 - 0), temperature (°C)
    :param diffusion: False, 'mean' or 'seasonal'. Determines how to compute diffusivity from the Johnsen model: if false, diffusion is disabled, if 'mean' mean temperature is used, if 'seasonal' seasonal temperature cycle is used.
    # surface flux parameters
    :param evap_flux: 1D ndarray: evaporation flux in kg.m-2.day-1. NB: if evap_flux = None, sublimation is disabled
    :param metamorphism: string: None, 'timeloop' or 'mockup' :determines how to apply metamorphism: None (no meta), 'timeloop' (apply meta in the timeloop), 'mockup' (replaces metamorphism with a 3cm smoothing).
    :param sublimation: string: None, 'timeloop','onestep': determines how to apply sublimation,
    either in the timeloop ('timeloop') or in one step ('onestep').
    :param save_surface: bool : whether or not to store upper surface of the vfc at each time step.
    Off by default since surface array (len(time) x 1m) can take a huge amount of space on longer runs.
    output_format should be set to 'full' and save_surface True to output the surface timeseries.
    :param firn_temperature_profile: string: 'analytic' or 'numeric' : which temperature profile to use for metamorphism. Default is "analytic". If "numeric", temperature profile updated at each time step with numerical scheme, approx. 3 times slower. Dont use numeric with hourly output, it will be too slow.
    :param Tamplitude_daily: float. Amplitude of the daily cycle for the sublimation and metamorphism processes. Only used if dt = 24*3600 s (daily). 
    # computation grid parameters
    :param res: scalar: working resolution for ice core computations
    # output parameters
    :param depth_output: 1D ndarray: depth array with the final resolution of the core (in meter)
    :param output_format: string: 'vfc' or 'full' : what variables should be returned. If 'vfc' only returns depth, rho and isotopic profiles, if 'full' returns also diffusion lengths, and surface snow time series
    """
    # =======================================================================================
    #STEP 0: preparation | initialisation
    # =======================================================================================

    # just require all the inputs to be in meter -> less confusion
    # Ajust unity: ALL is in meter
    #noise_scale_m = noise_scale / 100 # passage en m
    #mixing_scale_m = mixing_scale_m /100 # passage en m

    #Parametrisation for surface snow density AND/OR density profil using SNOWPACK
    if domaine == 'Ant':
        # param_snowtemperature = snow_pack.default_param_snowtemperature_antarctica()
        param_logaccu = snow_pack.default_param_logaccu_antarctica()
        param_surfacedensity = snow_pack.default_param_surfacedensity_antarctica()
    
    elif domaine == 'Green':
        # param_snowtemperature = snow_pack.default_param_snowtemperature_greenland()
        param_logaccu = snow_pack.default_param_logaccu_greenland()
        param_surfacedensity = snow_pack.default_param_surfacedensity_greenland()
    
    if rho_surface is None:
        rho_surface = [snow_pack.init_surfacedensity(np.nanmean(surf_temp)-273.15,
                                      param_surfacedensity)]

    if metamorphism not in [None,'timeloop','mockup']:
        raise ValueError("metamorphism invalid. valid inputs are None, 'timeloop','mockup'. ")

    if sublimation not in [None,'timeloop','onestep']:
        raise ValueError("Isotope invalid. valid inputs are None, 'timeloop','mockup'. ")
        
    # Threshold to prevent negative or too small precipitation
    precip_threshold = 1e-10
    mask_precip = precip_amount >= precip_threshold
    precip_amount = np.where(mask_precip, precip_amount, 0)

    # mean annual accumulation in mm w.e. yr-1 = kg m-2 yr-1)
    mean_accu = np.sum(precip_amount) / ((time[-1] - time[0]) / (365.25 * 24 * 3600))


    # If sublimation => mean_accumulation change
    if evap_flux is not None:
        subl = np.sum(evap_flux)/ ((time[-1] - time[0]) / (365.25 * 24 * 3600))
        mean_accu = mean_accu-subl
        if sublimation is None:
            sublimation = 'timeloop'
            print('Warning: sublimation changed to timeloop after evap_flux was given.')
    
    print('accu: ',mean_accu)

    surf_temp_mean = np.nanmean(surf_temp)

    if precipd18O is None:
       precipd18O = np.where(mask_precip, surf_temp-273.15, np.nan)*0.49 -30.79 #0.46 ‰ ◦C−1
    
    if precipdD is None:
       precipdD = (8-0.78)*precipd18O-28

    if res is None and depth_output is None:
        #print('no resolution specified, fall back to 1mm')
        res = 1e-3
        
    elif depth_output is not None:
        # for now depth_output is assumed to be an equidistant array
        res = np.diff(depth_output)[0] # la même chose mais plus facile à lire
    else:
        #if only res is specified, vfc calculated at resolution res
        # depth is the natural depth of the vfc
        # if both res and depth_output are specified, res is ignored
        # the VFC is computed at resolution of depth_output (assumed equidistant)
        pass

    # ===========================
    # Analytic temperature profile
    # ===========================
    # to be used both in diffusion (seasonal temp profile) and metamorphism
    # -> calculated outside of the loop
    
    dt = np.diff(time)[0]

    #TODO: Calonne et al., 2014 thermal diffusivity of snow
    if diffusion == 'seasonal' or metamorphism == 'timeloop':
        Dtherm = 20 / 3600 / 24 / 365.25  # 20m2/year thermal diffusivity of snow in seconds
        Tanalytic = get_tanalytic(surf_temp, dt, Dtherm) #dt  en sec.
    else:
        Dtherm = None
        Tanalytic = None

    if metamorphism=='timeloop':
        Tanalyticfast = make_tanalytic_fast(Tanalytic, dt) #dt  en sec.
    else:
        Tanalyticfast = Tanalytic


    # =======================================================================================
    # STEP 1 ACCUMULATION in mass
    # reverse time axis for computing cumsum of depth from present
    # =======================================================================================

    if len(rho_surface) > 1:
        depth_raw_snow_uncompacted = np.cumsum(np.flip(precip_amount/rho_surface)) # kg/m2 * (m3/kg) = m ,in units of meter of snow uncompacted
        rho_raw = np.flip(rho_surface)
    
    elif len(rho_surface) == 1:
        depth_raw_snow_uncompacted = np.cumsum(np.flip(precip_amount/rho_surface[0]))
        rho_raw = np.full(len(precip_amount),rho_surface[0])
        
    # flip arrays to go from 'past to present' timeseries to 'surface to bottom' ice core
    time_raw = np.flip(time)
    d18O_raw = np.flip(precipd18O)
    dD_raw = np.flip(precipdD)

    depth_snow_uncompacted = np.arange(0,np.nanmax(depth_raw_snow_uncompacted), res)

    # =======================================================================================
    # STEP 2 INTERPOLATION (mass conservation)
    # =======================================================================================
    
    mask_prec = ~np.isnan(d18O_raw)

    osp = 1e-5 # oversampling at 0.1mm is good for DC (low accu)
    depthhires = np.arange(0, max(depth_snow_uncompacted), osp)
    
    # depthbins = np.concatenate([depth,np.array([np.infty])])
    depthbins = depth_snow_uncompacted
    
    d18O_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], d18O_raw[mask_prec], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    d18O = scipy.stats.binned_statistic(depthhires, d18O_hires, bins=depthbins)[0]
    
    dD_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], dD_raw[mask_prec], kind='next', bounds_error=False,
                                          fill_value='extrapolate')(depthhires)
    dD = scipy.stats.binned_statistic(depthhires, dD_hires, bins=depthbins)[0]
    
    depositiontime_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], time_raw[mask_prec], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    depositiontime = scipy.stats.binned_statistic(depthhires, depositiontime_hires, bins=depthbins)[0]
    
    rho_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], rho_raw[mask_prec], kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    rho = scipy.stats.binned_statistic(depthhires, rho_hires, bins=depthbins)[0]
    
    depth = depthbins[:-1]
    # now depth_interp is an _equidistant_ depth in _uncompacted snow_ at resolution @res_output
    
    # cleaning
    mask_nan = ~np.isnan(d18O)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    depositiontime = depositiontime[mask_nan]
    depth = depth[mask_nan]
    rho = rho[mask_nan]

    # =======================================================================================
    # STEP 3.1 POST DEPOSITION: mixing layer
    # =======================================================================================
    
    if mixing_scale_m > 0:
        mixing_scale = int(mixing_scale_m / res)  # convert mixing scale to unitless
    
        d18O = utils.moving_average_nan(d18O, mixing_scale)
        dD = utils.moving_average_nan(dD, mixing_scale)

    #=======================================================================================
    # STEP 3.2 POST DEPOSITION: stratigraphic noise
    #stratigraphic noise is a surface process should be applied on uncompacted profile
    # =======================================================================================
    
    if noise_level > 0:
        d18O = mod.stratigraphic_noise(d18O, noise_scale_m, noise_level, res)
        #should also apply to dD?
        # -> shouldnt we also couple it (because we are mixing snow grains with d18O and dD moving together)
        # if we couple it-> no stratigraphic noise for d-excess (?)
        dD = mod.stratigraphic_noise(dD, noise_scale_m, noise_level, res)

    # =======================================================================================
    # STEP 3.3 POST DEPOSITION: sublimation and metamorphism
    # =======================================================================================
    
    progressbar = (output_format == 'full')# if output is full, show progress bar
    
    d18O, dD, rho,surf_depth,d18O_array,dD_array,rho_array = surfmod.sublimation_metamorphism(d18O, 
                                                            dD, rho, depth, 
                                                            time, 
                                                            surf_temp,
                                                            depth_raw_snow_uncompacted, 
                                                            evap_flux, 
                                                            metamorphism,
                                                            sublimation,
                                                            Tanalytic,
                                                            Tanalyticfast,
                                                            Dtherm,
                                                            firn_temperature_profile,
                                                            Tamplitude_daily,
                                                            save_surface = save_surface,
                                                            progressbar = progressbar)

    # =======================================================================================
    # STEP 4 densification
    # =======================================================================================


    # NOW WE WILL HOMOGENIZE THE INITIAL INPUT IN DENSITY
    # AND TAKE INTO ACCOUNT THE VARIATIONS DUE TO SUBLIMATION AND METAMORPHISM
    # AND JUST COMPACT EVERYTHING ACCORDING TO A DENSIFICATION MODEL (Poly, HL,...)
    # in future work, a densification model with varying surface conditions could be implemented :+1:

    rho_surf_mean = np.nanmean(rho)
    depthwe = np.cumsum(np.full(len(rho), res) * rho) / 997.

    if rho_profil is not False:
        depositiontime, depth, d18O, dD, rho = mod.densification(depositiontime,
                                                       depthwe,
                                                       d18O,
                                                       dD,
                                                       rho,
                                                       rho_profil,
                                                       rho_surf_mean,
                                                       rho_profil_model,
                                                       surf_temp_mean,
                                                       mean_accu,
                                                       param_logaccu,
                                                       res)
    
    # =======================================================================================
    # STEP 5 thinning
    # =======================================================================================

    if thinning_profil is None:
        # # Thinning is None => Thinning = 1 => No thinning
        # thinning_profil = pd.DataFrame({
        #     "depth": depth,
        #     "thinning": np.ones(len(depth)),
        #     "temperature": np.zeros(len(depth))
        # })
        thinning = np.ones(len(depth))
        borehole_temperature = np.full(np.shape(thinning),surf_temp_mean)

    else:

        depositiontime, depth, d18O, dD, rho, thinning, borehole_temperature = mod.thinning(depositiontime,
                                                                                  depth,
                                                                                  d18O,
                                                                                  dD,
                                                                                  rho,
                                                                                  thinning_profil,
                                                                                  surf_temp_mean)


    
    # =======================================================================================
    # STEP 5 diffusion
    # =======================================================================================

    if diffusion:

        #diffusion length:
        sigma18, sigmaD, sigma18_firn, sigmaD_firn, sigma_ice = mod.diffusion_length(depth,
                                                   depositiontime,
                                                   rho,
                                                   time,
                                                   surf_temp,
                                                   mean_accu,
                                                   sp,
                                                   thinning,
                                                   borehole_temperature,
                                                   Tanalytic,
                                                   diffusion)

        d18O = Diffuse_record_1D(d18O,sigma18/res)
        
        dD = Diffuse_record_1D(dD,sigmaD/res)
    else:
        sigma18,sigmaD, sigma18_firn,sigmaD_firn,sigma_ice = [np.full(len(d18O),np.nan)]*5
    
    # ===================================================================================================================================
        
    # Fill output arrays:
    # So far we have only used the resolution of depth_comput to determine the working resolution of our routines
    # now we also use the maximum length of depth_comput
    # if depth_comput is longer than the full depth (depth_even) then we fill the difference with nan
    # if it is shorter we just have to truncate it
    
    if depth_output is not None:
        
        # force the output to have the same length as depth_comput
        # if len(depth_comput)<len(depth_even), cut even arrays and add nothing
        # if len(depth_comput)>=len(depth_comput), add  
        
        cut,add = min(len(depth_output),len(depth)),max(0,len(depth_output)-len(depth))
        depth = depth_output
        
        d18O = np.concatenate([d18O[:cut],[np.nan]*add])
        dD = np.concatenate([dD[:cut],[np.nan]*add])
        depositiontime = np.concatenate([depositiontime[:cut],[np.nan]*add])
        rho = np.concatenate([rho[:cut],[np.nan]*add])
        sigma18 = np.concatenate([sigma18[:cut],[np.nan]*add])
        sigmaD = np.concatenate([sigmaD[:cut],[np.nan]*add])
    
    else:
        pass
    
    # ===================================================================================================================================

    if output_format == 'full':
        return depth, depositiontime, d18O, dD, sigma18,sigmaD, sigma18_firn,sigmaD_firn,sigma_ice,rho,precip_amount,precipd18O,precipdD,surf_depth,d18O_array,dD_array,rho_array
    elif output_format == 'vfc':
        return depth, depositiontime, d18O, dD, rho
        

def VFC_wrapper(time,surf_temp,
                   precip_amount,
                   precipd18O = None,
                   precipdD = None,
                   sp=650,
                   rho_surface = None,
                   noise_level= 0,
                   noise_scale_m = 0,
                   mixing_scale_m = 0,
                   rho_profil = False,
                   rho_profil_model = 'HL',
                   thinning_profil = None,
                   domaine  = 'Ant',
                   diffusion=False,
                   evap_flux = None,
                   metamorphism=None,
                   surface = True,
                   sublimation = 'timeloop',
                   firn_temperature_profile = 'analytic',
                   Tamplitude_daily = 7.5,
                   res = None, # why call it "res_output" if its the working res?
                   depth_output = None,
                   ):

    # a wrapper function that takes Virtual_Firn_Core_generator_1D and packs the output and input inside a xarray

    if type(time[0]) == np.datetime64:
        time_in  = time.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.
    elif type(time[0]) == np.int64:
        time_in = time # and time is assumed to be given in seconds
        
    # run virtual firn core generator with full output
    output = Virtual_Firn_Core_generator_1D(time,
                                   surf_temp,
                                   precip_amount,
                                   precipd18O = precipd18O,
                                   precipdD = precipdD,
                                   sp=650,
                                   rho_surface = rho_surface,
                                   noise_level= noise_level,
                                   noise_scale_m = noise_scale_m,
                                   mixing_scale_m = mixing_scale_m,
                                   rho_profil = rho_profil,
                                   rho_profil_model = rho_profil_model,
                                   thinning_profil = thinning_profil,
                                   domaine  = domaine,
                                   diffusion = diffusion,
                                   evap_flux = evap_flux,
                                   metamorphism = metamorphism,
                                   sublimation = sublimation,
                                   save_surface = surface,
                                   firn_temperature_profile = firn_temperature_profile,
                                   Tamplitude_daily = Tamplitude_daily,
                                   res = res, # why call it "res_output" if its the working res?
                                   depth_output = depth_output,
                                   output_format = 'full',
                                   )

    #unpack output
    depth, depositiontime, d18O, dD, sigma18, sigmaD, sigma18_firn,sigmaD_firn,sigma_ice, rho, precip_amount,precipd18O,precipdD,surf_depth,d18O_array,dD_array,rho_array = output

    if surface:
        ds = xr.Dataset(
        data_vars=dict(
            #precipinput
            precip = (["time"],precip_amount),
            precipd18O = (["time"], precipd18O),
            precipdexc = (["time"], precipdD-8*precipd18O),
            #surfacepart
            surfd18O = (["time","surfdepth"],d18O_array),
            surfdexc =(["time","surfdepth"],dD_array-8*d18O_array ),
            surfrho = (["time","surfdepth"],rho_array),
            #firncorepart
            rho = (["depth"],rho),
            d18O = (["depth"],d18O),
            dexc = (["depth"],dD-8*d18O),
            sigma18 = (["depth"],sigma18*100),
            sigmaD = (["depth"],sigmaD*100),
            sigma18_firn = (["depth"],sigma18_firn*100),
            sigmaD_firn = (["depth"],sigmaD_firn*100),
            sigmaice = (["depth"],sigma_ice*100),
            deposition_time = (["depth"],depositiontime) # in seconds since 1-1-1970
        ),
        coords=dict(
            time = time,
            depth = depth,
            surfdepth = surf_depth,
        ),
        )
    else:
        ds = xr.Dataset(
        data_vars=dict(
            #precipinput
            precip = (["time"],precip_amount),
            precipd18O = (["time"], precipd18O),
            precipdexc = (["time"], precipdD-8*precipd18O),
            #firncorepart
            rho = (["depth"],rho),
            d18O = (["depth"],d18O),
            dexc = (["depth"],dD-8*d18O),
            sigma18 = (["depth"],sigma18*100),
            sigmaD = (["depth"],sigmaD*100),
            sigma18_firn = (["depth"],sigma18_firn*100),
            sigmaD_firn = (["depth"],sigmaD_firn*100),
            sigmaice = (["depth"],sigma_ice*100),
            deposition_time = (["depth"],depositiontime) # in seconds since 1-1-1970
        ),
        coords=dict(
            time = time,
            depth = depth,
        ),
        )

    return ds

#
# def Virtual_Firn_Core_generator_1D_meta_simu(time, temp, prec, precipd18O, precipdD, noise_level, noise_scale, depth_comput,
#                                    sp=650, d18_from_temp=False, rho_profil = None, rho_surface = None, thinning_profil = None, mixing_scale_m = 0, evap=None, metamorphism = False):
#     # TODO: fichier parametrisation
#     """
#     VFC (Virtual Firn Core) calculation from model outputs and VFC parameters. The VFC generation is decomposed into differents STEPs for each
#     physical processe. Most of STEPs call then functions grouped in "snow_physics" where physical processes are modeled.
#     :param time: 1D ndarray: timestamp: seconds since 1970-01-01
#     :param temp: 1D ndarray: temperature in Kelvins
#     :param prec: 1D ndarray: precipiation amount in kg.m-2
#     :param precipd18O: 1D ndarray: d18O of precipitation
#     :param precipdD: 1D ndarray: dD of precipitation
#     :param sp: 1D ndarray: surface pressure in hPa
#     :param rho_profil: polynomial representation of density vs. depth [X^n , ..., X^0]
#     :param rho_surface: list : single density of surface snow constant OR same size as time IF 'None' => use of init_snowpack.py to determine
#     :param noise_level: scalar float: the relative amount of noise compared to the input signal (0 % to 100 % here [0,1])
#     :param noise_scale: scalar float: the length at which the noise impacts the signal (from 1 to 10 cm of snow)
#     :param depth_comput: 1D ndarray : reglar grid on which the firncore is computed in meters of snow
#     :param thining_profil: panda dataframe containing 3 columns: depth(m), thinning(1 - 0), temperature (°C)
#     :param mixing_scale_m: TODO
#     :return: 1D arrays correspind to:
#     depth_even
#     time_even
#     d18O_even
#     d18O_diff
#     dD_even
#     dD_diff
#     rho_even
#     sigma18
#     sigmaD
#     """
#
#     # =======================================================================================
#     # STEP 0: preparation | initialisation
#     # =======================================================================================
#
#     if thinning_profil is None:
#         # thinning = 1 => pas de thinning
#         thinning_profil = pd.DataFrame({
#             "depth": depth_comput,
#             "thinning": np.ones(len(depth_comput)),
#             "temperature": np.zeros(len(depth_comput))
#         })
#
#     # rho_profil = None
#     rho_profil_model = 'HL'
#     dom = 'Ant'
#
#     # verifier les unites
#     noise_scale = noise_scale / 100  # passage en m
#     mixing_scale_m = mixing_scale_m / 100  # passage en m
#
#     # domaine to use for surface snow or density profil calculation
#     if dom == 'Ant':
#         # param_snowtemperature = snow_pack.default_param_snowtemperature_antarctica()
#         param_logaccu = snow_pack.default_param_logaccu_antarctica()
#         param_surfacedensity = snow_pack.default_param_surfacedensity_antarctica()
#
#     elif dom == 'Green':
#         # param_snowtemperature = snow_pack.default_param_snowtemperature_greenland()
#         param_logaccu = snow_pack.default_param_logaccu_greenland()
#         param_surfacedensity = snow_pack.default_param_surfacedensity_greenland()
#
#     if rho_surface is None:
#         # rho_surface = [snow_pack.init_surfacedensity(np.nanmean(temp)-273.15,
#         #                               param_surfacedensity)]
#         rho_surface = [350.]
#
#     # accu : mean annual accumulation in mm w.e. yr-1 = kg m-2 yr-1)
#     accu = np.sum(prec) / ((time[-1] - time[0]) / (365.25 * 24 * 3600))
#
#     if evap is not None:
#         subl = np.sum(evap) / ((time[-1] - time[0]) / (365.25 * 24 * 3600))
#         accu = accu - subl
#
#     print('accu=', accu)
#
#     dt = np.diff(time)[0]
#
#     # Negative precipitation cannot be taken into account
#     # set prec_snow_threshold (in m day-1 snow equivalent)
#
#     prec_threshold = 1e-10
#     mask_prec = prec >= prec_threshold
#     precip_amount = np.where(mask_prec, prec, 0)
#
#     temp_mean = np.nanmean(temp)
#
#     if d18_from_temp:
#         precipd18O = np.where(mask_prec, temp - 273.15, np.nan) * 0.49 - 30.79  # 0.46 ‰ ◦C−1
#
#     # =======================================================================================
#     # STEP 1 ACCUMULATION in mass
#     # reverse time axis for computing cumsum of depth from present
#     # =======================================================================================
#
#     if len(rho_surface) > 1:
#         # depth_raw = np.cumsum(np.flip(prec*(rho_surface/np.mean(rho_surface)))) / 997
#         depth_raw_snow_uncompacted = np.cumsum(
#             np.flip(precip_amount / rho_surface))  # kg/m2 * (m3/kg) = m ,in units of meter of snow uncompacted
#         rho_raw = np.flip(rho_surface)
#
#     elif len(rho_surface) == 1:
#         # depth_raw = np.cumsum(np.flip(prec)) / 997  # converted to m of we equivalent
#         depth_raw_snow_uncompacted = np.cumsum(np.flip(precip_amount / rho_surface[0]))
#         rho_raw = np.full(len(precip_amount), rho_surface[0])
#
#     # flip arrays to go from 'past to present' timeseries to 'surface to bottom' ice core
#     time_raw = np.flip(time)
#     d18O_raw = np.flip(precipd18O)
#     dD_raw = np.flip(precipdD)
#     # res is the final working resolution
#     # while we are dealing with uncompacted snow, we should use the same resolution
#     # (even though this will be finer than the final resolution especially for the bottom layers)
#
#     # res = depth_comput[1]
#     res = np.diff(depth_comput)[0]  # la même chose mais plus facile à lire
#
#     # rho_surface = np.mean(rho_surface)
#     # depthwe = depth_comput * rho_surface / 997
#     depth_snow_uncompacted = np.arange(0, np.nanmax(depth_raw_snow_uncompacted), res)
#
#     # reswe = depthwe[1] # we don't need water equivalent resolution anymore
#
#     # =======================================================================================
#     # STEP 2 INTERPOLATION (mass conservation)
#     # =======================================================================================
#
#     mask_prec = ~np.isnan(d18O_raw)
#
#     depthhires = np.arange(0, max(depth_snow_uncompacted), res / 10)
#
#     # depthbins = np.concatenate([depth,np.array([np.infty])])
#     depthbins = depth_snow_uncompacted
#
#     d18O_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], d18O_raw[mask_prec], kind='next',
#                                             bounds_error=False,
#                                             fill_value='extrapolate')(depthhires)
#     d18O_interp = scipy.stats.binned_statistic(depthhires, d18O_hires, bins=depthbins)[0]
#
#     dD_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], dD_raw[mask_prec], kind='next',
#                                           bounds_error=False,
#                                           fill_value='extrapolate')(depthhires)
#     dD_interp = scipy.stats.binned_statistic(depthhires, dD_hires, bins=depthbins)[0]
#
#     time_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], time_raw[mask_prec], kind='next',
#                                             bounds_error=False,
#                                             fill_value='extrapolate')(depthhires)
#     time_interp = scipy.stats.binned_statistic(depthhires, time_hires, bins=depthbins)[0]
#
#     rho_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted[mask_prec], rho_raw[mask_prec], kind='next',
#                                            bounds_error=False,
#                                            fill_value='extrapolate')(depthhires)
#     rho_interp = scipy.stats.binned_statistic(depthhires, rho_hires, bins=depthbins)[0]
#
#     depth_interp = depthbins[:-1]
#     # now depth_interp is an _equidistant_ depth in _uncompacted snow_ at resolution @res
#
#     # cleaning
#     mask_nan = ~np.isnan(d18O_interp)
#     d18O_interp = d18O_interp[mask_nan]
#     dD_interp = dD_interp[mask_nan]
#     time_interp = time_interp[mask_nan]
#     depth_interp = depth_interp[mask_nan]
#     rho_interp = rho_interp[mask_nan]
#
#     # delete useless variables
#     # del d18O_raw
#     # del dD_raw
#     # del rho_raw
#     # del mask_prec
#     # del prec
#
#     # =======================================================================================
#     # STEP 3.1 POST DEPOSITION: mixing layer
#     # =======================================================================================
#     # nouveaux param : longueur caractéristique
#
#     if mixing_scale_m > 0:
#         mixing_scale = int(mixing_scale_m / res)  # convert mixing scale to
#
#         d18O_interp = utils.moving_average_nan(d18O_interp, mixing_scale)
#         dD_interp = utils.moving_average_nan(dD_interp, mixing_scale)
#
#     # =======================================================================================
#     # STEP 3.2a POST DEPOSITION: sublimation
#     # =======================================================================================
#     # nouveaux param: evap | d18_vap (option)
#
#     # we go through the timeloop in isotopic ratios
#     R18O_interp = isotopes.delta_to_R(d18O_interp, '18O')
#     RD_interp = isotopes.delta_to_R(dD_interp, 'D')
#
#     # get position of depth of day i in the equidistant array
#     # notice the inversion here again because we are running forward in time and depth_raw was flipped
#     # (everything would be more natural in reversed "elevation" scale, maybe..
#     surfind = np.digitize(depth_raw_snow_uncompacted[::-1], depth_interp)
#
#     ##!!! the meat
#
#     minind = np.argmax(
#         surfind < len(depth_interp))  # before this index, nothing as build up, we would manipulate empty arrays
#
#     # TODO: Calonne et al., 2014 thermal diffusivity of snow
#     D = 7.5 / 3600 / 24 / 365.25  # 7.5m2/year thermal diffusivity IN SNOW DEPTH EQUIVALENT in seconds
#     Tanalytic, Tanalytic_and_surface = physics.get_tanalytic(temp, dt, D)  # dt  en sec.
#     # phi0 = 0 no need for phasing here
#
#     meta_window = 2.  # start with 30 centimeters
#     meta_depth_array = np.arange(0, meta_window, res)
#     meta_depth_e = int(np.ceil(meta_window / res))
#
#     # sublimation depth
#
#     subl_depth = 4e-2  # 5 centimeters
#     subl_window = 5 * subl_depth
#
#     subl_depth_array = np.arange(0, subl_window, res)
#     weight = physics.sublimation_profile(subl_depth_array, subl_depth, sublprofile='exponential')
#     subl_depth_e = int(np.ceil(subl_window / res))
#
#     ## TIMELOOP
#     for i in range(minind, len(time)):
#         # for i in tqdm(range(minind,100000)):
#
#         surfindi = surfind[i]
#
#         ### !!! SUBLIMATION ZONE !!!
#         if evap is not None:
#             sublsli = slice(surfindi, surfindi + subl_depth_e)
#
#             R18Oi = R18O_interp[sublsli]
#             RDi = RD_interp[sublsli]
#             rhoi = rho_interp[sublsli]
#
#             TEi = evap[i] * weight
#             TEi = TEi[:len(rhoi)]  # truncate TEi for the bottom part
#
#             rhoi, R18Oi, RDi = physics.sublimation_step(rhoi, R18Oi, RDi, temp[i], TEi, res, R18Ovap=None, RDvap=None,
#                                                         ndiff=0.4,
#                                                         alphamodel='Maj',
#                                                         h=0.8)
#
#             R18O_interp[sublsli] = R18Oi
#
#             RD_interp[sublsli] = RDi
#
#             rho_interp[sublsli] = rhoi
#
#         ### !!! METAMORPHISM ZONE !!!
#         # TODO: what input for metamorphism ? hourly data not realistic. daily amplitude of temperature cycle ?
#         # if metamorphism == True:
#         #
#         #     metasli = slice(surfindi, surfindi + meta_depth_e)
#         #     R18Oi = R18O_interp[metasli]
#         #     RDi = RD_interp[metasli]
#         #     rhoi = rho_interp[metasli]
#         #
#         #     tprofilei = Tanalytic_and_surface(meta_depth_array, i, 9e-2)
#         #     tprofilei = tprofilei[:len(rhoi)]
#         #
#         #     if len(R18Oi) > 0:
#         #         rhoi, R18Oi, RDi, mvapexcessi = physics.meta_step(rhoi,
#         #                                                           R18Oi,
#         #                                                           RDi,
#         #                                                           tprofilei,
#         #                                                           dz=res,
#         #                                                           dt=3600,
#         #                                                           vapscheme='default',
#         #                                                           ndiff=1.,
#         #                                                           alphamodel='Maj')
#         #
#         #     R18O_interp[metasli] = R18Oi
#         #
#         #     RD_interp[metasli] = RDi
#         #
#         #     rho_interp[metasli] = rhoi
#
#     # post timeloop
#     # revert back to delta values... if you prefer this
#     d18O_interp = isotopes.R_to_delta(R18O_interp, '18O')
#     dD_interp = isotopes.R_to_delta(RD_interp, 'D')
#
#     if metamorphism == True:
#         sigma18 = 2*np.ones(len(d18O_interp))
#         d18O_interp = physics.Diffuse_record_1D(d18O_interp, sigma18 / 100, res)
#
#     # =======================================================================================
#     # STEP 3.4 POST DEPOSITION: stratigraphic noise
#     # stratigraphic noise is a surface process should be applied on uncompacted profile
#     # =======================================================================================
#
#     if noise_level > 0:
#         d18O_interp = physics.stratigraphic_noise(d18O_interp, noise_scale, noise_level, res)
#         # should also apply to dD?
#         # -> shouldnt we also couple it (because we are mixing snow grains with d18O and dD moving together)
#         # if we couple it-> no stratigraphic noise for d-excess (?)
#         dD_interp = physics.stratigraphic_noise(dD_interp, noise_scale, noise_level, res)
#
#     # =======================================================================================
#     # STEP 4 densification (+"interpolation" to even snow depth)
#     # =======================================================================================
#
#     rho_surf_mean = np.nanmean(rho_interp)
#
#     # NOW WE WILL HOMOGENIZE THE INITIAL INPUT IN DENSITY
#     # AND TAKE INTO ACCOUNT THE VARIATIONS DUE TO SUBLIMATION AND METAMORPHISM
#     # AND JUST COMPACT EVERYTHING ACCORDING TO A DENSIFICATION MODEL (Poly, HL,...)
#     # in future work, a densification model with varying surface conditions could be implemented :+1:
#
#     depthwe = np.cumsum(np.full(len(rho_interp), res) * rho_interp) / 997.  # water equivalent depth in meters
#     # np.full(len(rho_interp),res) is equal to diff(depht_interp) but with the right length
#     # and this guy doesn't need to be in equidistant depth anymore
#     # on the same index world as d18O_interp
#
#     if rho_profil == None:
#         # RHO modélisé => ajouter modification dûes au metamorphism
#         if rho_profil_model == 'HL':
#             print('HL')
#             depth_snow, rhod = physics.DensityHL_we(depthwe, rho_surf_mean, temp_mean,
#                                                     accu)  # depth snow is just the mapping from we to snow,  not equidistant yet
#         elif rho_profil_model == 'Snowpack':
#
#             snowpack_init = snow_pack.init_logaccu(temp_mean, param_logaccu)
#
#             depth_snow, rhod = physics.Density_from_Snowpack(depthwe, temp_mean - 273.15, snowpack_init, rho_surf_mean)
#
#         # depth_snow output from the models is not equidistant
#         # now make it equidistant
#
#         depth_bins = np.arange(0, np.nanmax(depth_snow) + res,
#                                res)  # * rho_anomaly # now we are in 1mm resolution in SNOW
#         # TODO: A verifier l'impact de l'anomaie de densité intoduite.
#
#         # we now regroup the array according to snow depth in an even grid
#         # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass
#
#         # d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
#         # dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
#         # time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
#         # rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]
#
#         # depth_even = depth_bins[
#         #    :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array
#
#     else:  # we apply a polynomial model of densification
#
#         depth_snow, rhod = physics.Density_from_rho_poly(depthwe, rho_profil)
#
#     depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW
#
#     d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
#     dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
#     time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
#     rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]
#
#     depth_even = depth_bins[
#         :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array
#
#     # cleaning
#     mask_nan = ~np.isnan(time_even)
#     d18O_even = d18O_even[mask_nan]
#     dD_even = dD_even[mask_nan]
#     time_even = time_even[mask_nan]
#     rho_even = rho_even[mask_nan]
#     depth_even = depth_even[mask_nan]
#
#     # =======================================================================================
#     # STEP 6 thining
#     # =======================================================================================
#
#     try:
#
#         if thinning_profil == None:
#             # Thinning is calculated  from the top to the bottom through a basic model
#
#             thinning = physics.thinning_basic(depth_even)
#             thinning[0] = 1.  #
#
#             borehole_temperature = temp_mean
#             borehole_temperature = np.ones(np.shape(thinning), dtype=float) * (temp_mean)
#             # ice_mask = rho_even >= 916
#             # thining = np.ones(np.shape(ice_mask), dtype=float)
#             #
#             # if np.sum(ice_mask) > 0:
#             #
#             #     thickness_ice = np.diff(depth_even[ice_mask])
#             #     thickness_ice = np.concatenate([[0], thickness_ice])
#             #     depth_ice = np.cumsum(thickness_ice)
#             #
#             #     H = np.max(depth_ice)
#             #     tA = depth_ice
#             #     thining[ice_mask] = H*(1-np.exp(-tA/H))/depth_ice
#             #     thining[np.isnan(thining)] = 1. #gerer la singulatiré / continuité
#             #
#             #     thickness_full = np.diff(depth_even)
#             #     thickness_full = np.concatenate([[0], thickness_full])
#             #     thickness_full = thickness_full*thining
#             #     depth_even = np.cumsum(thickness_full)
#
#     except:
#         thinning = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.thinning,
#                                               kind='linear', bounds_error=False,
#                                               fill_value="nan")(depth_even)
#         borehole_temperature = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.temperature,
#                                                           kind='linear', bounds_error=False,
#                                                           fill_value="nan")(depth_even) + 273.15
#
#     # Apply the thinning to data series.
#
#     thickness_full = np.diff(depth_even)
#     thickness_full = np.concatenate([[0], thickness_full])  # final resolution
#     thickness_full = thickness_full / thinning  # final resolution unthinned
#     depth_unthinned = np.cumsum(thickness_full)  # depth of icecore unthinned
#     thinning_to_apply = np.interp(depth_even, depth_unthinned, thinning)  # thinning to apply to
#
#     thickness_full = np.diff(depth_even)
#     thickness_full = np.concatenate([[0], thickness_full])  # final resolution
#     thickness_full = thickness_full * thinning_to_apply
#     depth_thinned = np.cumsum(thickness_full)
#     # now we are in 1mm resolution in SNOW
#
#     depth_bins = np.concatenate([depth_even, [np.inf]])  # just a way to have the right length in the binning step
#
#     d18O_even = scipy.stats.binned_statistic(depth_thinned, d18O_even, bins=depth_bins)[0]
#     dD_even = scipy.stats.binned_statistic(depth_thinned, dD_even, bins=depth_bins)[0]
#     time_even = scipy.stats.binned_statistic(depth_thinned, time_even, bins=depth_bins)[0]
#     rho_even = scipy.stats.binned_statistic(depth_thinned, rho_even, bins=depth_bins)[0]
#
#     # cleaning
#     mask_nan = ~np.isnan(time_even)
#     d18O_even = d18O_even[mask_nan]
#     dD_even = dD_even[mask_nan]
#     time_even = time_even[mask_nan]
#     rho_even = rho_even[mask_nan]
#     depth_even = depth_even[mask_nan]
#     thinning = thinning[mask_nan]
#     borehole_temperature = borehole_temperature[mask_nan]
#
#     # =======================================================================================
#     # STEP 5 diffusion
#     # =======================================================================================
#
#     # firn diffusion:
#     sp = np.mean(sp)
#     sigma18_firn, sigmaD_firn = physics.Diffusionlength_1D(depth_even, rho_even, temp_mean, sp, accu)
#     sigma18_firn0, sigmaD_firn0 = np.array(sigma18_firn), np.array(sigmaD_firn)
#     ind_firn = ~np.isnan(sigma18_firn)
#     sigma18_firn_bottom = sigma18_firn[ind_firn][-1]
#     sigma18_firn[~ind_firn] = sigma18_firn_bottom  # sigma_firn will then decrease because of the thinning
#
#     sigmaD_firn_bottom = sigmaD_firn[ind_firn][-1]
#     sigmaD_firn[~ind_firn] = sigmaD_firn_bottom  # sigma_firn will then decrease because of the thinning
#
#     # icediffusion
#     dt = np.abs(np.diff(time_even))
#     dt = np.concatenate([[0], dt])
#     sigma18_ice, sigmaD_ice = physics.Diffusionlength_ice(depth_even, thinning, borehole_temperature, dt)
#
#     # total diffusion
#     sigma18 = np.sqrt((sigma18_firn * thinning) ** 2 + (sigma18_ice) ** 2)
#     sigmaD = np.sqrt((sigmaD_firn * thinning) ** 2 + (sigmaD_ice) ** 2)
#
#     # sigma18 = sigma18_firn
#     # sigmaD = sigmaD_firn
#
#     # del sp
#     # del temp_mean
#     # del depth_bins
#     # del depth_snow
#     # del rhod
#
#     # ===================================================================================================================================
#
#     # d18O_diff = physics.Diffuse_record_1D(d18O_even, sigma18 / 100, res)  # sigma/100 because sigma is in centimeters
#     # dD_diff = physics.Diffuse_record_1D(dD_even, sigmaD / 100, res)
#
#     d18O_diff = physics.Diffuse_record_1D(d18O_even, sigma18 / 100, res)  # sigma/100 because sigma is in centimeters
#     dD_diff = physics.Diffuse_record_1D(dD_even, sigmaD / 100, res)
#
#     # ===================================================================================================================================
#     # Fill output arrays:
#     # So far we have only used the resolution of depth_comput to determine the working resolution of our routines
#     # now we also use the maximum length of depth_comput
#     # if depth_comput is longer than the full depth (depth_even) then we fill the difference with nan
#     # if it is shorter we just have to truncate it
#
#     # depth_even = depth_comput
#
#     d18O_diff_nan = np.full(depth_comput.shape, np.nan)
#     d18O_diff_nan[:len(depth_even)] = d18O_diff[:len(depth_comput)]
#     d18O_diff = d18O_diff_nan
#
#     d18O_even_nan = np.full(depth_comput.shape, np.nan)
#     d18O_even_nan[:len(depth_even)] = d18O_even[:len(depth_comput)]
#     d18O_even = d18O_even_nan
#
#     dD_diff_nan = np.full(depth_comput.shape, np.nan)
#     dD_diff_nan[:len(depth_even)] = dD_diff[:len(depth_comput)]
#     dD_diff = dD_diff_nan
#
#     dD_even_nan = np.full(depth_comput.shape, np.nan)
#     dD_even_nan[:len(depth_even)] = dD_even[:len(depth_comput)]
#     dD_even = dD_even_nan
#
#     time_even_nan = np.full(depth_comput.shape, np.nan)
#     time_even_nan[:len(depth_even)] = time_even[:len(depth_comput)]
#     time_even = time_even_nan
#
#     rho_even_nan = np.full(depth_comput.shape, np.nan)
#     rho_even_nan[:len(depth_even)] = rho_even[:len(depth_comput)]
#     rho_even = rho_even_nan
#
#     sigma18_nan = np.full(depth_comput.shape, np.nan)
#     sigma18_nan[:len(depth_even)] = sigma18[:len(depth_comput)]
#     sigma18 = sigma18_nan
#
#     sigmaD_nan = np.full(depth_comput.shape, np.nan)
#     sigmaD_nan[:len(depth_even)] = sigmaD[:len(depth_comput)]
#     sigmaD = sigmaD_nan
#
#     depth_even = depth_comput
#
#     # sigma18_firn_nan = np.empty(depth_even.shape)
#     # sigma18_firn_nan[:] = np.nan
#     # sigma18_firn_nan[:len(sigma18_firn)] = sigma18_firn
#     # sigma18_firn = sigma18_firn_nan
#     #
#     # sigma18_ice_nan = np.empty(depth_even.shape)
#     # sigma18_ice_nan[:] = np.nan
#     # sigma18_ice_nan[:len(sigma18_ice)] = sigma18_ice
#     # sigma18_ice = sigma18_ice_nan
#
#     # ===================================================================================================================================
#
#     return depth_even, time_even, d18O_even, d18O_diff, dD_even, dD_diff, rho_even, sigma18, sigmaD
