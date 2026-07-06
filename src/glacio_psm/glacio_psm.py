import numpy as np
import scipy.interpolate
import scipy.stats
import pandas as pd
from time import time as get_time
import glacio_psm.utils.utils as utils
import glacio_psm.init_snowpack as snow_pack
import glacio_psm.diffusion_lengths as dl
import glacio_psm.modules as mod
import glacio_psm.surface_module as surfmod
from glacio_psm.surface_module import np_block_average #-> move to utils
from glacio_psm.temperature import get_tanalytic,make_tanalytic_fast

from glacio_psm.diffuse_record import Diffuse_record_1D_noloop as Diffuse_record_1D

import xarray as xr
import matplotlib.pyplot as plt

#TODO: default value pour sp et depth_comput
def glacio_psm_1D(time,
                                   surf_temp,
                                   precip_amount,
                                   precipd18O = None,
                                   precipdD = None,
                                   sp=650,
                                   rho_surface = None,
                                   noise_level= 0,
                                   noise_scale_m = 0,
                                   mixing_scale_m = 0,
                                   rho_profil = 'HL',
                                   domaine  = 'Ant',
                                   thinning_profil = None,
                                   diffusion=False,
                                   evap_flux = None,
                                   metamorphism=None,
                                   sublimation = None,
                                   save_surface = False,
                                   firn_temperature_profile = 'analytic',
                                   Tamplitude_daily = 7.5, #à tester avec 0 pour eteindre le cycle saisonnier
                                   measurement_noise = None,
                                   res = None,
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
    :param rho_profil: None, 'HL' , 'snowpack', or polynomial (None => no densification (raw snow density output from surface module if active) | str => densification from model ('HL' (Heron-Langway) or 'snowpack' (SNOWPACK)) | polynomilal (list) representation of density vs. depth [X^n , ..., X^0]
    :param domaine : string: 'Ant' or 'Green' : Antarctica or Greenland domaine used to compute surface density or/and density profil using SNOWPACK
    :param thinning_profil: [None, True, files] panda dataframe containing 3 columns: depth(m), thinning(1 - 0), temperature (°C)
    :param thinning_profil: [None, 'basic', 'simple', files] None uses thinning of 1 everywhere (no thinning), string points to simple function substitutes, files is panda series with depth index (m), 1 col thinning(1 - 0),
    :param borehole_temperature: [None, files], None uses the mean of surface temperature files is a panda series with depth index (m), 1 col temperature (°C),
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
    :param measurement_noise: None, [float, float]. std deviation associated to measurement of d18 or dD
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

    # remove events with undefined isotopic composition
    # if input has no nan, no nan should arise in the subsequent steps
    # and "cleaning" steps can be removed
    for isoinput in [precipd18O,precipdD]:
        if isoinput is not None:
            precip_amount[np.isnan(isoinput)] = 0.

    # mean annual accumulation in mm w.e. yr-1 = kg m-2 yr-1)
    mean_accu = np.sum(precip_amount) / ((time[-1] - time[0]) / (365.25 * 24 * 3600))


    # If sublimation => mean_accumulation change
    if evap_flux is not None:
        subl = np.sum(evap_flux)/ ((time[-1] - time[0]) / (365.25 * 24 * 3600))
        mean_accu = mean_accu-subl
        if sublimation is None:
            sublimation = 'timeloop'
            print("Warning: evap_flux was given -> sublimation changed to 'timeloop'")
    
    print('accu (mm of we): ',mean_accu)

    surf_temp_mean = np.nanmean(surf_temp)

    if precipd18O is None:
       precipd18O = np.where(mask_precip, surf_temp-273.15, np.nan)*0.49 -30.79 #0.46 ‰ ◦C−1
    
    if precipdD is None:
       precipdD = (8-0.78)*precipd18O-28

    if res is None and depth_output is None:
        #print('no resolution specified, fall back to 1cm')
        res = 1e-2
        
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
        cap = int(40*365.25*3600*24/dt) # only compute Tanalytic on 40 years max
        Dtherm = 20 / 3600 / 24 / 365.25  # 20m2/year thermal diffusivity of snow in seconds
        Tanalytic = get_tanalytic(surf_temp[:cap], dt, Dtherm) #dt  en sec.
    else:
        Dtherm = None
        Tanalytic = None

    # =======================================================================================
    # STEP 1 ACCUMULATION in mass
    # reverse time axis for computing cumsum of depth from present
    # =======================================================================================

    if len(rho_surface) > 1:
        depth_raw_uncompacted = np.cumsum(np.flip(precip_amount/rho_surface)) # kg/m2 * (m3/kg) = m ,in units of meter of snow uncompacted
        rho_raw = np.flip(rho_surface)
    
    elif len(rho_surface) == 1:
        depth_raw_uncompacted = np.cumsum(np.flip(precip_amount/rho_surface[0]))
        rho_raw = np.full(len(precip_amount),rho_surface[0])
        
    # flip arrays to go from 'past to present' timeseries to 'surface to bottom' ice core
    time_raw = np.flip(time)
    d18O_raw = np.flip(precipd18O)
    dD_raw = np.flip(precipdD)

#=======================================================================================
    # STEP 2 INTERPOLATION (mass conservation)
    # =======================================================================================

    depositiontime,depth,rho,d18O,dD = mod.interpolation(depth_raw_uncompacted,
                                                     time_raw,
                                                     rho_raw,
                                                     d18O_raw,
                                                     dD_raw,
                                                     res,
                                                     osp = res/10, # oversampling
                                                     method = 'numpy')
    print('done STEP 2')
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
    d18O, dD, rho,surf_depth,d18O_array,dD_array,rho_array,temp_array = surfmod.sublimation_metamorphism(d18O,
                                                            dD, rho, depth,
                                                            time, 
                                                            surf_temp,
                                                            depth_raw_uncompacted, 
                                                            evap_flux, 
                                                            metamorphism,
                                                            sublimation,
                                                            Tanalytic,
                                                            Dtherm,
                                                            firn_temperature_profile,
                                                            Tamplitude_daily,
                                                            save_surface = save_surface,
                                                            output_format = output_format)

    print('done STEP 3')
    # =======================================================================================
    # STEP 4 densification
    # =======================================================================================


    # NOW WE WILL HOMOGENIZE THE INITIAL INPUT IN DENSITY
    # AND TAKE INTO ACCOUNT THE VARIATIONS DUE TO SUBLIMATION AND METAMORPHISM
    # AND JUST COMPACT EVERYTHING ACCORDING TO A DENSIFICATION MODEL (Poly, HL,...)
    # in future work, a densification model with varying surface conditions could be implemented :+1:

    rho_surf_mean = np.nanmean(rho) # use updated density
    #rho_surf_mean = np.nanmean(rho_surface) # use original density
    # (one day we'll figure out a clean way to deal with depth[0] = 0)
    rho2 = (rho[1:]+rho[:-1])/2
    depthwe = np.concatenate([[0.],np.cumsum(np.full(len(rho2), res) * rho2)]) / 997.
    if rho_profil is not None:
        depositiontime, depth, d18O, dD, rho = mod.densification(depositiontime,
                                                       d18O,
                                                       dD,
                                                       rho,
                                                       rho_profil,
                                                       #rho_profil_model,
                                                       surf_temp_mean,
                                                       mean_accu,
                                                       param_logaccu,
                                                       res)
    print('done STEP 4')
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
        borehole_temperature = np.full(np.shape(thinning), surf_temp_mean)

    else:

        depositiontime, depth, d18O, dD, rho, thinning, borehole_temperature = mod.thinning(depositiontime,
                                                                                            depth,
                                                                                            d18O,
                                                                                            dD,
                                                                                            rho,
                                                                                            thinning_profil,
                                                                                            surf_temp_mean)
    print('done STEP 5')
        depositiontime, depth, d18O, dD, rho, thinning = mod.thinning(depositiontime,
                                                                      depth,
                                                                      d18O,
                                                                      dD,
                                                                      rho,
                                                                      thinning_profil)

    if borehole_temperature is None:

        # take mean temperature of the surface

        borehole_temp = np.full(np.shape(depth),surf_temp_mean)

    elif type(borehole_temperature) == pd.Series:

        btdepth = borehole_temperature.index.values
        bt = borehole_temperature.values+273.15 # classically given in Celcius
        borehole_temp = np.interp(depth,btdepth,bt)

    # =======================================================================================
    # STEP 6 diffusion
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
        # do nothing and just create empty arrays as dummy output
        sigma18, sigmaD, sigma18_firn, sigmaD_firn, sigma_ice = [np.full(len(d18O),np.nan)]*5

    print('done STEP 6')

    # =======================================================================================
    # STEP 7 Measurement Noise
    # =======================================================================================

    if measurement_noise :
        measurement_noise_d18 = measurement_noise[0]
        measurement_noise_dD = measurement_noise[1]

        d18O = np.random.normal(d18O, measurement_noise_d18)
        dD = np.random.normal(dD, measurement_noise_dD)

        print('done STEP 7')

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
        
        return (depth, depositiontime, d18O, dD, rho, 
               sigma18, sigmaD, sigma18_firn, sigmaD_firn, sigma_ice,
               precip_amount, precipd18O, precipdD,
               surf_depth,d18O_array,dD_array,rho_array,temp_array,
               thinning,borehole_temperature)
        
    elif output_format == 'vfc':
        
        return (depth, depositiontime, d18O, dD, rho)
        

def VFC_wrapper(time,surf_temp,
                   precip_amount,
                   precipd18O = None,
                   precipdD = None,
                   sp=650,
                   rho_surface = None,
                   noise_level= 0,
                   noise_scale_m = 0,
                   mixing_scale_m = 0,
                   rho_profil = 'HL',
                   thinning_profil = None,
                   borehole_temperature = None,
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
        time_in  = time.astype('int64') // 1e9 # datetime => timestamps in sec.
    elif type(time[0]) == np.int64:
        time_in = time # and time is assumed to be given in seconds
    elif type(time[0]) == pd.Timestamp:
        time_in = time.astype('int64') // 1e9
        
    # run virtual firn core generator with full output
    output = Virtual_Firn_Core_generator_1D(time_in,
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
                                   #rho_profil_model = rho_profil_model,
                                   thinning_profil = thinning_profil,
                                   borehole_temperature = borehole_temperature,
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
    depth, depositiontime, d18O, dD, rho, sigma18, sigmaD, sigma18_firn,sigmaD_firn,sigma_ice, precip_amount,precipd18O,precipdD,surf_depth,d18O_array,dD_array,rho_array,temp_array,thinning,borehole_temp= output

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
            surftemp = (["time","surfdepth"],temp_array),
            #firncorepart
            rho = (["depth"],rho),
            d18O = (["depth"],d18O),
            dexc = (["depth"],dD-8*d18O),
            sigma18 = (["depth"],sigma18*100),
            sigmaD = (["depth"],sigmaD*100),
            sigma18_firn = (["depth"],sigma18_firn*100),
            sigmaD_firn = (["depth"],sigmaD_firn*100),
            sigmaice = (["depth"],sigma_ice*100),
            deposition_time = (["depth"],depositiontime), # in seconds since 1-1-1970
            #icecorepart
            thinning = (["depth"],thinning),
            borehole_temp = (["depth"],borehole_temp)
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
            deposition_time = (["depth"],depositiontime), # in seconds since 1-1-1970
            #icecorepart
            thinning = (["depth"],thinning),
            borehole_temp = (["depth"],borehole_temp)
        ),
        coords=dict(
            time = time,
            depth = depth,
        ),
        )

    return ds