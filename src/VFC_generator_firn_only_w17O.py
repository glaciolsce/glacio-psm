import numpy as np
import scipy.interpolate
import scipy.stats
import pandas as pd
import src.utils as utils
import src.snow_physic as physics
import src.init_snowpack as snow_pack
import src.isotopes as iso
from tqdm.notebook import tqdm
import xarray as xr
from src.metastep import meta_step_bb3

#TODO: default value pour sp et depth_comput
def Virtual_Firn_Core_generator_1D(time, temp, prec, precipd18O, precipdD,precipd17O,
                                   tsurf = None,
                                   noise_level = 0, noise_scale = 0, 
                                   depth_comput = None,res = None, 
                                   sp=650, rho_profil = None, 
                                   rho_surface = None, thinning_profil = None, 
                                   mixing_scale_m = 0, evap=None, 
                                   metamorphism = False,
                                   showdetails = False,
                                   difftsurfseasonal=True,
                                   ovapd18O = None,
                                   ovapdD = None,
                                   ovapd17O = None,
                                  sigma_mix=0.,bs=1,nt=1,subl_depth_m=5e-2,ndiff = 0.4):

    #TODO: fichier parametrisation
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
    :param mixing_scale_m: TODO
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

    # =======================================================================================
    #STEP 0: preparation | initialisation
    # =======================================================================================

    #if thinning_profil is None:
    #    # thinning = 1 => pas de thinning
    #    thinning_file = pd.DataFrame({
    #        "depth": depth_comput,
    #        "thinning": np.ones(len(depth_comput)),
    #       "temperature": np.zeros(len(depth_comput))
    #    })

    # rho_profil = None
    rho_profil_model = 'HL'
    dom = 'Ant'

    # verifier les unites
    noise_scale = noise_scale / 100 # passage en m
    mixing_scale_m = mixing_scale_m /100 # passage en m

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
    dt = np.diff(time)[0] # in seconds
    Dtherm = 20/365.25/24/3600 # thermal diffusivity of snow in m2/s


    if evap is not None:
        subl = np.sum(evap)/ ((time[-1] - time[0]) / (365.25 * 24 * 3600))
        accu = accu-subl

    if tsurf is None:
        #tsurf0 is the surface temperature at depth=0
        tsurf0 = np.array(temp) # take atmospheric temperature as input
        # compute the fourrier transform in daily resolution because
        # we only extract the seasonal cycle anyways 
        tsurf0d = utils.np_block_average(tsurf0,int(24*3600/dt))
        tsurf_analytic,_ = physics.get_tanalytic(tsurf0d,24*3600,Dtherm,showdetails=showdetails)
        get_tprofile = tsurf_analytic
        
    elif type(tsurf) == np.ndarray:
        # tsurf should always be given  with the same length
        assert tsurf.shape[0] == len(temp)
        if len(tsurf.shape)==1:
            tsurf0 = np.array(tsurf)
            tsurf0d = utils.np_block_average(tsurf0,int(24*3600/dt))
            tsurf_analytic,_ = physics.get_tanalytic(tsurf0d,24*3600,Dtherm,showdetails=showdetails)
            get_tprofile = tsurf_analytic
            
        elif len(tsurf.shape)==2:
            tsurf0 = np.array(tsurf[:,0])
            tsurf0d = utils.np_block_average(tsurf0,int(24*3600/dt))
            tsurf_analytic,_ = physics.get_tanalytic(tsurf0d,24*3600,Dtherm,showdetails=showdetails)
            # very simple extractor
            # assuming that tsurf has the same timestep as temp
            # and same resolution res as input resolution of the vfc
            get_tprofile = lambda zz,tt: tsurf[int(tt/dt),:len(zz)] 
        
    if showdetails: print('accu=',accu)


    
    # Negative precipitation cannot be taken into account
    # set prec_snow_threshold (in m day-1 snow equivalent)
    
    prec_threshold = 1e-10
    mask_prec = prec >= prec_threshold
    prec = np.where(mask_prec, prec, 0)
    
    tsurf_mean = np.nanmean(tsurf0)
    tatm_mean = np.nanmean(temp)
    
    # =======================================================================================
    # STEP 1 ACCUMULATION in mass
    # reverse time axis for computing cumsum of depth from present
    # =======================================================================================
    
    if len(rho_surface) > 1:
        #depth_raw = np.cumsum(np.flip(prec*(rho_surface/np.mean(rho_surface)))) / 997
        depth_raw_snow_uncompacted = np.cumsum(np.flip(prec/rho_surface)) # kg/m2 * (m3/kg) = m ,in units of meter of snow uncompacted
        rho_raw = np.flip(rho_surface)
    
    elif len(rho_surface) == 1:
        #depth_raw = np.cumsum(np.flip(prec)) / 997  # converted to m of we equivalent
        depth_raw_snow_uncompacted = np.cumsum(np.flip(prec/rho_surface[0]))
        rho_raw = np.full(len(prec),rho_surface[0])
        
    # flip arrays to go from 'past to present' timeseries to 'surface to bottom' ice core
    time_raw = np.flip(time)
    d18O_raw = np.flip(precipd18O)
    dD_raw = np.flip(precipdD)
    d17O_raw = np.flip(precipd17O)

    #res is the final working resolution
    # while we are dealing with uncompacted snow, we should use the same resolution
    # (even though this will be finer than the final resolution especially for the bottom layers)

    #res = depth_comput[1]
    if res is None and depth_comput is None:
        #print('no resolution specified, fall back to 1mm')
        res = 1e-3
        
    elif res is None and depth_comput is not None:
        res = np.diff(depth_comput)[0] # la même chose mais plus facile à lire
    else:
        pass
        #print('input res=', res)
    
    #res = depth_comput[1]
    #res = np.diff(depth_comput)[0] # la même chose mais plus facile à lire
    
    #rho_surface = np.mean(rho_surface)
    #depthwe = depth_comput * rho_surface / 997
    depth_snow_uncompacted = np.arange(0,np.nanmax(depth_raw_snow_uncompacted),res)
    
    #reswe = depthwe[1] # we don't need water equivalent resolution anymore
    
    # =======================================================================================
    # STEP 2 INTERPOLATION (mass conservation)
    # =======================================================================================
    
    #mask_prec = ~np.isnan(d18O_raw)
    #print(mask_prec)
    
    depthhires = np.arange(0, max(depth_snow_uncompacted), res / 10)
    
    # depthbins = np.concatenate([depth,np.array([np.infty])])
    depthbins = depth_snow_uncompacted
    
    d18O_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted, d18O_raw, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    d18O_interp = scipy.stats.binned_statistic(depthhires, d18O_hires, bins=depthbins)[0]
    
    dD_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted, dD_raw, kind='next', bounds_error=False,
                                          fill_value='extrapolate')(depthhires)
    dD_interp = scipy.stats.binned_statistic(depthhires, dD_hires, bins=depthbins)[0]
    
    d17O_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted, d17O_raw, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    d17O_interp = scipy.stats.binned_statistic(depthhires, d17O_hires, bins=depthbins)[0]

    
    time_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted, time_raw, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    time_interp = scipy.stats.binned_statistic(depthhires, time_hires, bins=depthbins)[0]
    
    rho_hires = scipy.interpolate.interp1d(depth_raw_snow_uncompacted, rho_raw, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthhires)
    rho_interp = scipy.stats.binned_statistic(depthhires, rho_hires, bins=depthbins)[0]
    
    depth_interp = depthbins[:-1]
    # now depth_interp is an _equidistant_ depth in _uncompacted snow_ at resolution @res

    # cleaning
    #mask_nan = ~np.isnan(d18O_interp)
    #d18O_interp = d18O_interp[mask_nan]
    #dD_interp = dD_interp[mask_nan]
    #time_interp = time_interp[mask_nan]
    #depth_interp = depth_interp[mask_nan]
    #rho_interp = rho_interp[mask_nan]
    
    # delete useless variables
    #del d18O_raw
    #del dD_raw
    #del rho_raw
    #del mask_prec
    #del prec
    
    # =======================================================================================
    # STEP 3.1 POST DEPOSITION: mixing layer
    # =======================================================================================
    # nouveaux param : longueur caractéristique
    
    if mixing_scale_m > 0:
        mixing_scale = int(mixing_scale_m / res)  # convert mixing scale to
    
        d18O_interp = utils.moving_average_nan(d18O_interp, mixing_scale)
        dD_interp = utils.moving_average_nan(dD_interp, mixing_scale)
        d17O_interp = utils.moving_average_nan(d17O_interp, mixing_scale)

    # =======================================================================================
    # STEP 3.2a POST DEPOSITION: sublimation
    # =======================================================================================
    # nouveaux param: evap | d18_vap (option)
    
    # we go through the timeloop in isotopic ratios
    R18O_interp = iso.delta_to_R(d18O_interp, '18O')
    RD_interp = iso.delta_to_R(dD_interp, 'D')
    R17O_interp = iso.delta_to_R(d17O_interp, '17O')

    # vapor
    # maybe not the smartest way but this is what I can do now
    if ovapd18O is not None:
        R18Ovap = iso.delta_to_R(ovapd18O, '18O')
    else:
        R18Ovap = np.full(time.shape,np.nan)    
    if ovapdD is not None:
        RDvap = iso.delta_to_R(ovapdD, 'D')
    else:
        RDvap = np.full(time.shape,np.nan)
    if ovapd17O is not None:
        R17Ovap = iso.delta_to_R(ovapd17O, '17O')
    else:
        R17Ovap = np.full(time.shape,np.nan)
        
    # get position of depth of day i in the equidistant array
    # notice the inversion here again because we are running forward in time and depth_raw was flipped
    # (everything would be more natural in reversed "elevation" scale, maybe..
    surfind = np.digitize(depth_raw_snow_uncompacted[::-1], depth_interp)
    
    ##!!! the meat
    
    minind = np.argmax(
        surfind < len(depth_interp))  # before this index, nothing as build up, we would manipulate empty arrays
    
    #TODO: Calonne et al., 2014 thermal diffusivity of snow
    #D = 7.5 / 3600 / 24 / 365.25  # 7.5m2/year thermal diffusivity IN SNOW DEPTH EQUIVALENT in seconds
    #Tanalytic, Tanalytic_and_surface = physics.get_tanalytic(temp, dt, D) #dt  en sec.
    #phi0 = 0 no need for phasing here
    
    meta_window = 2.  # start with 2 meters at 1mm res
    meta_depth_array = np.arange(0, meta_window, res)
    meta_depth_e = int(np.ceil(meta_window / res))
    
    # sublimation depth
    
    #subl_depth = 4e-2  # 5 centimeters
    subl_window = 5 * subl_depth_m
    
    subl_depth_array = np.arange(0, subl_window, res)
    
    weightsubl = physics.sublimation_profile(subl_depth_array, subl_depth_m, sublprofile='exponential')
    #condensation depth set to 3mm
    cond_depth_m = 3e-3
    weightcond = physics.sublimation_profile(subl_depth_array, cond_depth_m, sublprofile='exponential')
    
    subl_depth_e = int(np.ceil(subl_window / res))

    surf_window_m = 1e-1 #update 10cm otherwise we fill up disk space # a window to extract top 1m of uncompacted snow
    surf_window_e = int(np.ceil(surf_window_m/ res))
    
    surfdepth = np.arange(0,int(np.ceil(surf_window_m/ res))*res,res)
    #2d view
    R18O_array = np.full((len(time),surf_window_e),np.nan)
    RD_array = np.full((len(time),surf_window_e),np.nan)
    R17O_array = np.full((len(time),surf_window_e),np.nan)
    rho_array = np.full((len(time),surf_window_e),np.nan)
    temp_array = np.full((len(time),surf_window_e),np.nan)
    mexcess_array = np.full((len(time),surf_window_e),np.nan)
    ## TIMELOOP
    timerange = range(minind, len(time))
    if showdetails is True:
        timerange = tqdm(timerange)
    for i in timerange:
    
        surfindi = surfind[i]
    
        ### !!! SUBLIMATION ZONE !!!
        if evap is not None:
            sublsli = slice(surfindi, surfindi + subl_depth_e)

            if False:
                #ines ollivier a.k.a input output mixing
                iodepth = 4e-2 #4cm mixing
                ioslice = slice(surfindi,surfindi+int(iodepth/res))
                R18O_interp[ioslice] = np.nansum(R18O_interp[ioslice]*rho_interp[ioslice])/np.nansum(rho_interp[ioslice])
                RD_interp[ioslice] = np.nansum(RD_interp[ioslice]*rho_interp[ioslice])/np.nansum(rho_interp[ioslice])
                R17O_interp[ioslice] = np.nansum(R17O_interp[ioslice]*rho_interp[ioslice])/np.nansum(rho_interp[ioslice])
                rho_interp[ioslice] = np.nanmean(rho_interp[ioslice])
    
            R18Oi = R18O_interp[sublsli]
            RDi = RD_interp[sublsli]
            R17Oi = R17O_interp[sublsli]
            rhoi = rho_interp[sublsli]

            if evap[i]<0:
                weight = weightcond
                h = 2.3 # average h in condensating conditions Ollivier2025
            else:
                weight = weightsubl
                h = 0.8 # average h in sublimating conditions Ollivier2025
            
            TEi = evap[i] * weight
            TEi = TEi[:len(rhoi)]  # truncate TEi for the bottom part
    
            rhoi, R18Oi, RDi,R17Oi = physics.sublimation_step3(rhoi, R18Oi, RDi,R17Oi, tsurf0[i], TEi, res, 
                                                               R18Ovap=R18Ovap[i], 
                                                               RDvap=RDvap[i],
                                                               R17Ovap =R17Ovap[i],
                                                    ndiff=ndiff,
                                                    alphamodel='Maj',
                                                    h=h)
    
            R18O_interp[sublsli] = R18Oi
    
            RD_interp[sublsli] = RDi
            
            R17O_interp[sublsli] = R17Oi

            rho_interp[sublsli] = rhoi
    
        ### !!! METAMORPHISM ZONE !!!
        #TODO: what input for metamorphism ? hourly data not realistic. daily amplitude of temperature cycle ?
        if metamorphism == True:


            metasli = slice(surfindi, surfindi + meta_depth_e)
            R18Oi = R18O_interp[metasli]
            RDi = RD_interp[metasli]
            R17Oi = R17O_interp[metasli]
            rhoi = rho_interp[metasli]
    
            tprofilei = get_tprofile(meta_depth_array,i*dt)
            tprofilei = tprofilei[:len(rhoi)]
    
            if len(R18Oi) > 2*bs:
                rhoi, R18Oi, RDi,R17Oi, mvapexcessi = meta_step_bb3(rhoi,
                                                           R18Oi,
                                                           RDi,
                                                           R17Oi,
                                                           tprofilei,
                                                           dz=res,
                                                           dt=dt,
                                                           vapscheme='touzeau',
                                                           ndiff=1.,
                                                           alphamodel='Maj',
                                                           blocksize=bs,
                                                           ntimesteps = nt)
                
                #temp_array[i][:len(R18Oi)] = np.array(tprofilei)
                #mexcess_array[i][:len(R18Oi)] = np.array(mvapexcessi)
    
            R18O_interp[metasli] = R18Oi
    
            RD_interp[metasli] = RDi
            
            R17O_interp[metasli] = R17Oi

            rho_interp[metasli] = rhoi

            


        #now save the master array from surface to bottom
        surfsli = slice(surfindi,surfindi+surf_window_e)
        L = len(R18O_interp[surfsli])
        R18O_array[i][:L] = np.array(R18O_interp[surfsli])
        RD_array[i][:L] = np.array(RD_interp[surfsli])
        R17O_array[i][:L] = np.array(R17O_interp[surfsli])
        rho_array[i][:L] = np.array(rho_interp[surfsli])
    
    # post timeloop
    # revert back to delta values... if you prefer this
    d18O_interp = iso.R_to_delta(R18O_interp, '18O')
    dD_interp = iso.R_to_delta(RD_interp, 'D')
    d17O_interp = iso.R_to_delta(RD_interp, '17O')
    
    d18O_array = iso.R_to_delta(R18O_array,'18O')
    dD_array = iso.R_to_delta(RD_array,'D')
    d17O_array = iso.R_to_delta(R17O_array,'17O')

    #=======================================================================================
    # STEP 3.4 POST DEPOSITION: stratigraphic noise
    #stratigraphic noise is a surface process should be applied on uncompacted profile
    # =======================================================================================
    
    if noise_level > 0:
        d18O_interp = physics.stratigraphic_noise(d18O_interp, noise_scale, noise_level, res)
        #should also apply to dD?
        # -> shouldnt we also couple it (because we are mixing snow grains with d18O and dD moving together)
        # if we couple it-> no stratigraphic noise for d-excess (?)
        dD_interp = physics.stratigraphic_noise(dD_interp, noise_scale, noise_level, res)
        d17_interp = physics.stratigraphic_noise(d17_interp, noise_scale, noise_level, res)

    # =======================================================================================
    # STEP 4 densification (+"interpolation" to even snow depth)
    # =======================================================================================
    
    rho_surf_mean = np.nanmean(rho_interp)
    
    # NOW WE WILL HOMOGENIZE THE INITIAL INPUT IN DENSITY
    # AND TAKE INTO ACCOUNT THE VARIATIONS DUE TO SUBLIMATION AND METAMORPHISM
    # AND JUST COMPACT EVERYTHING ACCORDING TO A DENSIFICATION MODEL (Poly, HL,...)
    # in future work, a densification model with varying surface conditions could be implemented :+1:

    # need a bit more work to figure out exactly what to do with 0, depthlevel representing bin edges or bin centers
    # etc...
    # but for now I need a 0. everywhere
    rhomid = (rho_interp[1:]+rho_interp[:-1])/2
    depthwe = np.concatenate([[0.],np.cumsum(np.full(len(depth_interp)-1,res)*rhomid)])/997. # water equivalent depth in meters
    # np.full(len(rho_interp),res) is equal to diff(depth_interp) but with the right length
    # and this guy doesn't need to be in equidistant depth
    # on the same index world as d18O_interp

    depthwe_hires = np.arange(0,max(depthwe),res/997*rho_surf_mean/10)
    
    d18O_hires = scipy.interpolate.interp1d(depthwe, d18O_interp, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthwe_hires)
    dD_hires = scipy.interpolate.interp1d(depthwe, dD_interp, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthwe_hires)
    d17O_hires = scipy.interpolate.interp1d(depthwe, d17O_interp, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthwe_hires)
    time_hires = scipy.interpolate.interp1d(depthwe, time_interp, kind='next', bounds_error=False,
                                            fill_value='extrapolate')(depthwe_hires)

    
    if rho_profil is None:
    # RHO modélisé => ajouter modification dûes au metamorphism
        if rho_profil_model == 'HL':
            #print('HL')
            depth_snow, rhod = physics.DensityHL_we(depthwe_hires, rho_surf_mean, tatm_mean,
                                                    accu)  # depth snow is just the mapping from we to snow,  not equidistant yet
        elif rho_profil_model == 'Snowpack':
    
            snowpack_init = snow_pack.init_logaccu(tsurf_mean, param_logaccu)
    
            depth_snow, rhod = physics.Density_from_Snowpack(depthwe_hires, tsurf_mean-273.15, snowpack_init, rho_surf_mean)
    
        #depth_snow output from the models is not equidistant
        #now make it equidistant
        
        depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)# * rho_anomaly # now we are in 1mm resolution in SNOW
        #TODO: A verifier l'impact de l'anomaie de densité intoduite.
    
        # we now regroup the array according to snow depth in an even grid
        # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass
    
        #d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
        #dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
        #time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
        #rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]
    
        #depth_even = depth_bins[
        #    :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array
    
    else:  # we apply a polynomial model of densification
    
        depth_snow, rhod = physics.Density_from_rho_poly(depthwe_hires, rho_profil)
    
    depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW
    
    d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_hires, bins=depth_bins)[0]
    dD_even = scipy.stats.binned_statistic(depth_snow, dD_hires, bins=depth_bins)[0]
    d17O_even = scipy.stats.binned_statistic(depth_snow, d17O_hires, bins=depth_bins)[0]

    time_even = scipy.stats.binned_statistic(depth_snow, time_hires, bins=depth_bins)[0]
    rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]
    
    depth_even = depth_bins[
        :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    
    # cleaning
    #mask_nan = ~np.isnan(time_even)
    #d18O_even = d18O_even[mask_nan]
    #dD_even = dD_even[mask_nan]
    #time_even = time_even[mask_nan]
    #rho_even = rho_even[mask_nan]
    #depth_even = depth_even[mask_nan]
    
    # =======================================================================================
    # STEP 6 thining
    # =======================================================================================

    # see code in other file, its the same
        
    # =======================================================================================
    # STEP 5 diffusion
    # =======================================================================================
    
    #see code in other file
    # Bypass thinning, only do firn for now
    if difftsurfseasonal is True:
        print('mean input tatm',np.nanmean(temp))
        print('mean input tsurf',np.nanmean(tsurf0))
        print('mean analytic',np.nanmean(tsurf_analytic(0,np.arange(0,24*365.25,1)*3600)))
        sigma18,sigmaD,sigma17 = physics.Diffusionlength_1D_seasonal(depth_even,rho_even,tsurf_analytic,sp,accu)
    else:
        sigma18, sigmaD,sigma17 = physics.Diffusionlength_1D_cleaned_new(depth_even, rho_even, tsurf_mean, sp, accu)

    sigma18 = np.sqrt(sigma18**2+sigma_mix**2)
    sigmaD = np.sqrt(sigmaD**2+sigma_mix**2)
    sigma17 = np.sqrt(sigma17**2+sigma_mix**2)

    #del sp
    #del temp_mean
    #del depth_bins
    #del depth_snow
    #del rhod
    if False:
        print('depthinterp',depth_interp)
        print('rhointerp',rho_interp)

        print('check')
        print('depthwe',depthwe)
        print('deptheven',depth_even)
        print('')
        print('rhoeven',rho_even)
        print('tsurfmean',tsurf_mean)
        print(sp)
        print(accu)
        print('sigma18',sigma18)
    # ===================================================================================================================================
    
    # d18O_diff = physics.Diffuse_record_1D(d18O_even, sigma18 / 100, res)  # sigma/100 because sigma is in centimeters
    # dD_diff = physics.Diffuse_record_1D(dD_even, sigmaD / 100, res)
    #print(sigma17)
    #print(sigma18)
    #print(sigmaD)

    d18O_diff = physics.Diffuse_record_1D_noloop(d18O_even, sigma18, res)  # sigma/100 because sigma is in centimeters
    dD_diff = physics.Diffuse_record_1D_noloop(dD_even, sigmaD, res)
    d17O_diff = physics.Diffuse_record_1D_noloop(d17O_even,sigma17,res)
    
    #===================================================================================================================================
    # Fill output arrays:
    # So far we have only used the resolution of depth_comput to determine the working resolution of our routines
    # now we also use the maximum length of depth_comput
    # if depth_comput is longer than the full depth (depth_even) then we fill the difference with nan
    # if it is shorter we just have to truncate it

    if depth_comput is not None:
        # force the output to have the same length as depth_comput
        # if len(depth_comput)<len(depth_even), cut even arrays and add nothing
        # if len(depth_comput)>=len(depth_comput), add the missing length in Nans
        
        cut,add = min(len(depth_comput),len(depth_even)),max(0,len(depth_comput)-len(depth_even))
        depth_even = depth_comput
        
        d18O_diff = np.concatenate([d18O_diff[:cut],[np.nan]*add])
        d18O_even = np.concatenate([d18O_even[:cut],[np.nan]*add])
        dD_diff = np.concatenate([dD_diff[:cut],[np.nan]*add])
        dD_even = np.concatenate([dD_even[:cut],[np.nan]*add])
        d17O_diff = np.concatenate([d17O_diff[:cut],[np.nan]*add])
        d17O_even = np.concatenate([d17O_even[:cut],[np.nan]*add])
        time_even = np.concatenate([time_even[:cut],[np.nan]*add])
        rho_even = np.concatenate([rho_even[:cut],[np.nan]*add])
        sigma18 = np.concatenate([sigma18[:cut],[np.nan]*add])
        sigmaD = np.concatenate([sigmaD[:cut],[np.nan]*add])
        sigma17 = np.concatenate([sigma17[:cut],[np.nan]*add])

    else:
        pass
        #===================================================================================================================================
    print('vfc done')
    return depth_even, time_even, d18O_even, d18O_diff, dD_even, dD_diff,d17O_even,d17O_diff, rho_even, sigma18, sigmaD,sigma17,surfdepth,d18O_array,dD_array,d17O_array,rho_array,temp_array,mexcess_array

def VFC_wrapper(date, temp, prec, precipd18O, precipdD,precipd17O,
                                   tsurf = None,
                                   noise_level = 0, noise_scale = 0, 
                                   depth_comput = None,res = None, 
                                   sp=650, rho_profil = None, 
                                   rho_surface = None, 
                                   mixing_scale_m = 0, evap=None, 
                                   metamorphism = False,
                                   showdetails = False,
                                   difftsurfseasonal=True,
                                   ovapd18O = None,
                                   ovapdD = None,
                                   ovapd17O = None,
                                   sigma_mix = 0.,bs=1,nt=1,subl_depth_m=5e-2,ndiff=0.4):

    # a wrapper function that takes Virtual_Firn_Core_generator_1D and packs the output and input inside a xarray
    time = np.array((pd.DatetimeIndex(date)-pd.Timestamp('1970-1-1'))/pd.Timedelta('1s')) # from timestamps to seconds
    
    depth_even, time_even, d18O_even, d18O_diff, dD_even, dD_diff, d17O_even,d17O_diff,rho_even, sigma18, sigmaD,sigma17,surfdepth,d18O_array,dD_array,d17O_array,rho_array,temp_array,mexcess_array =Virtual_Firn_Core_generator_1D(time, temp, prec, precipd18O, precipdD,precipd17O,
                                   tsurf=tsurf,noise_level=noise_level , noise_scale=noise_scale, 
                                   depth_comput=depth_comput,res=res, 
                                   sp=sp, rho_profil = rho_profil, 
                                   rho_surface = rho_surface,
                                   mixing_scale_m=mixing_scale_m, evap=evap, 
                                   metamorphism=metamorphism,
                                   showdetails=showdetails,
                                   difftsurfseasonal=difftsurfseasonal,bs=bs,nt=nt,
                                   ovapd18O = ovapd18O,
                                   ovapdD = ovapdD,
                                   ovapd17O = ovapd17O,
                                   subl_depth_m = subl_depth_m,
                                   ndiff=ndiff)
    
    
    
    
    ds = xr.Dataset(
    data_vars=dict(
        #precipinput
        precipd18O = (["time"], precipd18O),
        precipdD = (["time"], precipdD),
        precipd17O = (["time"], precipd17O),
        precipdexc = (["time"], precipdD-8*precipd18O),
        #17O-excess = ln (d17O + 1) – 0.528 * ln (d18O + 1)
        precipOexc = (["time"],1e6*(np.log(precipd17O*1e-3+1)-0.528*np.log(precipd18O*1e-3+1))),
        #surfacepart
        surfd18O = (["time","surfdepth"], d18O_array),
        surfdD =(["time","surfdepth"],dD_array),
        surfdexc =(["time","surfdepth"],dD_array-8*d18O_array ),
        surfd17O = (["time","surfdepth"], d17O_array),
        surfOexc = (["time","surfdepth"],1e6*(np.log(d17O_array*1e-3+1)-0.528*np.log(d18O_array*1e-3+1))),
        surfrho = (["time","surfdepth"],rho_array),
        surftemp = (["time","surfdepth"],temp_array),
        surfmexcess = (["time","surfdepth"],mexcess_array),
        #firncorepart
        rho = (["depth"],rho_even),
        d18O_raw = (["depth"],d18O_even),
        dexc_raw = (["depth"],dD_even-8*d18O_even),
        dD_raw = (["depth"],dD_even),
        d17O_raw = (["depth"],d17O_even),
        Oexc_raw = (["depth"],np.log(d17O_even*1e-3+1)-0.528*np.log(d18O_even*1e-3+1)),
        d18O_diff = (["depth"],d18O_diff),
        dD_diff = (["depth"],d18O_diff),
        d17O_diff = (["depth"],d17O_diff),
        dexc_diff = (["depth"],dD_diff-8*d18O_diff),
        Oexc_diff = (["depth"],1e6*(np.log(d17O_diff*1e-3+1)-0.528*np.log(d18O_diff*1e-3+1))),
        sigma18 = (["depth"],sigma18*100),
        sigmaD = (["depth"],sigmaD*100),
        sigma17 = (["depth"],sigma17*100),
        deposition_time = (["depth"],time_even),
        deposition_date = (["depth"],[pd.Timestamp('1970-1-1')+pd.Timedelta(ti,'s') for ti in time_even]),
    ),
    coords=dict(
        time = date,
        depth= depth_even,
        surfdepth = surfdepth,
    ),
    )

    return ds