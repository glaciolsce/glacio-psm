import numpy as np
import scipy
import matplotlib.pyplot as plt

# from fontTools.misc.cython import returns
import glacio_psm.init_snowpack as snow_pack
from glacio_psm.temperature import get_tanalytic
from glacio_psm.density_profiles import DensityHL_we,Density_from_Snowpack,Density_from_rho_poly
#from glacio_psm.diffusionlengths import Diffusionlength_OLD,Diffusionlength_ice_OLD
from glacio_psm.diffusion_lengths import Diffusionlength_1D,Diffusionlength_1D_seasonal,Diffusionlength_ice
from time import time as get_time
from glacio_psm.surface_module import np_block_average #-> move to utils

##################################
# we defined all subroutines in separate files and dive right in with the modules
##################################

def interpolation(depth_raw_uncompacted,
                      time_raw,
                      rho_raw,
                      d18O_raw,
                      dD_raw,
                      res,
                      osp = 1e-4,
                      method = 'numpy'):

        # osp: over sampling, a fine value is required to resolve low accumulation
        # events

        #method: scipy (old version) to numpy (faster and simpler)
        
        time0 = get_time()

        if method == 'numpy':

            depthhires = np.arange(0, np.nanmax(depth_raw_uncompacted), osp)
            
            ind = np.digitize(depthhires,depth_raw_uncompacted)

            bs = int(res/osp) # number of blocks to average in the oversampling
            
            d18O = np_block_average(d18O_raw[ind],bs)

            dD = np_block_average(dD_raw[ind],bs)

            #d17O etc...
            
            depositiontime = np_block_average(time_raw[ind],bs)

            rho = np_block_average(rho_raw[ind],bs)

            depth = depthhires[::bs][:len(d18O)]
            

        elif method == 'scipy':

            # define a fine grid
            # osp = 1e-4 # oversampling at 0.1mm is good for DC (low accu)
            depthhires = np.arange(0, np.nanmax(depth_raw_uncompacted), osp)
            
            # define a regular grid
            depth_uncompacted = np.arange(0,np.nanmax(depth_raw_uncompacted), res)
        
            #edit june 2026: moved nan check to the start of VFC
            # with check on the input -> masks not necessary anymore
            #mask_prec = ~np.isnan(d18O_raw)
            #mask_prec = np.full(d18O_raw.shape,True)
            
            # depthbins = np.concatenate([depth,np.array([np.infty])])
            depthbins = depth_uncompacted
            
            d18O_hires = scipy.interpolate.interp1d(depth_raw_uncompacted, 
                                                    d18O_raw, kind='next',
                                                    bounds_error=False,
                                                    fill_value='extrapolate')(depthhires)
            d18O = scipy.stats.binned_statistic(depthhires, d18O_hires, bins=depthbins)[0]
            
            dD_hires = scipy.interpolate.interp1d(depth_raw_uncompacted, dD_raw,
                                                  kind='next', bounds_error=False,
                                                  fill_value='extrapolate')(depthhires)
            dD = scipy.stats.binned_statistic(depthhires, dD_hires, bins=depthbins)[0]
            
            depositiontime_hires = scipy.interpolate.interp1d(depth_raw_uncompacted,
                                                              time_raw, kind='next',
                                                              bounds_error=False,
                                                    fill_value='extrapolate')(depthhires)
            depositiontime = scipy.stats.binned_statistic(depthhires, depositiontime_hires, bins=depthbins)[0]
            
            rho_hires = scipy.interpolate.interp1d(depth_raw_uncompacted, rho_raw,
                                                   kind='next', bounds_error=False,
                                                    fill_value='extrapolate')(depthhires)
            rho = scipy.stats.binned_statistic(depthhires, rho_hires, bins=depthbins)[0]
            
            depth = depthbins[:-1]
            # now depth_interp is an _equidistant_ depth in _uncompacted snow_ at resolution @res_output
            
            # cleaning
            #mask_nan = ~np.isnan(d18O)
            #d18O = d18O[mask_nan]
            #dD = dD[mask_nan]
            #depositiontime = depositiontime[mask_nan]
            #depth = depth[mask_nan]
            #rho = rho[mask_nan]
    
        #print('interpolation took {:.2E} s'.format(get_time()-time0))

        return depth,depositiontime,rho,d18O,dD




def stratigraphic_noise(d18O_interp, noise_scale_m, noise_level, res):
    # new version to work in uncompacted snow instead of water equivalent (21 may 2026 Adrien)
    # Calcul de l'écart-type et de la moyenne en ignorant les NaN
    sig_d18O = np.nanstd(d18O_interp)
    m_d18O = np.nanmean(d18O_interp)

    #noise_scale_we = noise_scale * rho_surface / 997
    noise_scale_e = noise_scale_m/res

    # Génération du bruit blanc dépendant de noise_scale
    np.random.seed(0)
    wn18Oc = np.random.randn(int(len(d18O_interp) / noise_scale_e))

    wn18O = np.repeat(wn18Oc, int(noise_scale_e))

    # Ajustement si la longueur est insuffisante
    if len(wn18O) < len(d18O_interp):
        wn18O = np.concatenate([
            wn18O,
            np.random.randn(len(d18O_interp) - len(wn18O))
        ])

    # Ajout du bruit à la série d18O
    d18O_interp = np.sqrt(1 - noise_level) * d18O_interp + np.sqrt(noise_level) * sig_d18O * wn18O

    # Normalisation pour garder le même écart-type
    d18O_interp = d18O_interp / np.nanstd(d18O_interp) * sig_d18O

    # Centrage pour retrouver la moyenne originale
    d18O_interp = d18O_interp - np.nanmean(d18O_interp) + m_d18O

    return d18O_interp


# ideas to clean up
# only one parameter for rho_profil -> densification_profile
# densification_profile = None -> do nothing
# densification_profile = 'HL' -> herron langway from site paramters
# densitication_profile = 'SP' -> snowpack from site parameters
# densification_profile = np.poly -> snowpack from poly
# but is it orthodox to have an input that can have different types?

def densification(depositiontime,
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
                  res):
    time0 = get_time()
    
    if rho_profil is None:
        # RHO modélisé => ajouter modification dûes au metamorphism
        if rho_profil_model == 'HL':
            print('HL')
            depth_snow, rho = DensityHL_we(depthwe, rho_surf_mean, surf_temp_mean,
                                                   mean_accu)  # depth snow is just the mapping from we to snow,  not equidistant yet
        elif rho_profil_model == 'SP':

            depth_snow, rho = Density_from_Snowpack(depthwe, surf_temp_mean - 273.15,
                                                            rho_surf_mean,param_logaccu)

    elif rho_profil is not None :  # we apply a polynomial model of densification
        rho_profil[-1] = rho_surf_mean
        depth_snow, rhod = Density_from_rho_poly(depthwe, rho_profil)

    # we now regroup the array according to snow depth calculated from res_output
    # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass

    depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW

    d18O = scipy.stats.binned_statistic(depth_snow, d18O, bins=depth_bins)[0]
    dD = scipy.stats.binned_statistic(depth_snow, dD, bins=depth_bins)[0]
    depositiontime = scipy.stats.binned_statistic(depth_snow, depositiontime, bins=depth_bins)[0]
    rho = scipy.stats.binned_statistic(depth_snow, rho, bins=depth_bins)[0]

    depth = depth_bins[
        :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    # cleaning
    mask_nan = ~np.isnan(depositiontime)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    depositiontime = depositiontime[mask_nan]
    rho = rho[mask_nan]
    depth = depth[mask_nan]

    #print('Densification took {:.2E} s'.format(get_time()-time0))
    
    return depositiontime, depth, d18O, dD, rho

def thinning_basic(depth_even):
    H = np.max(depth_even)
    tA = depth_even
    thining = H * (1 - np.exp(-tA / H)) / depth_even
    return thining

def thinning_basic2(depth_even,maxdepth = 3000.):
    # a basic exponential thinning that reaches near zero at 3000 depth
    #H = np.max(depth_even)
    H = maxdepth
    tA = depth_even
    thinning = np.exp(-tA / H)
    thinning = (1 - tA/H)+(1-np.exp(-tA / H))*0.03
    return thinning

def thinning_new(depositiontime,
             depth,
             d18O,
             dD,
             rho,
             thinning_profil):

    # everything that has been calculated so far lives in a world without thinning
    # the given thinning profile will reduce the width of layers at depth
    # if borehole temperature is given as an input, it is given in thinned depth -> no need to process
    

    try:

        if thinning_profil == True:
            # Thinning is calculated  from the top to the bottom through a basic model

            thinning = thinning_basic(depth)
            thinning[0] = 1.  #

            borehole_temperature = np.full(np.shape(thinning),surf_temp_mean)

    except:
        thinning = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.thinning,
                                              kind='linear', bounds_error=False,
                                              fill_value="nan")(depth)
        borehole_temperature = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.temperature,kind='linear', bounds_error=False,fill_value="nan")(depth) + 273.15

    # Apply the thinning to data series.

    thickness_full = np.diff(depth)
    thickness_full = np.concatenate([[0], thickness_full])  # final resolution
    thickness_full = thickness_full / thinning  # final resolution unthinned
    depth_unthinned = np.cumsum(thickness_full)  # depth of icecore unthinned
    thinning_to_apply = np.interp(depth, depth_unthinned, thinning)  # thinning to apply to

    thickness_full = np.diff(depth)
    thickness_full = np.concatenate([[0], thickness_full])  # final resolution
    thickness_full = thickness_full * thinning_to_apply
    depth_thinned = np.cumsum(thickness_full)
    # now we are in 1mm resolution in SNOW

    depth_bins = np.concatenate([depth, [np.inf]])  # just a way to have the right length in the binning step

    d18O = scipy.stats.binned_statistic(depth_thinned, d18O, bins=depth_bins)[0]
    dD = scipy.stats.binned_statistic(depth_thinned, dD, bins=depth_bins)[0]
    depositiontime = scipy.stats.binned_statistic(depth_thinned, depositiontime, bins=depth_bins)[0]
    rho = scipy.stats.binned_statistic(depth_thinned, rho, bins=depth_bins)[0]

    # cleaning
    mask_nan = ~np.isnan(depositiontime)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    depositiontime = depositiontime[mask_nan]
    rho = rho[mask_nan]
    depth = depth[mask_nan]
    thinning = thinning[mask_nan]
    borehole_temperature = borehole_temperature[mask_nan]

    return depositiontime, depth, d18O, dD, rho, thinning, borehole_temperature
    
def thinning(depositiontime,
             depth,
             d18O,
             dD,
             rho,
             thinning_profil,
             surf_temp_mean):

    try:

        if thinning_profil == True:
            # Thinning is calculated  from the top to the bottom through a basic model

            thinning = thinning_basic(depth)
            thinning[0] = 1.  #

            borehole_temperature = np.full(np.shape(thinning),surf_temp_mean)

    except:
        thinning = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.thinning,
                                              kind='linear', bounds_error=False,
                                              fill_value="nan")(depth)
        borehole_temperature = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.temperature,kind='linear', bounds_error=False,fill_value="nan")(depth) + 273.15

    # Apply the thinning to data series.

    thickness_full = np.diff(depth)
    thickness_full = np.concatenate([[0], thickness_full])  # final resolution
    thickness_full = thickness_full / thinning  # final resolution unthinned
    depth_unthinned = np.cumsum(thickness_full)  # depth of icecore unthinned
    thinning_to_apply = np.interp(depth, depth_unthinned, thinning)  # thinning to apply to

    thickness_full = np.diff(depth)
    thickness_full = np.concatenate([[0], thickness_full])  # final resolution
    thickness_full = thickness_full * thinning_to_apply
    depth_thinned = np.cumsum(thickness_full)
    # now we are in 1mm resolution in SNOW

    depth_bins = np.concatenate([depth, [np.inf]])  # just a way to have the right length in the binning step

    d18O = scipy.stats.binned_statistic(depth_thinned, d18O, bins=depth_bins)[0]
    dD = scipy.stats.binned_statistic(depth_thinned, dD, bins=depth_bins)[0]
    depositiontime = scipy.stats.binned_statistic(depth_thinned, depositiontime, bins=depth_bins)[0]
    rho = scipy.stats.binned_statistic(depth_thinned, rho, bins=depth_bins)[0]

    # cleaning
    mask_nan = ~np.isnan(depositiontime)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    depositiontime = depositiontime[mask_nan]
    rho = rho[mask_nan]
    depth = depth[mask_nan]
    thinning = thinning[mask_nan]
    borehole_temperature = borehole_temperature[mask_nan]

    return depositiontime, depth, d18O, dD, rho, thinning, borehole_temperature

def diffusion_length_OLD(depth,
                     time,
                     rho,
                     surf_temp_mean,
                     mean_accu,
                     sp,
                     thinning,
                     borehole_temperature,
                     ):

    sp = np.mean(sp)
    sigma18_firn, sigmaD_firn = Diffusionlength_OLD(depth, rho, surf_temp_mean, sp, mean_accu)
    #sigma18_firn,sigmaD_firn = Diffusionlength_1D(depth, rho, surf_temp_mean, sp, mean_accu)
    
    #plt.plot(depth,sigma18_firn)
    
    #ind_firn = ~np.isnan(sigma18_firn)
    #sigma18_firn_bottom = sigma18_firn[ind_firn][-1]
    #sigma18_firn[~ind_firn] = sigma18_firn_bottom  # sigma_firn will then decrease because of the thinning

    #sigmaD_firn_bottom = sigmaD_firn[ind_firn][-1]
    #sigmaD_firn[~ind_firn] = sigmaD_firn_bottom  # sigma_firn will then decrease because of the thinning

    # icediffusion
    dt = np.abs(np.diff(time))
    dt = np.concatenate([[dt[0]], dt])

    # sigma_ice is the same for all isotopes
    sigma_ice,sigma_ice = Diffusionlength_ice_OLD(depth, thinning, borehole_temperature, dt)
    sigma_ice = Diffusionlength_ice_OLD(rho, thinning, borehole_temperature, dt)
    #plt.plot(depth,sigma_ice)
    
    # total diffusion
    sigma18 = np.sqrt((sigma18_firn * thinning) ** 2 + (sigma_ice) ** 2)
    sigmaD = np.sqrt((sigmaD_firn * thinning) ** 2 + (sigma_ice) ** 2)

    return sigma18, sigmaD
    
def diffusion_length(depth,
                     depositiontime,
                     rho,
                     time,
                     surf_temp,
                     mean_accu,
                     sp,
                     thinning,
                     borehole_temperature,
                     Tanalytic,
                     diffusion):

    time0 = get_time()
    
    # je propose de retirer le ind firn et plutôt donner un critère en terme de densité
    # -
    # At the close–off depth, the process of diffusion in the vapor phase ceases. After ρ ≥ ρice, self diffusion takes place in the solid phase.etc.. (Gkinis 2017)
    # d'après la diffusivité de johnsen, la valeur critique de densité où la firn diffusivity
    # tombe à zero est rhoice/sqrt(b) avec b=1.3 le tortuosity factor
    # soit 806 kg/m3
    # par construction, le sigma18 firn atteint déjà une valeur plateau après la densité de 806kg/m3
    # pas besoin de mettre à la main sigma18_firn_bottom
    
    surf_temp_mean = np.nanmean(surf_temp)
    
    sp = np.mean(sp)
    if diffusion == 'mean':
        
        sigma18_firn, sigmaD_firn = Diffusionlength_1D(depth, rho, surf_temp_mean, sp, mean_accu)
    
    elif diffusion == 'seasonal':
        #dt = time[1]-time[0]
        #Tanalytic = get_tanalytic(surf_temp,dt,20/365.25/24/3600)
        sigma18_firn,sigmaD_firn = Diffusionlength_1D_seasonal(depth, rho, Tanalytic , sp, mean_accu)
    
    # icediffusion
    
    dt = np.abs(np.diff(depositiontime))
    dt = np.concatenate([[dt[0]], dt])
    
    # sigma_ice is the same for all isotopes
    sigma_ice = Diffusionlength_ice(rho,thinning, borehole_temperature, dt)
    #plt.plot(depth,sigma_ice)

    
    # total diffusion
    sigma18 = np.sqrt((sigma18_firn * thinning) ** 2 + (sigma_ice) ** 2)
    sigmaD = np.sqrt((sigmaD_firn * thinning) ** 2 + (sigma_ice) ** 2)
    
    #print('Diffusion length took {:.2E} s'.format(get_time()-time0))

    return sigma18, sigmaD, sigma18_firn,sigmaD_firn,sigma_ice
