# since I will be working on this module a lot in the next weeks/months I set it asside for now
# should be integrated to the othe modules in the future

import numpy as np
from glacio_psm.iso_physics import Dv
from glacio_psm.iso_physics import Frac_eq
from glacio_psm.diffuse_record import Diffuse_record_1D_noloop as Diffuse_record_1D
from glacio_psm.temperature import CN_matrix,CN_step
#from glacio_psm.temperature import get_tanalytic
import glacio_psm.isotopes as isotopes
from glacio_psm.iso_physics import kdiff
# from tqdm.notebook import tqdm
from tqdm import tqdm
from glacio_psm.temperature import make_tanalytic_fast
#===============================================================================================
#SUBLIMATION AND METAMORPHISM:
#===============================================================================================


def Deff(T, rho):
    rhoice = 917

    #Deff = Dv(T) * (3 / 2 * (1 - rho / rhoice) - 1 / 2)

    Deff = Dv(T) # in the end we just use vapor diffusivity in air

    #Deff = Deff/10
    
    return Deff


def Cv(T):
    # saturation vapour pressure 
    Cv0 = 2.173 * 1e-3
    Rv = 462
    Lsub = 2.6 * 1e9
    rhoice = 917
    T0 = 273.16

    return Cv0 * np.exp(Lsub / Rv / rhoice * (1 / T0 - 1 / T))


# pack everything in functions
def initialize_vapor(tprofile, R18Osnow, RDsnow, equilibmodel='Maj'):
    # get vapor concentration of and isotope concentrations
    # based on the temperature and isotopic profile of the firn matrix

    alphaeq18O = Frac_eq(equilibmodel, '18', tprofile)  # time vector, forward in time
    alphaeqD = Frac_eq(equilibmodel, 'D', tprofile)  # time vector, forward in time

    R18Ovap = R18Osnow / alphaeq18O
    RDvap = RDsnow / alphaeqD

    cv = Cv(tprofile)  # vapor concentration in cell

    cv18O = R18Ovap * cv
    cvD = RDvap * cv

    return cv, cv18O, cvD

def get_flux_new(cv, Deff, dz, dt=3600):
    
    # applying Fick's law to resolve concentration changes based on temperature gradients
    # cv is a Nx3 vector containing [cv,cv*R18Ovap,cv*RDvap]
    # and Deff is a Nx3 vector containing [Deff,Deff*D18/Da,Deff*DD/Da]
    
    # adding zeros at the top and bottom results in applying boundary conditions
    # where nothing comes from the top on top, and nothing comes from the bottom at the bottom
    cv = np.concatenate([np.array([0]*cv.shape[1])[np.newaxis,:],cv,np.array([0]*cv.shape[1])[np.newaxis,:]])
    Deff = np.concatenate([np.array([0]*cv.shape[1])[np.newaxis,:],Deff,np.array([0]*cv.shape[1])[np.newaxis,:]])

    #one line for continuity equation + ficks law
    deltacv = dt/dz**2*(Deff[1:]*cv[2:] - (Deff[1:]+Deff[:-1])*cv[1:-1] + Deff[:-1]*cv[:-2])

    return deltacv

def get_flux_OLD(cv,Deff,dz,dt = 3600):
    # reshape the old version in stacked mode before moving
    # to new version
    # cv and Deff are 2000x3 arrays for 
    #- water vapour
    #- R18O and RD
    
    cv0 = cv[:,0]
    Deff0 = Deff[:,0]
    deltacv0 = get_flux_OLD_single(cv0,Deff0,dz,dt)

    cv18O = cv[:,1]
    Deff18O = Deff[:,1]
    deltacv18O = get_flux_OLD_single(cv18O,Deff18O,dz,dt)

    cvD = cv[:,2]
    DeffD = Deff[:,2]
    deltacvD = get_flux_OLD_single(cvD,DeffD,dz,dt)

    return deltacv0,deltacv18O,deltacvD

    
def get_flux_OLD_single(cv, Deff, dz, dt=3600):
    # applying Fick's law to resolve concentration changes based on temperature gradients

    fluxes_inst = -Deff * np.diff(cv) / dz  # flux in unit of per seconds

    fluxes = fluxes_inst * dt  # total flux over timestep

    deltacv = np.full(len(cv), 0.)

    deltacv[0] = -fluxes[0] / dz  # only loses material from the right
    # deltacv[:1] = -fluxes[:1]/dz # -> this one works with empty arrays# only loses material from the right

    deltacv[1:-1] = - np.diff(fluxes) / dz

    deltacv[-1:] = fluxes[-1:] / dz  # only gains material from the left
    # deltacv[-2:] = fluxes[-2:]/dz # -> this one works with empty arrays

    return deltacv


def getRvapexcess(Rice, deltacv, deltacvi, alphaeq=1., vapscheme='default'):
    if vapscheme == 'default':

        # in this version, we calculate the vapor flux simply based on the vapor concentration
        # this is the most "physical version" but by default it will not be linked with any "global" fractionation
        # (the total mass of molecules and isotopes is always conserved)

        Rvap = (deltacvi / deltacv)

    elif vapscheme == 'touzeau':

        # I think this is what Touzeau2017 does when she says:
        # condensation: (deltacv>0) "" Here the condensation of excess vapor occurs without additional fractionation ""
        # sublimation: (deltacv<0) "" Ice from the grain surface sub-compartment is sublimated without fractionation
        # to reach the expected vapor concentration at saturation. Note that the absence of fractionation at sublimation
        # is a frequent hypothesis because water molecules move very slowly in ice lattice.""

        # the direct consequence of this is that Rice is fixed for loci with sublimation (at the surface in summer)
        # so there is NO ENRICHMENT associate with sublimation
        Rvap = np.full(Rice.shape, np.nan)

        Rvap[deltacv < 0] = (Rice)[deltacv < 0]  # case of sublimation from the cell

        Rvap[deltacv > 0] = (deltacvi / deltacv)[deltacv > 0]

    elif vapscheme == 'walpha':

        # use the isotopic fractionation factors at equilibrium to fractionate the outgoing
        # and incoming isotopic fluxes but this then poses questions of conservation of the isotopes

        Rvap = np.full(Rice.shape, np.nan)

        Rvap[deltacv < 0] = (Rice / alphaeq)[deltacv < 0]  # case of sublimation from the cell

        Rvap[deltacv > 0] = (deltacvi / deltacv * alphaeq)[deltacv > 0]

    return Rvap


def get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., equilibmodel='Maj',kinemodel = 'Merlivat'):
    # compute all the change of mass in the vapor

    # here equilibmodel determines the isotopic ratio of the interstitial vapor
    # which in turn determines the isotopic flux
    
    cv, cv18O, cvD = initialize_vapor(tprofile, R18Osnow, RDsnow, equilibmodel)

    k18 = kdiff(kinemodel, '18', ndiff)
    kD = kdiff(kinemodel, 'D', ndiff)

    alphaeq18O = Frac_eq(equilibmodel, '18', tprofile)
    alphaeqD = Frac_eq(equilibmodel, 'D', tprofile)

    tprofilemid = (tprofile[1:] + tprofile[:-1]) / 2
    rhomid = (rho[1:] + rho[:-1]) / 2

    deff = Deff(tprofilemid, rhomid)
    
    deff = np.stack([deff]*3).T
    deff[:,1] *= (1. - k18)
    deff[:,2] *= (1. - kD)

    cv = np.stack([cv,cv18O,cvD]).T

    #deltacv = get_flux(cv, deff, dz, dt)
    #deltacv18O = get_flux(cv18O, (1. - k18) * deff, dz, dt)
    #deltacvD = get_flux(cvD, (1. - kD) * deff, dz, dt)

    # refaire un speed test à l'occasion car c'est pas clair si _new était plus
    # rapide que _old étant donné les opérations de np.stack
    out = get_flux_new(cv,deff,dz,dt)
    deltacv,deltacv18O,deltacvD = out[:,0],out[:,1],out[:,2]

    #deltacv,deltacv18O,deltacvD = get_flux_OLD(cv,deff,dz,dt)

    
    # now update the ice matrix

    rhoice = 917
    vfrac = (1. - rho / rhoice)

    mvapexcess = vfrac * dz * deltacv  # excess vapor mass

    # compute isotopic composition of excess, which depends
    # if it is sublimating, isotopic composition of the ice (with or without alphaeq)
    # if it is condensating, isotopic ratio of the incoming vapor, cvi/cv

    # R18Ovapexcess = getRvapexcess(R18Osnow,deltacv,deltacv18O) # (without fractionation at equilibrium, defaults to 1.)
    # RDvapexcess = getRvapexcess(RDsnow,deltacv,deltacvD)

    # note here alphaeq is not used unless the vapor scheme is "walpha" which is just a test for now
    R18Ovapexcess = getRvapexcess(R18Osnow, deltacv, deltacv18O, alphaeq18O, vapscheme)
    RDvapexcess = getRvapexcess(RDsnow, deltacv, deltacvD, alphaeqD, vapscheme)

    return mvapexcess, R18Ovapexcess, RDvapexcess


def meta_step(rho, R18Osnow, RDsnow, tprofile, dz, dt, vapscheme='default', ndiff=1., equilibmodel='Maj',kinemodel = 'Merlivat'):

    
    mvapexcess, R18Ovapexcess, RDvapexcess = get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt,
                                                           vapscheme, ndiff,equilibmodel,kinemodel)

    Msnow0 = rho * dz
    # mvapini = cv1*dz*(1-rho1/rhoice) # in units of kg/m2
    # Msnow = Msnow0 - mvapini

    Msnowfinal = Msnow0 + mvapexcess

    R18Osnowfinal = (R18Osnow * Msnow0 + mvapexcess * R18Ovapexcess) / Msnowfinal

    RDsnowfinal = (RDsnow * Msnow0 + mvapexcess * RDvapexcess) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal, mvapexcess

def np_block_average(myArray, N=2):
    
    #provenance stack overflow
    #10 times faster than block averaging with scipy stats
    
    cum = np.cumsum(myArray,0)
    result = cum[N-1::N]/float(N)
    result[1:] = result[1:] - result[:-1]

    #remainder = myArray.shape[0] % N
    #if remainder != 0:
    #    if remainder < myArray.shape[0]:
    #        lastAvg = (cum[-1]-cum[-1-remainder])/float(remainder)
    #    else:
    #        lastAvg = cum[-1]/float(remainder)
    #    result = np.vstack([result, lastAvg])

    return result

def meta_step_ba(rho,R18Osnow,RDsnow,tprofile,dz,dt,vapscheme='default',ndiff=1.,
                 equilibmodel='Maj',kinemodel='Merlivat',blocksize=1):

    #ba = block average
    
    N = blocksize

    #start by block averaging the input arrays at 1cm resolution
    rhoc = np_block_average(rho,N)
    R18Osnowc = np_block_average(R18Osnow*rho,N)/rhoc
    RDsnowc = np_block_average(RDsnow*rho,N)/rhoc
    tprofilec = np_block_average(tprofile,N)
    dzc = dz*float(N)
    
    mvapexcessc,R18Ovapexcessc,RDvapexcessc = get_meta_flux(rhoc,R18Osnowc,RDsnowc,tprofilec,dzc,dt,
                                                            vapscheme,ndiff,equilibmodel,kinemodel)
    
    mvapexcess = np.repeat(mvapexcessc,N)/float(N) # spread the mass accross N subcells
    R18Ovapexcess = np.repeat(R18Ovapexcessc,N) # spread the isotopic ratio equaly
    RDvapexcess = np.repeat(RDvapexcessc,N)

    L = (len(rho)//N)*N
    
    Msnow0 = rho*dz
    
    Msnow = np.array(Msnow0)
    
    Msnow[:L] += mvapexcess

    R18Osnow = np.array(R18Osnow)
    R18Osnow[:L] = (R18Osnow[:L]*Msnow0[:L]+mvapexcess*R18Ovapexcess)/Msnow[:L]

    RDsnow = np.array(RDsnow)
    RDsnow[:L] = (RDsnow[:L]*Msnow0[:L]+mvapexcess*RDvapexcess)/Msnow[:L]

    rho = Msnow/dz

    return rho,R18Osnow,RDsnow,mvapexcess

##################
# SUBLIMATION NOUVELLE VERSION PLUS COMPACTE# sublimation

def get_vapor_flux_Riso(R18Osnow, RDsnow, tsurf, R18Ovap, RDvap, h=0.8, ndiff=0.4, 
                        equilibmodel='Maj',kinemodel='Merlivat'):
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
                         equilibmodel='Maj',kinemodel='Merlivat',h=0.8):

    # tsurf is a timeseries
    # evap is a timeseries
    # surfind is a timeseries
    # weight is the physical extend of sublimation
    
    evapz_inst = np.bincount(surfind, weights=evap)[:-1] # total evaporation affecting each depth cell in the interpolated array
    evapz = np.convolve(evapz_inst,weight,mode='full')[:len(rho)] # mean temperature during evap in each cell # cut convolution at len (depthwe)

    # what is important when summing up is the product of evap and 1/alphaeq
    
    alphaeq18O = Frac_eq(equilibmodel, '18', tsurf)
    alphaeqD = Frac_eq(equilibmodel, 'D', tsurf)
    
    evapalphaeq18Oz_inst = np.bincount(surfind, weights=evap*1/alphaeq18O)[:-1]
    evapalphaeq18Oz = np.convolve(evapalphaeq18Oz_inst,weight,mode='full')[:len(rho)] # mean temperature during evap in each cell
    
    evapalphaeqDz_inst = np.bincount(surfind, weights=evap*1/alphaeqD)[:-1]
    evapalphaeqDz = np.convolve(evapalphaeqDz_inst,weight,mode='full')[:len(rho)] # mean temperature during evap in each cell

    k18O = kdiff(kinemodel, '18', ndiff)
    kD = kdiff(kinemodel, 'D', ndiff)


    if R18Ovap is None:
        # closure assumption formula
        TExR18Osf = (1 - k18O) / (1 - h * k18O) * evapalphaeq18Oz * R18O
        TExRDsf = (1 - kD) / (1 - h * kD) * evapalphaeqDz * RD

    else:  # and assume RD is also not None
        # closure assumption formula
        print('not implemented')
        #R18Osf = (1 - k18O) / (1 - h) * (1 / alphaeq18O * R18O - h * R18Ovap)
        #RDsf = (1 - kD) / (1 - h) * (1 / alphaeqD * RDsnow - h * RDvap)
        
        TExR18Osf = np.full(R18O.shape,np.nan)
        TExRDsf = np.full(RD.shape,np.nan)

    Msnow0 = rho * dz

    Msnowfinal = Msnow0 - evapz

    R18Ofinal = (Msnow0 * R18O - TExR18Osf) / Msnowfinal

    RDfinal = (Msnow0 * RD - TExRDsf) / Msnowfinal

    rhofinal = Msnowfinal / dz
                      
    return rhofinal, R18Ofinal, RDfinal
    
#################################################
#################################################
### Sublimation

def sublimation_step(rho, R18Osnow, RDsnow, tsurf, TE, dz, R18Ovap=None, RDvap=None, ndiff=0.4, equilibmodel='Maj',h=0.8,kinemodel='Merlivat'):
    # TE = evap * dt which is why this loop doesn't take dt as input

    # spec = 18O or D
    # R = isotopes vs depth at step i
    # TE = evaporation profile at step i (sum(TE) = te[i] total evaporation at step i in the model)
    # M = mass vs depth at stempep i
    # alphaeq = equilibrium fractionation coefficient at surface
    # k = diffusion ratio coefficient
    
    Msnow0 = rho * dz

    R18Osf, RDsf = get_vapor_flux_Riso(R18Osnow, RDsnow, tsurf, R18Ovap, RDvap, h, ndiff, equilibmodel,kinemodel)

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
                             Dtherm, # thermal diffusivity of snow
                             firn_temperature_profile = 'analytic',
                             Tamplitude_daily = 7.5,
                             save_surface = False,
                             output_format = None): # +-7.5K for the daily cycle at Dome C in summer
    kinemodel = 'Merlivat'

    progressbar = (output_format == 'full') # if output is full, show progress bar

    # we go through the timeloop in isotopic ratios
    R18O = isotopes.delta_to_R(d18O, '18')
    RD = isotopes.delta_to_R(dD, 'D')

    dt = np.diff(time)[0]
    res = np.mean(np.diff(depth))

    # on va simplifier tout ça plus tard
    
    run_meta = (metamorphism == 'timeloop')

    run_subl = (evap_flux is not None and sublimation =='timeloop')

    if Tamplitude_daily not in [0,7.5] and dt != 24*3600:
        print('Warning: daily amplitude was specified but dt is not daily')

    if dt < 6*3600 and firn_temperature_profile == 'numeric':
        print('Warning: numeric temperature profiles on 6hourly timesteps or less is S.L.O.W.')

    # get position of depth of day i in the equidistant array
    # notice the inversion here again because we are running forward in time and depth_raw was flipped
    # (everything would be more natural in reversed "elevation" scale, maybe..
    surfind = np.digitize(depth_raw_snow_uncompacted[::-1], depth)

    ##!!! the meat

    minind = np.argmax(
        surfind < len(depth))  # before this index, nothing as build up, we would manipulate empty arrays

    meta_window = 2.  # start with 2 meters
    meta_depth_array = np.arange(0, meta_window, res)
    meta_depth_e = int(np.ceil(meta_window / res))

    # amplitudes of the daily cycle
    # dt = 1 day = 24*3600 s is the only use case where the daily cycle make in 4 steps
    # makes sense
    npointsdaily = 4
        
    step = int(24/npointsdaily)

    if (run_meta or run_subl) and dt == 24*3600 and Tamplitude_daily>0:
        #amplitudes = np.array([0,1,0,-1])
        amplitudes = np.sin(2*np.pi*np.arange(0,24,step)/24)
        amplitudes = amplitudes*Tamplitude_daily
        print('approx. daily cycle with sinusoidal amplitudes = +/- {0} K  and {1} points'.format(Tamplitude_daily,len(amplitudes)))

    else:
        amplitudes = np.array([0])

    H = len(amplitudes)
    dth = dt/H # separate timestep for each amplitude

    if run_meta:
        wwd = 2*np.pi*1/3600/24 # angular frequency of the daily cycle in s-1
        dd4 = np.sqrt(2*Dtherm/wwd)

    # sublimation depth

    subl_depth = 3e-2  # 5 centimeters
    subl_window = 5 * subl_depth

    subl_depth_array = np.arange(0, subl_window, res)
    weight = sublimation_profile(subl_depth_array, subl_depth, sublprofile='exponential')
    subl_depth_e = int(np.ceil(subl_window / res))

    # surface window depth 
    #2d view to save upper surface
    if save_surface:
        
        surf_window_m = .30 # a window to extract top 30cm of uncompacted snow
        surf_window_e = int(np.ceil(surf_window_m/ res))
        surf_depth = depth[:surf_window_e]
    
        R18O_array = np.full((len(time),surf_window_e),np.nan)
        RD_array = np.full((len(time),surf_window_e),np.nan)
        rho_array = np.full((len(time),surf_window_e),np.nan)
        temp_array = np.full((len(time),surf_window_e),np.nan)

    # temperature solver runs at centimeter resolution
    # initialization relative to temperature
    # (only runs if metamorphism is needed)
    if run_meta and firn_temperature_profile == 'numeric':

        temp_depth_array = np.arange(0,5,1e-2) # down to 5 meters at 1cm resolution
        
        alpha = Dtherm*dt/(1e-2)**2
        
        #temperature at depth of 5 meters is approximated with the analytic solution
        tbottom = Tanalytic(max(temp_depth_array),np.arange(len(tsurf))*dt)
    
        # T0 = Tanalyticfast(temp_depth_array,0) # temperature profile at time 0 = analaytic solution
        T0 = make_tanalytic_fast(temp_depth_array,0)
        Ti = T0 # initial conditions
        cnmatrix = CN_matrix(len(Ti),alpha)

    if run_meta and firn_temperature_profile == 'analytic':
        # pre-evalutate the daily analytic temperature profiles
        # and store the value in a numpy array
        Tanalyticfast = make_tanalytic_fast(Tanalytic,
                                            depth_array = meta_depth_array) 
    

    metabs = int(1e-2/res) # meta block size set at 1cm
    metabs = 1 # meta block size set at resolution (more intense if res = 1mm
    
    #if run_meta:
    #    print('meta blocksize set to {0} with {1} resolution'.format(metabs,res))

    # indices to iterate over in the time loop
    
    timeloop = range(minind, len(time))

    
    if not(save_surface or run_meta or run_subl):
        timeloop = [] # skip timeloop
        
    elif progressbar:
        timeloop = tqdm(range(minind,len(time)))

        
    ## TIMELOOP
    for i in timeloop:

        surfindi = surfind[i]

        ### !!! DAILY TEMPERATURE PROFILE !!!

        if run_meta:
            # now, we only compute temperature profile if we need it for metamorphism
            # but this could change in the future
        
            if firn_temperature_profile == 'analytic':
                
                #tprofilei0 = Tanalyticfast(meta_depth_array,i*dt)
                tprofilei0 = Tanalyticfast(i*dt)

            elif firn_temperature_profile == 'numeric':
                
                Ti = CN_step(Ti,alpha,cnmatrix,tsurf[i],tbottom[i]) # use the analytic solution as boundary condition for the bottom                        
                tprofilei0 = np.interp(meta_depth_array,temp_depth_array,Ti)

        ### !!! SUBLIMATION ZONE !!!

        if run_subl:
            sublsli = slice(surfindi, surfindi + subl_depth_e)
    
            R18Oi = R18O[sublsli]
            RDi = RD[sublsli]
            rhoi = rho[sublsli]
    
            TEi = evap_flux[i] * weight
            TEi = TEi[:len(rhoi)]  # truncate TEi for the bottom part
            
            #for j,hh in enumerate(amplitudes):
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
                                                    equilibmodel='Maj',
                                                    kinemodel=kinemodel,
                                                    h=0.8)
    
            R18O[sublsli] = R18Oi
    
            RD[sublsli] = RDi
    
            rho[sublsli] = rhoi

            
        ### !!! METAMORPHISM ZONE !!!

        if run_meta:

            metasli = slice(surfindi, surfindi + meta_depth_e)
                
            R18Oi = R18O[metasli]
            RDi = RD[metasli]
            rhoi = rho[metasli]
    
            tprofilei0 = tprofilei0[:len(rhoi)]
            
            if len(R18Oi) > 2*metabs:
            
                for j,hh in enumerate(amplitudes):
                    tprofilei = tprofilei0 + hh*np.exp(-meta_depth_array/dd4)[:len(rhoi)]
                
                    rhoi, R18Oi, RDi, mvapexcessi = meta_step_ba(rhoi,
                                                               R18Oi,
                                                               RDi,
                                                               tprofilei,
                                                               dz=res,
                                                               dt=dth,
                                                               vapscheme='touzeau',
                                                               ndiff=1.,
                                                               equilibmodel='Maj',
                                                               kinemodel=kinemodel,
                                                               blocksize=metabs)
    
            R18O[metasli] = R18Oi
    
            RD[metasli] = RDi
    
            rho[metasli] = rhoi

        if np.min(rho) < 0:
            
            print('warning, fluxes exceeded snow layer content')


        ### !!! Surface zone !!! ####
        #now save the master array from surface to bottom
        if save_surface:
            surfsli = slice(surfindi,surfindi+surf_window_e)
            L = len(R18O[surfsli])
            R18O_array[i][:L] = np.array(R18O[surfsli])
            RD_array[i][:L] = np.array(RD[surfsli])
            rho_array[i][:L] = np.array(rho[surfsli])
            #temp_array has length meta_depth_m
            # and meta_depth_m>surf_depth_m so this should be ok
            if run_meta: temp_array[i][:L] = np.array(tprofilei0[:L])


    if evap_flux is not None and sublimation == 'onestep':
        
        rho,R18O,RD = sublimation_one_step(rho, R18O, RD, tsurf, surfind, evap_flux, weight, dz=res, 
                         R18Ovap=None, RDvap=None, ndiff=0.4, 
                         equilibmodel='Maj',kinemodel='Merlivat',h=0.8)
    
    # post timeloop
    # revert back to delta values... if you prefer this

    if metamorphism == 'mockup':
        sigmameta = np.full(len(d18O),3e-2) # 2 centimeters
        R18O = Diffuse_record_1D(R18O, sigmameta/res)
        RD = Diffuse_record_1D(RD, sigmameta/res)

    d18O = isotopes.R_to_delta(R18O, '18')
    dD = isotopes.R_to_delta(RD, 'D')

    if save_surface:
        d18O_array = isotopes.R_to_delta(R18O_array,'18')
        dD_array = isotopes.R_to_delta(RD_array,'D')
    
    if save_surface:
        return d18O, dD, rho,surf_depth,d18O_array,dD_array,rho_array,temp_array
    else:
        return d18O,dD,rho,None,None,None,None,None
    