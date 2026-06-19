import numpy as np
import glacio_psm.iso_physics as physics
from glacio_psm.iso_physics import Diffusivity_triple
from glacio_psm.iso_physics import Diffusivity_OLD as Diffusivity


def Diffusionlength_1D_triple(depth, rho, tfirn, sp, accu):
    # for triple water isotopes, with d17O
    
    # this version lets you calculate the diffusion length based on mean tfirn 

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    
    dz = np.diff(depth) # depth increments (in snow depth)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds

    # Calculation of the diffusivity

    D18,DD,D17 = physics.Diffusivity_triple(rhomid, tfirn, sp)

    sigma18 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*DD*dt))])
    
    sigma17 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D17*dt))])

    return sigma18, sigmaD,sigma17

def Diffusionlength_1D(depth, rho, tfirn, sp, accu):

    # this version lets you calculate the diffusion length based on mean tfirn 

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    
    dz = np.diff(depth) # depth increments (in snow depth)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds

    # Calculation of the diffusivity

    D18,DD = physics.Diffusivity(rhomid, tfirn, sp)

    sigma18 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*DD*dt))])
    
    return sigma18, sigmaD

def Diffusionlength_along_trajectory(rho,tfirn_1D,dt,sp):
    
    # for a given archival trajectory, rho and temp are the temperature and density time series of the snow parcel at time t
    
    D18,DD = physics.Diffusivity(rho, tfirn_1D, sp)
    
    sigma18 = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*DD*dt))])
    
    return sigma18,sigmaD

def Diffusionlength_along_trajectory_triple(rho,tfirn_1D,dt,sp):
    
    # for a given archival trajectory, rho and temp are the temperature and density time series of the snow parcel at time t
    
    D18,DD,D17 = physics.Diffusivity_triple(rho, tfirn_1D, sp)
    
    sigma18 = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*DD*dt))])
    
    sigma17 = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*D17*dt))])

    return sigma18,sigmaD,sigma17

def Diffusionlength_1D_seasonal(depth, rho, Tanalytic , sp, accu):

    # here Tfirn should be a function of depth in meters and time in seconds
    # as in the output of get_tanalytic
    # the phasing of Tfirn (where it starts in the year) will not matter as we will integrate over the year

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    dz = np.diff(depth) # depth increments (in snow)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds
    ts = np.concatenate([[0.],np.cumsum(dt)])
    
    tsmid = (ts[1:]+ts[-1])/2
    depthmid = (depth[1:]+depth[:-1])/2
    
    # Calculation of the diffusivity

    #now, the time is just an integration along the depth profile
    #for a given start time, it is the time at which the parcel was at this depth
    #(it is fully determined by the density and accumulation rate)
    out = []
    for ndays in np.arange(0,366):
        
        t0 = ndays*24*3600
        tfirn_1d = Tanalytic(depthmid,t0+tsmid)

        #tfirn_1d is the temperature along the burial trajectory
        sigma18,sigmaD = Diffusionlength_along_trajectory(rhomid,tfirn_1d,dt,sp)
        
        out.append([sigma18,sigmaD])

    sigma18,sigmaD = np.nanmean(np.array(out),axis=0)
    
    return sigma18, sigmaD

def Diffusionlength_1D_seasonal_triple(depth, rho, Tfirn , sp, accu):

    # here Tfirn should be a function of depth in meters and time in seconds
    # as in the output of get_tanalytic
    # the phasing of Tfirn (where it starts in the year) will not matter as we will integrate over the year

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    dz = np.diff(depth) # depth increments (in snow)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds
    ts = np.concatenate([[0.],np.cumsum(dt)])
    
    tsmid = (ts[1:]+ts[-1])/2
    depthmid = (depth[1:]+depth[:-1])/2
    
    # Calculation of the diffusivity

    #now, the time is just an integration along the depth profile
    #for a given start time, it is the time at which the parcel was at this depth
    #(it is fully determined by the density and accumulation rate)
    out = []
    for ndays in np.arange(0,366):
        
        t0 = ndays*24*3600
        tfirn_1d = Tfirn(depthmid,t0+tsmid)

        #tfirn_1d is the temperature along the burial trajectory
        sigma18,sigmaD,sigma17 = Diffusionlength_along_trajectory_triple(rhomid,tfirn_1d,dt,sp)
        
        out.append([sigma18,sigmaD,sigma17])

    sigma18,sigmaD,sigma17 = np.nanmean(np.array(out),axis=0)
    
    return sigma18, sigmaD,sigma17


def Diffusionlength_ice(rho,thinning,T,dt):
    
    # instead of  a firn mask based on thinning
    # (thinning can already start in the firn)
    # i suggest a firn mask based on density

    rhoc = 806 # pore close-off according to Johnsen model = 920/np.sqrt(b) where b = 1.3
    mask_ice = np.array(rho>rhoc,dtype=float) # zero before rhoc and 1. after
    #mask_firn = thinning == 1.

    Dice = physics.Diffusivity_ice(T)
    Dice = Dice * mask_ice # set ice diffusivity to zero if rho < rho_crit
    
    S = thinning # common notation for thinning
    
    #sigma = np.concatenate([[0.],np.sqrt(S**2*np.cumsum(2*S**(-2)*Dice*dt))])
    sigma = np.sqrt(S**2*np.cumsum(2*S**(-2)*Dice*dt))

    return sigma

#############################################################
#############################################################
# OLD versions

def Diffusionlength_OLD(depth, rho, temp, sp, accu):
    # Calculate the diffusion length in polar firn.

    # Constants
    krhoW = 997  # Density of water [kg/m^3]

    #in case density profil is cste => false small densification
    if np.mean(np.diff(rho)) == 0.0:
        rho = np.linspace(
            rho[0],
            rho[0] + (krhoW - rho[0]) * depth[-1] / 100,
            len(depth)
        )

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    dz = np.concatenate([np.diff(depth, axis=0), [np.mean(np.diff(depth, axis=0), axis=0)]])
    time_d = np.cumsum(dz / (accu / krhoW) * (rho / krhoW), axis=0)  # Time scale accounting for densification
    ts = time_d * 365.25 * 24 * 3600  # Convert from years to seconds

    drho = np.diff(rho, axis=0)  # Density gradients
    dtdrho = np.diff(ts, axis=0) / np.diff(rho, axis=0)  # temporal density differential
    drho = np.append(drho, drho[-1])
    dtdrho = np.append(dtdrho, dtdrho[-1])

    # Calculation of the diffusivity

    D18, DD = Diffusivity(rho, temp, sp)

    # Integrate diffusivity along the density gradient to obtain the diffusion length (cm)
    var18 = 2 * rho ** 2 * dtdrho * D18
    varD = 2 * rho ** 2 * dtdrho * DD

    del dtdrho

    var18 = np.cumsum(var18 * drho, axis=0)
    varD = np.cumsum(varD * drho, axis=0)

    del drho

    sigma18 = np.sqrt(rho ** (-2) * var18)
    sigmaD = np.sqrt(rho ** (-2) * varD)

    return sigma18, sigmaD


def Diffusionlength_ice_OLD(depth, thinning, T, dt):
    # T in (K)

    mask_firn = thinning == 1.

    sigma18 = np.zeros_like(depth, dtype=float)
    D0_18 = 9.13*1e-4 #m2.sec-1
    D0_18 = np.ones(np.shape(depth), dtype=float) * D0_18
    if np.sum(mask_firn) > 0:
        D0_18[mask_firn] = 0
    Q_18 = 59.820e3 # J.mol−1
    R = 8.314 # J.mol-1.K-1

    D_18 = D0_18*np.exp(-Q_18/(R*T))

    sigmaD = np.zeros_like(depth, dtype=float)
    D0_D = 9.13*1e-4 #m2.sec-1
    D0_D = np.ones(np.shape(depth), dtype=float) * D0_D
    if np.sum(mask_firn) > 0:
        D0_D[mask_firn] = 0
    Q_D = 59.820e3 # J.mol−1
    R = 8.314 # J.mol-1.K-1

    D_D = D0_18*np.exp(-Q_D/(R*T))

    for i in range(len(thinning)):
        # Calcul de la somme pondérée par dt
        sum_term = np.nansum(2 * D_18[:i + 1] * thinning[:i + 1] ** (-2) * dt[:i + 1])
        # Calcul de sigma18[i]
        sigma18[i] = np.sqrt(thinning[i] ** 2 * sum_term)

        # Calcul de la somme pondérée par dt
        sum_term = np.nansum(2 * D_D[:i + 1] * thinning[:i + 1] ** (-2) * dt[:i + 1])
        # Calcul de sigma18[i]
        sigmaD[i] = np.sqrt(thinning[i] ** 2 * sum_term)

    return sigma18, sigmaD