import numpy as np
import glacio_psm.init_snowpack as snow_pack

def DensityHL_1D(depth, rho, temp, accu):

    # Constants
    kRhoIce = 916.8  # Density of ice [kg/m^3]
    kRhoW = 997  # Density of water [kg/m^3]
    kR = 8.314478  # Gas constant [J/(K * mol)]

    # Critical density of point between settling and creep-dominated stages
    kRhoC = 550

    # Herron-Langway Arrhenius rate constants
    k0 = 11 * np.exp(-10160 / (kR * temp))
    k1 = 575 * np.exp(-21400 / (kR * temp))

    # Rate constants for time-dependent densification
    A = accu / kRhoW
    c0 = k0 * A
    c1 = k1 * np.sqrt(A)

    # Rate constants for depth-dependent steady-state densification
    d0 = c0 / accu
    d1 = c1 / accu

    facr0 = rho / (kRhoIce - rho)
    facrc = kRhoC / (kRhoIce - kRhoC)

    # Critical depth at which density reaches kRhoC
    zc = np.log(facrc / facr0) / (kRhoIce * d0)

    index_upper = depth <= zc
    index_lower = depth > zc

    # Steady-state density profile

    q = np.full(depth.shape, np.nan)

    q[index_upper] = facr0 * np.exp(d0 * kRhoIce * depth[index_upper])
    q[index_lower] = facrc * np.exp(d1 * kRhoIce * (depth[index_lower] - zc))

    rho_prof = kRhoIce * (q / (1 + q))

    # ================ Jusqu'ici tout va bien (en tous cas, les tailles)

    # Time when critical depth is reached

    tmp = (kRhoIce - rho) / (kRhoIce - kRhoC)
    tc = np.log(tmp) / c0

    # tc = np.full(depth.shape, np.log(tmp) / c0)

    # Steady-state time - water-equivalent depth relation
    # t = np.full(len(depth), np.nan)
    t = np.full(depth.shape, np.nan)

    tmp = (kRhoIce - rho) / (kRhoIce - rho_prof[index_upper])
    t[index_upper] = np.log(tmp) / c0
    tmp = (kRhoIce - kRhoC) / (kRhoIce - rho_prof[index_lower])
    t[index_lower] = np.log(tmp) / c1 + tc

    depthwe = A * t

    return depthwe, rho_prof
    
def DensityHL_we(depthwe, rho, Tmean, accu):
    # Just a wrapper for fm.densityHL that takes as input depth in mmwe and returns depth in snow
    # There are probably more efficient ways to proceed...
    # (inverse equations and do the computation the other way around, todo some time later)

    depthsnow_uncompacted = depthwe * 997 / rho  # water depth is converted to uncompacted snow depth with the convertion factor 1000/rho
    # this uncompacted snow depth will overshoot the actual depth
    # this gives us an upperbound on the range over which to compute HerronLangway density profile

    depthwe_HL, rhod = DensityHL_1D(depthsnow_uncompacted, rho, Tmean, accu)  # on calcule HL et la profondeur en we

    depthsnow = np.interp(depthwe, depthwe_HL, depthsnow_uncompacted)
    rhod = np.interp(depthwe, depthwe_HL, rhod)

    return depthsnow, rhod

def Density_from_Snowpack(depthwe, surf_temp_mean, rho_surface,param_logaccu):

    init_logaccu = snow_pack.init_logaccu(surf_temp_mean, param_logaccu)

    depth_sunc = depthwe * 997 / rho_surface  # depth snow uncompacted

    rho_z = snow_pack.init_snowdensity(depth_sunc[1:],
                               surf_temp_mean,
                               init_logaccu,
                               rho_surface)

    depth_os = np.cumsum(np.diff(depth_sunc) / 997 * rho_z)
    depth_os = np.concatenate([[0],depth_os])

    rho_z = snow_pack.init_snowdensity(depth_sunc,
                                       surf_temp_mean,
                                       init_logaccu,
                                       rho_surface)

    depth_snow = np.interp(depthwe, depth_os, depth_sunc)
    rhod = np.interp(depthwe, depth_os, rho_z)


    return depth_snow, rhod

def Density_from_rho_poly(depthwe, rho_poly):

    rhosurf = np.polyval(rho_poly, 0)
    depth_sunc = depthwe * 997 / rhosurf  # depth snow uncompacted

    depth_os = np.cumsum(np.diff(depth_sunc) / 997 * np.polyval(rho_poly, depth_sunc[1:]))
    depth_os = np.concatenate([[0],depth_os])

    rhod = np.interp(depthwe, depth_os, np.polyval(rho_poly, depth_sunc))
    depth_snow = np.interp(depthwe, depth_os, depth_sunc)

    return depth_snow, rhod