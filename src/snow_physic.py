import numpy as np
# from fontTools.misc.cython import returns
import src.init_snowpack as snow_pack
import scipy
import src.isotopes
# from src.utils.resampling import d18O, dD


def Diffusionlength_1D(depth, rho, temp, sp, accu):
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

def Diffusionlength_ice(depth, thinning, T, dt):
    # T in (K)

    mask_firn = thinning == 1.

    sigma18 = np.zeros_like(depth, dtype=float)
    D0_18 = 9.13 #cm2.sec-1
    D0_18 = np.ones(np.shape(depth), dtype=float) * D0_18
    if np.sum(mask_firn) > 0:
        D0_18[mask_firn] = 0
    Q_18 = 59.820e3 # J.mol−1
    R = 8.314 # J.mol-1.K-1

    D_18 = D0_18*np.exp(-Q_18/(R*T))

    sigmaD = np.zeros_like(depth, dtype=float)
    D0_D = 9.13 #cm2.sec-1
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

def thinning_basic(depth_even):
    H = np.max(depth_even)
    tA = depth_even
    thining = H * (1 - np.exp(-tA / H)) / depth_even
    return thining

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

def Diffuse_record_1D(dX, sigma, reso):
    # dX = d18O_interp.isel(x=X, y=Y)
    # sigma = sigma18[:, Y, X]
    # reso = 0.1

    # Scale the diffusion length according to the resolution of the record.
    sigma = sigma / reso

    dX_diff = np.full(dX.shape, np.nan)
    # dX_diff = np.full(dX.shape, np.nan)
    if ~np.isnan(np.nanmean(dX[:])):

        # Trouver les indices des éléments non-NaN
        non_nan_indices = np.where(~np.isnan(dX))[0]

        # Trouver les indices de début et de fin de la séquence continue
        start_index = non_nan_indices[0]
        end_index = non_nan_indices[-1]

        # Extraire la partie continue du vecteur
        dX = dX[start_index:end_index]
        sigma = sigma[start_index:end_index]

        # dX = np.concatenate((dX, np.tile(np.nanmean(dX), (10 * np.floor(np.nanmax(sigma)), 1))[:, 0])) # Version upto 22/04/24
        # dX = np.array([dX.T, np.tile(np.nanmean(dX), (10 * int(np.floor(np.max(sigma))), 1))]).T #new from Chat GPT
        dX = np.concatenate((dX, np.squeeze(np.tile(np.nanmean(dX), (10 * int(np.floor(np.nanmax(sigma))), 1)))), 0)

        for i in range(sigma.shape[0]):
            # if ~np.isnan(sigma[i]) and ~np.isnan(dX[i]):
            imax = int(np.ceil(5 * sigma[i]))
            ran = np.arange(i - imax, i + imax + 1)
            # ran = list(range(i - imax, i + imax + 1))
            ran = ran[ran > 0]

#ici on vire les nan du kernel
            rec = dX[ran]
            ind_nan = np.isnan(rec)
            ran = ran[~ind_nan]

            relran = i - ran

            kernel = np.exp(- (relran ** 2.0) / (2.0 * sigma[i] ** 2.0))
            kernel = kernel / np.sum(kernel)
            rec = dX[ran]
            dX_diff[start_index + i] = np.sum(rec * kernel)

    return dX_diff

def Diffusivity(rho, temp, sp):
    # Set physical constants
    kR = 8.314478  # Gas constant (J/(K * mol))
    kM = 18.02e-3  # molar weight of H2O molecule (kg/mol)
    kP0 = 1013.25  # standard atmospheric pressure (mbar)
    kRhoIce = 920  # density of ice (kg/m3)

    # Saturation vapour pressure over ice (Pa)
    psat = GoffGratch(temp, 'ice')

    # Tortuosity constant
    b = 1.3

    alpha18 = Frac_eq('Maj', '18', temp)  # 'Maj' for Majoube and Merlivat formulaes
    alphaD = Frac_eq('Maj', 'D', temp)  # 'El' for Ellehoj estimations

    # Water vapour diffusivity in air (m^2 s^-1)
    Da = 2.11e-5 * (temp / 273.15) ** 1.94 * (kP0 / sp)

    del sp

    Da18 = Da / 1.0285
    DaD = Da / 1.0251

    del Da

    # Calculate tortuosity
    invtau = np.full(rho.shape, np.nan)

    index = rho <= kRhoIce / np.sqrt(b)
    invtau[index] = 1 - (b * (rho[index] / kRhoIce) ** 2)

    invtau[np.invert(index)] = 0

    # for i in range(rho.size):
    #     if rho <= kRhoIce / np.sqrt(b):
    #         invtau = 1 - b * (rho / kRhoIce)**2

    # Firn isotope diffusivity in cm^2 s^-1
    D18 = (kM * psat * invtau * Da18 * (1 / rho - 1 / kRhoIce)) / (kR * temp * alpha18) * 1e4
    DD = (kM * psat * invtau * DaD * (1 / rho - 1 / kRhoIce)) / (kR * temp * alphaD) * 1e4

    return D18, DD

def kdiff(model,iso,n):
    if iso =='18O':
        return 1-(Diff_ratio_air(model,iso))**n
    if iso =='D':
        return 1-(Diff_ratio_air(model,iso))**n

def Diff_ratio_air(model, iso):
    # returns Di/D for some isotopic species

    if model == 'Merlivat':  # From Merlivat 1978
        if iso == '18O':
            diff_ratio = 0.9755
        if iso == 'D':
            diff_ratio = 0.9723

    if model == 'Cappa':  # as used in Cappa 2003

        if iso == '18O':
            diff_ratio = 0.969
        if iso == 'D':
            diff_ratio = 0.984

    return diff_ratio

def GoffGratch(TA, type):
    # Calcul de Pression de vapeur saturante (Pa) par rapport au solide,
    # d'après la relation de Goff and Gratch.

    # TA : temperature de l'air en K
    # type : 'ice' ou 'liq'

    if type == 'ice':
        PsatO = 6.1173  # en hPa, Pression de vapeur saturante par rapport à la glace à To=273.15 K
        logPsat = -9.09718 * (273.15 / TA - 1) - 3.56654 * np.log10(273.15 / TA) + 0.876793 * (
                1 - TA / 273.15) + np.log10(PsatO)
    elif type == 'liq':
        Psat0 = 1013.25  # en hPa 'steam-point' pressure at 1atm, T=373.15K
        logPsat = -7.90298 * (373.16 / TA - 1) + 5.02808 * np.log10(373.16 / TA) - 1.3816 * 10 ** (-7) * (
                10 ** (11.344 * (1 - TA / 373.16)) - 1) \
                  + 8.1328 * 10 ** (-3) * (10 ** (-3.49149 * (373.16 / TA - 1)) - 1) + np.log10(Psat0)
    else:
        raise ValueError("Type invalide. Utilisez 'ice' ou 'liq'.")

    Psat = 10 ** logPsat * 100

    return Psat

def Frac_eq(type, iso, T):
    if type == 'Maj':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Majoube 1971
            alpha = np.exp(11.839 / (T + 273.15) - 28.224 * 10 ** (-3))
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Merlivat et Nief 1967 repris par Majoube 1971
            alpha = np.exp(16288 / (T + 273.15) ** 2 - 9.34 * 10 ** (-2))
        else:
            raise ValueError("Isotope invalide. Utilisez '18' ou 'D'.")
    elif type == 'El':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Ellehoj 2013
            alpha = np.exp(0.0831 - 49.192 / (T + 273.15) + 8312.5 / (T + 273.15) ** 2)
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Ellehoj 2013
            alpha = np.exp(0.2133 - 203.10 / (T + 273.15) + 48888 / (T + 273.15) ** 2) - 0.02
        else:
            raise ValueError("Isotope invalide. Utilisez '18' ou 'D'.")
    else:
        raise ValueError("Type invalide. Utilisez 'Maj' ou 'El'.")

    return alpha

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

def Density_from_Snowpack(depthwe, temp_mean, init_logaccu, rho_surface):

    depth_sunc = depthwe * 997 / rho_surface  # depth snow uncompacted

    rho_z = snow_pack.init_snowdensity(depth_sunc[1:],
                               temp_mean,
                               init_logaccu,
                               rho_surface)

    depth_os = np.cumsum(np.diff(depth_sunc) / 997 * rho_z)
    depth_os = np.concatenate([[0],depth_os])

    rho_z = snow_pack.init_snowdensity(depth_sunc,
                                       temp_mean,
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


#===============================================================================================
#SUBLIMATION AND METAMORPHISM:
#===============================================================================================


def Dv(T, P=2 / 3):
    # eq 19 in Johnsen 2000
    # in cm2 s−1 , where T is absolute temperature, P the ambient pressure (atm)
    # in m2 s-1 -> 10**(-4) factor

    P0 = 1
    T0 = 273.15

    return 0.211 * (T / T0) ** (1.94) * (P0 / P) * 1e-4


def Deff(T, rho):
    rhoice = 917

    Deff = Dv(T) * (3 / 2 * (1 - rho / rhoice) - 1 / 2)

    # Deff = Deff

    return Deff


def Cv(T):
    Cv0 = 2.173 * 1e-3
    Rv = 462
    Lsub = 2.6 * 1e9
    rhoice = 917
    T0 = 273.16

    return Cv0 * np.exp(Lsub / Rv / rhoice * (1 / T0 - 1 / T))


# pack everything in functions
def initialize_vapor(tprofile, R18Osnow, RDsnow, alphamodel='Maj'):
    # get vapor concentration of and isotope concentrations
    # based on the temperature and isotopic profile of the firn matrix

    alphaeq18O = isotopes.Frac_eq(alphamodel, '18', tprofile - 273.15)  # time vector, forward in time
    alphaeqD = isotopes.Frac_eq(alphamodel, 'D', tprofile - 273.15)  # time vector, forward in time

    R18Ovap = R18Osnow / alphaeq18O
    RDvap = RDsnow / alphaeqD

    cv = Cv(tprofile)  # vapor concentration in cell

    cv18O = R18Ovap * cv
    cvD = RDvap * cv

    return cv, cv18O, cvD


def get_flux(cv, Deff, dz, dt=3600):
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


def get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    # compute all the change of mass in the vapor

    # here alphamodel is very important: it determines the isotopic ratio of the interstitial vapor
    # which dictates the isotopic flux
    cv, cv18O, cvD = initialize_vapor(tprofile, R18Osnow, RDsnow, alphamodel)

    k18 = kdiff('Cappa', '18O', ndiff)
    kD = kdiff('Cappa', 'D', ndiff)

    alphaeq18O = Frac_eq(alphamodel, '18', tprofile - 273.15)
    alphaeqD = Frac_eq(alphamodel, 'D', tprofile - 273.15)

    tprofilemid = (tprofile[1:] + tprofile[:-1]) / 2
    rhomid = (rho[1:] + rho[:-1]) / 2

    deff = Deff(tprofilemid, rhomid)

    deltacv = get_flux(cv, deff, dz, dt)
    deltacv18O = get_flux(cv18O, (1. - k18) * deff, dz, dt)
    deltacvD = get_flux(cvD, (1. - kD) * deff, dz, dt)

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


def meta_step(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    mvapexcess, R18Ovapexcess, RDvapexcess = get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt, vapscheme, ndiff,
                                                           alphamodel)

    Msnow0 = rho * dz
    # mvapini = cv1*dz*(1-rho1/rhoice) # in units of kg/m2
    # Msnow = Msnow0 - mvapini

    Msnowfinal = Msnow0 + mvapexcess

    R18Osnowfinal = (R18Osnow * Msnow0 + mvapexcess * R18Ovapexcess) / Msnowfinal

    RDsnowfinal = (RDsnow * Msnow0 + mvapexcess * RDvapexcess) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal, mvapexcess


##################
# SUBLIMATION NOUVELLE VERSION PLUS COMPACTE# sublimation

def get_vapor_flux_Riso(R18Osnow, RDsnow, tatm, R18Ovap, RDvap, h=0.8, ndiff=0.4, alphamodel='Maj'):
    k18O = kdiff('Cappa', '18O', ndiff)
    kD = kdiff('Cappa', 'D', ndiff)

    alphaeq18O = Frac_eq(alphamodel, '18', tatm - 273.15)
    alphaeqD = Frac_eq(alphamodel, 'D', tatm - 273.15)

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


# we should repack the sublimation step as we did for the metamorphism:
# deltaD and delta18O together and also update mass inside the step
# + work in density

def sublimation_step(rho, R18Osnow, RDsnow, tatm, TE, dz, R18Ovap=None, RDvap=None, ndiff=0.4, alphamodel='Maj',
                         h=0.8):
    # TE = evap * dt which is why this loop doesn't take dt as input

    # spec = 18O or D
    # R = isotopes vs depth at step i
    # TE = evaporation profile at step i (sum(TE) = te[i] total evaporation at step i in the model)
    # M = mass vs depth at stempep i
    # alphaeq = equilibrium fractionation coefficient at surface
    # k = diffusion ratio coefficient

    if np.max(TE / dz > rho) > 0:
        print('warning, evaporation exceeded snow layer content')

    Msnow0 = rho * dz

    R18Osf, RDsf = get_vapor_flux_Riso(R18Osnow, RDsnow, tatm, R18Ovap, RDvap, h, ndiff, alphamodel)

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


def Diffuse_record_1D_noloop(dX, sigma, reso, N=5):
    assert dX.dtype == sigma.dtype

    sigma = sigma/reso # meter to unitless

    dtype = dX.dtype

    n = len(dX)

    imax = int(N * max(sigma))

    relran = np.arange(-imax, imax + 1, dtype=dtype)

    sigma = np.where(sigma == 0, np.nan, sigma)  # ignore lines with sigma = 0 to avoid 1/0 error.

    ker = np.exp(- 1 / (2.0 * sigma[:, np.newaxis] ** 2) * (relran[np.newaxis, :] ** 2))

    z = np.zeros(imax, dtype=dtype)
    m = np.full(imax, np.nanmean(dX))
    # dY = np.concatenate([z,dX,z]) # zeros is just a fill value, there values are ignored by the kernel
    dY = np.concatenate([z, dX, m])  # add mean of right end -> approx. diffusion to below

    # dXX = np.full((n,2*imax+1),0.)
    # for i in range(n):
    #    dXX[i] = dY[i:i+2*imax+1]
    dXX = np.lib.stride_tricks.sliding_window_view(dY, 2 * imax + 1)

    # manage edge effects in kernel
    for i in range(0, imax):
        ker[i, :imax - i] = 0  # equivalent of the ran>0 step, to avoid dividing by a kernel too big at the TOP
        # ker[n-i-1,-imax+i:] = 0 #equivalent of the ran<n step, to avoid dividing by a kernel too big at the BOTTOM  # comment this if you are simulating diffusion from below

    norm = np.sum(ker, axis=1)

    dX_diff = np.sum(dXX * ker, axis=1) / norm

    dX_diff = np.where(sigma == 0, dX, dX_diff)  # where sigma is zero, just restore the initial value

    return dX_diff


# analytic t profile
def get_tanalytic(tsurf, dt, D):
    # tsurf: time series of surface temperature
    # dt: timestep in seconds
    # D: diffusivity in m2/s
    # this function is called once at the beginning for the VFC call

    # computes the fourier transform of the temperature time series
    # extracts the 4 coefficients of yearly, 6monthly 4monthly cycles and daily cycle

    N = len(tsurf)

    T = dt

    xf = scipy.fft.fftfreq(N, T)

    yf = scipy.fft.fft(tsurf)

    # plt.loglog(xf[:N//2], 2.0/N * np.abs(yf[0:N//2]),alpha=.2)

    # m = [0,  21,   42  , 63 ,7670]

    # get indices of yearly, 6monthly 4monthly and daily cycles
    if dt <= 6 * 3600:  # if timestep are 6-hourly (or lower):
        counts = [0, 1, 2, 3, 365.25]
    else:
        # don't try to extract a daily cycle if the resolution is only daily...
        counts = [0, 1, 2, 3]

    m = [np.argmin(np.abs(xf * 24 * 365.25 * 3600 - count)) for count in counts]

    aacst = np.abs(yf[0]) / N  # constant coefficient
    ww = [2 * np.pi * xf[mi] for mi in m[1:]]  # frequencies
    aa = [2 * np.real(yf[mi]) / N for mi in m[1:]]  # real part of fourier coeffs
    aaim = [2 * np.imag(yf[mi]) / N for mi in m[1:]]  # imaginary part of fourier coeffs
    dd = [np.sqrt(2 * D / wwi) for wwi in ww]  # skin temperature width

    print(np.concatenate([['inf'], np.round(1 / xf[m][1:] / 24 / 3600, 2)]))
    print(dd)

    # define a function from these coefficients:
    def Tanalytic(zz, ti, zmin=0):
        tt = ti * dt
        # zz and tt can both be either float, 1D or 2D arrays (meshgrids)
        # tt should be given in multiples of dt, since index 0 of timeseries
        # temperature profiles of the 4 harmonics
        return (aacst + np.sum(np.array(
            [np.exp(-zz / dd[i]) * (aa[i] * np.cos(ww[i] * tt - zz / dd[i]) - aaim[i] * np.sin(ww[i] * tt - zz * dd[i]))
             for i in range(4)]), axis=0))

    def Tanalytic_and_surface(zz, ti, zmin):
        tt = ti * dt
        # temperature profile
        # linear interpolation with surface until zmin and then tanalytic
        # suggested value is the depth of the daily cycle (around 8-9cm)
        # in the future, an exponential penetration should be used instead of a lienar fit
        return (zz < zmin) * ((zz / zmin) * (Tanalytic(zmin, ti) - tsurf[ti]) + tsurf[ti]) + (zz >= zmin) * Tanalytic(
            zz, ti)

    return Tanalytic, Tanalytic_and_surface


def sublimation_metamorphism(d18O,
                             dD,
                             rho,
                             depth,
                             time_evap,
                             surf_temp,
                             depth_raw_snow_uncompacted,
                             evap_flux,
                             metamorphism=True):
    # we go through the timeloop in isotopic ratios
    R_18O = src.isotopes.delta_to_R(d18O, '18O')
    R_D = src.isotopes.delta_to_R(dD, 'D')

    dt = np.diff(time_evap)[0]
    res = np.mean(np.diff(depth))

    # get position of depth of day i in the equidistant array
    # notice the inversion here again because we are running forward in time and depth_raw was flipped
    # (everything would be more natural in reversed "elevation" scale, maybe..
    surfind = np.digitize(depth_raw_snow_uncompacted[::-1], depth)

    ##!!! the meat

    minind = np.argmax(
        surfind < len(depth))  # before this index, nothing as build up, we would manipulate empty arrays

    #TODO: Calonne et al., 2014 thermal diffusivity of snow
    D = 7.5 / 3600 / 24 / 365.25  # 7.5m2/year thermal diffusivity IN SNOW DEPTH EQUIVALENT in seconds
    Tanalytic, Tanalytic_and_surface = get_tanalytic(surf_temp, dt, D) #dt  en sec.
    #phi0 = 0 no need for phasing here

    meta_window = 2.  # start with 30 centimeters
    meta_depth_array = np.arange(0, meta_window, res)
    meta_depth_e = int(np.ceil(meta_window / res))

    # sublimation depth

    subl_depth = 4e-2  # 5 centimeters
    subl_window = 5 * subl_depth

    subl_depth_array = np.arange(0, subl_window, res)
    weight = sublimation_profile(subl_depth_array, subl_depth, sublprofile='exponential')
    subl_depth_e = int(np.ceil(subl_window / res))

        ## TIMELOOP
    for i in range(minind, len(time_evap)):
        # for i in tqdm(range(minind,100000)):

        surfindi = surfind[i]

        ### !!! SUBLIMATION ZONE !!!
        sublsli = slice(surfindi, surfindi + subl_depth_e)

        R18Oi = R_18O[sublsli]
        RDi = R_D[sublsli]
        rhoi = rho[sublsli]

        TEi = evap_flux[i] * weight
        TEi = TEi[:len(rhoi)]  # truncate TEi for the bottom part

        rhoi, R18Oi, RDi = sublimation_step(rhoi, R18Oi, RDi, surf_temp[i], TEi, res, R18Ovap=None, RDvap=None,
                                                ndiff=0.4,
                                                alphamodel='Maj',
                                                h=0.8)

        R_18O[sublsli] = R18Oi

        R_D[sublsli] = RDi

        rho[sublsli] = rhoi

        ### !!! METAMORPHISM ZONE !!!
    #TODO: what input for metamorphism ? hourly data not realistic. daily amplitude of temperature cycle ?
        if metamorphism == True:
            sigma18 = 2 * np.ones(len(d18O))
            d18O = Diffuse_record_1D(d18O, sigma18 / 100, res)

        # post timeloop
        # revert back to delta values... if you prefer this
        d18O = src.isotopes.R_to_delta(R_18O, '18O')
        dD = src.isotopes.R_to_delta(R_D, 'D')

    return d18O, dD, rho

def densification(time,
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

    if rho_profil is None:
        # RHO modélisé => ajouter modification dûes au metamorphism
        if rho_profil_model == 'HL':
            print('HL')
            depth_snow, rho = DensityHL_we(depthwe, rho_surf_mean, surf_temp_mean,
                                                   mean_accu)  # depth snow is just the mapping from we to snow,  not equidistant yet
        elif rho_profil_model == 'Snowpack':

            snowpack_init = snow_pack.init_logaccu(surf_temp_mean, param_logaccu)

            depth_snow, rho = Density_from_Snowpack(depthwe, surf_temp_mean - 273.15, snowpack_init,
                                                            rho_surf_mean)

        # depth_snow output from the models is not equidistant
        # now make it equidistant

        depth_bins = np.arange(0, np.nanmax(depth_snow) + res,
                               res)  # * rho_anomaly # now we are in 1mm resolution in SNOW
        # TODO: A verifier l'impact de l'anomaie de densité intoduite.

        # we now regroup the array according to snow depth in an even grid
        # note that isotopes delta values are properly averaged here since each point on the water equivalent grid represents the same mass

        # d18O_even = scipy.stats.binned_statistic(depth_snow, d18O_interp, bins=depth_bins)[0]
        # dD_even = scipy.stats.binned_statistic(depth_snow, dD_interp, bins=depth_bins)[0]
        # time_even = scipy.stats.binned_statistic(depth_snow, time_interp, bins=depth_bins)[0]
        # rho_even = scipy.stats.binned_statistic(depth_snow, rhod, bins=depth_bins)[0]

        # depth_even = depth_bins[
        #    :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    else:  # we apply a polynomial model of densification
        rho_profil[-1] = rho_surf_mean
        depth_snow, rhod = Density_from_rho_poly(depthwe, rho_profil)

    depth_bins = np.arange(0, np.nanmax(depth_snow) + res, res)  # now we are in 1mm resolution in SNOW

    d18O = scipy.stats.binned_statistic(depth_snow, d18O, bins=depth_bins)[0]
    dD = scipy.stats.binned_statistic(depth_snow, dD, bins=depth_bins)[0]
    time = scipy.stats.binned_statistic(depth_snow, time, bins=depth_bins)[0]
    rho = scipy.stats.binned_statistic(depth_snow, rho, bins=depth_bins)[0]

    depth = depth_bins[
        :-1]  # bin edges for scipy.binned_statistics have one more value than the target detph array

    # cleaning
    mask_nan = ~np.isnan(time)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    time = time[mask_nan]
    rho = rho[mask_nan]
    depth = depth[mask_nan]

    return time, depth, d18O, dD, rho

def thinning(time,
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

            borehole_temperature = np.ones(np.shape(thinning), dtype=float) * (surf_temp_mean)

    except:
        thinning = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.thinning,
                                              kind='linear', bounds_error=False,
                                              fill_value="nan")(depth)
        borehole_temperature = scipy.interpolate.interp1d(thinning_profil.depth, thinning_profil.temperature,
                                                          kind='linear', bounds_error=False,
                                                          fill_value="nan")(depth) + 273.15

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
    time = scipy.stats.binned_statistic(depth_thinned, time, bins=depth_bins)[0]
    rho = scipy.stats.binned_statistic(depth_thinned, rho, bins=depth_bins)[0]

    # cleaning
    mask_nan = ~np.isnan(time)
    d18O = d18O[mask_nan]
    dD = dD[mask_nan]
    time = time[mask_nan]
    rho = rho[mask_nan]
    depth = depth[mask_nan]
    thinning = thinning[mask_nan]
    borehole_temperature = borehole_temperature[mask_nan]

    return time, depth, d18O, dD, rho, thinning, borehole_temperature

def diffusion_length(depth,
                     time,
                     rho,
                     surf_temp_mean,
                     mean_accu,
                     sp,
                     thinning,
                     borehole_temperature,
                     ):

    sp = np.mean(sp)
    sigma18_firn, sigmaD_firn = Diffusionlength_1D(depth, rho, surf_temp_mean, sp, mean_accu)
    ind_firn = ~np.isnan(sigma18_firn)
    sigma18_firn_bottom = sigma18_firn[ind_firn][-1]
    sigma18_firn[~ind_firn] = sigma18_firn_bottom  # sigma_firn will then decrease because of the thinning

    sigmaD_firn_bottom = sigmaD_firn[ind_firn][-1]
    sigmaD_firn[~ind_firn] = sigmaD_firn_bottom  # sigma_firn will then decrease because of the thinning

    # icediffusion
    dt = np.abs(np.diff(time))
    dt = np.concatenate([[0], dt])
    sigma18_ice, sigmaD_ice = Diffusionlength_ice(depth, thinning, borehole_temperature, dt)

    # total diffusion
    sigma18 = np.sqrt((sigma18_firn * thinning) ** 2 + (sigma18_ice) ** 2)
    sigmaD = np.sqrt((sigmaD_firn * thinning) ** 2 + (sigmaD_ice) ** 2)

    return sigma18, sigmaD