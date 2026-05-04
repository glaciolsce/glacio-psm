import numpy as np
import src.init_snowpack as snow_pack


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
    D0 = 9.13 #cm2.sec-1
    D0 = np.ones(np.shape(depth), dtype=float) * D0
    if np.sum(mask_firn) > 0:
        D0[mask_firn] = 0
    Q = 59.820e3 # J.mol−1
    R = 8.314 # J.mol-1.K-1

    D = D0*np.exp(-Q/(R*T))

    for i in range(len(thinning)):
        # Calcul de la somme pondérée par dt
        sum_term = np.nansum(2 * D[:i + 1] * thinning[:i + 1] ** (-2) * dt[:i + 1])
        # Calcul de sigma18[i]
        sigma18[i] = np.sqrt(thinning[i] ** 2 * sum_term)

    return sigma18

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

    # TODO CAa : replace by array function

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



# Depthsnow_rho(depthwe,rho_pol):
#
#      # rho_pol polynomial of density in __snow depth__
#      # input water equivalent depth
#
#      rhosurf = rho_pol(0)
#
#      dz = np.diff(depthwe)[0]*1000/rhosurf # dz neige non compacté
#
#      #1 determine the we->snow function
#      depth_sunc = depthwe*1000/rhosurf # depth snow uncompacted
#      rho = 1/2*(rho_pol(depth_sunc[:-1])+rho_pol(depth_sunc[1:]))
#
#      depthwe_os = np.concatenate([[0],np.cumsum(dz*rho/997)]) # depthwe
#
#      depth_snow = np.interp(depthwe, depthwe_os,depth_sunc)
#
#      return depth_snow, rho_pol(depth_snow)

def stratigraphic_noise(d18O_interp, noise_scale, noise_level, rho_surface, depthwe):
    # Calcul de l'écart-type et de la moyenne en ignorant les NaN
    sig_d18O = np.nanstd(d18O_interp)
    m_d18O = np.nanmean(d18O_interp)

    noise_scale_we = noise_scale * rho_surface / 997

    # Génération du bruit blanc dépendant de noise_scale
    wn18Oc = np.random.randn(int(np.ceil(len(d18O_interp) / noise_scale_we)))

    wn18O = np.repeat(wn18Oc, int(noise_scale_we))

    # Ajustement si la longueur est insuffisante
    if len(wn18O) < len(depthwe):
        wn18O = np.concatenate([
            wn18O,
            np.random.randn(len(depthwe) - len(wn18O))
        ])

    # Ajout du bruit à la série d18O
    d18O_interp = np.sqrt(1 - noise_level) * d18O_interp + np.sqrt(noise_level) * sig_d18O * wn18O

    # Normalisation pour garder le même écart-type
    d18O_interp = d18O_interp / np.nanstd(d18O_interp) * sig_d18O

    # Centrage pour retrouver la moyenne originale
    d18O_interp = d18O_interp - np.nanmean(d18O_interp) + m_d18O

    return d18O_interp



