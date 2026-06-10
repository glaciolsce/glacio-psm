import numpy as np
import src.init_snowpack as snow_pack
import scipy
import src.isotopes as iso


def Diffusionlength_1D_cleaned_new(depth, rho, tfirn, sp, accu):

    # this version lets you calculate the diffusion length based on mean tfirn 

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    
    dz = np.diff(depth) # depth increments (in snow depth)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds

    # Calculation of the diffusivity

    D18,DD,D17 = Diffusivity_new(rhomid, tfirn, sp)

    sigma18 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*DD*dt))])
    
    sigma17 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D17*dt))])

    return sigma18, sigmaD,sigma17

def Diffusionlength_1D_cleaned(depth, rho, tfirn, sp, accu):

    # this version lets you calculate the diffusion length based on mean tfirn 

    # dz = np.concatenate((np.diff(depth), np.mean(np.diff(depth))))  # Depth increments in (m), extended with the mean depth increment
    
    dz = np.diff(depth) # depth increments (in snow depth)
    
    rhomid = (rho[1:]+rho[:-1])/2
    
    dt = dz*rhomid/accu # "timescale accounting for densification" = time spent by a parcel at a given depth
    dt = dt* 365.25 * 24 * 3600 # Convert from years to seconds

    # Calculation of the diffusivity

    D18,DD = Diffusivity(rhomid, tfirn, sp)

    sigma18 = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rhomid**(-2)*np.cumsum(2*rhomid**2*DD*dt))])
    
    return sigma18, sigmaD

def Diffusionlength_along_trajectory(rho,tfirn_1D,dt,sp):
    
    # for a given archival trajectory, rho and temp are the temperature and density time series of the snow parcel at time t
    
    D18,DD,D17 = Diffusivity_new(rho, tfirn_1D, sp)
    
    sigma18 = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*D18*dt))])

    sigmaD = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*DD*dt))])
    
    sigma17 = np.concatenate([[0.],np.sqrt(rho**(-2)*np.cumsum(2*rho**2*D17*dt))])

    return sigma18,sigmaD,sigma17

def Diffusionlength_1D_seasonal(depth, rho, Tfirn , sp, accu):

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
        sigma18,sigmaD,sigma17 = Diffusionlength_along_trajectory(rhomid,tfirn_1d,dt,sp)
        
        out.append([sigma18,sigmaD,sigma17])

    sigma18,sigmaD,sigma17 = np.nanmean(np.array(out),axis=0)
    
    return sigma18, sigmaD,sigma17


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

def Diffuse_record_OLD(dX, sigma,reso):

    sigma = sigma/reso
    # a gaussian running window that works with variable lengths :-)

    # sigma_e should be given in index size

    n = len(dX);

    #Scale the diffusion length according to the resolution of the record. 
    #sigma = sigma/res;
    #sigma = sigma_e
    
    dX_diff = np.full(n,np.nan);

    # this is just a running window with varying kernel size
    # -> could be reimplemented with matrix operations
    for i in range(n):
        imax = np.ceil(5 * sigma[i]);
        ran = np.array(np.arange((i-imax),(i+imax+1),1),dtype=int);
        ran = ran[np.argwhere(np.logical_and(ran>=0,ran<n))];
        relran = i-ran;
        kernel = np.exp(-(relran)**2./(2.*sigma[i]**2));
        kernel = kernel/np.sum(kernel);
        rec = dX[ran];
        dX_diff[i] = np.nansum(rec*kernel); #<--- j'ai changé np.sum en np.nansum ici

    dX_diff = np.where(sigma == 0, dX, dX_diff)  # where sigma is zero, just restore the initial value

    return dX_diff

def Dv(T, P=650):
    # Water vapour diffusivity in air (m^2 s^-1)
    # eq 19 in Johnsen 2000
    # in cm2 s−1 , where T is absolute temperature, P the ambient pressure (atm)
    # in m2 s-1 -> extra 10**(-4) factor
    
    P0 = 1013.25  # standard atmospheric pressure (mbar)
    T0 = 273.15

    return 2.11e-5 * (T / T0) ** (1.94) * (P0 / P)

def Diffusivity_new(rho, temp, sp):
    # Set physical constants
    R = 8.314478  # Gas constant (J/(K * mol))
    M = 18.02e-3  # molar weight of H2O molecule (kg/mol)
    rhoice = 917  # density of ice (kg/m3)

    # Saturation vapour pressure over ice (Pa)
    psat = GoffGratch(temp, 'ice')

    alphaeq18 = Frac_eq('Maj', '18', temp-273.15)  # 'Maj' or 'El'
    alphaeqD = Frac_eq('Maj', 'D', temp-273.15)  # 'Maj' or 'El'
    alphaeq17 = Frac_eq('Maj', '17', temp-273.15)  # 'Maj' or 'El'

    # Water vapour diffusivity in air (m^2 s^-1)
    Da = Dv(temp,sp)

    Da18 = Da * Diff_ratio_air('Merlivat','18')
    DaD = Da * Diff_ratio_air('Merlivat','D')
    Da17 = Da * Diff_ratio_air('Merlivat','17')

    # Calculate tortuosity
    # Tortuosity constant
    b = 1.3
    invtau = np.full(rho.shape, 0.)
    ind = rho <= rhoice / np.sqrt(b)
    invtau[ind] = 1 - (b * (rho[ind] / rhoice) ** 2)

    # changed unit to m2s-1!!!!
    # Firn isotope diffusivity in m^2 s^-1
    Dfirn18 = (M * psat * invtau * Da18 * (1 / rho - 1 / rhoice)) / (R * temp * alphaeq18)
    DfirnD = (M * psat * invtau * DaD * (1 / rho - 1 / rhoice)) / (R * temp * alphaeqD)
    Dfirn17 = (M * psat * invtau * Da17 * (1 / rho - 1 / rhoice)) / (R * temp * alphaeq17)

    return Dfirn18,DfirnD,Dfirn17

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

    alpha18 = Frac_eq('Maj', '18', temp-273.15)  # 'Maj' for Majoube and Merlivat formulaes
    alphaD = Frac_eq('Maj', 'D', temp-273.15)  # 'El' for Ellehoj estimations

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

    # changed unit to m2s-1!!!!
    # Firn isotope diffusivity in m^2 s^-1
    D18 = (kM * psat * invtau * Da18 * (1 / rho - 1 / kRhoIce)) / (kR * temp * alpha18)
    DD = (kM * psat * invtau * DaD * (1 / rho - 1 / kRhoIce)) / (kR * temp * alphaD)

    return D18, DD

def kdiff(model,iso,n):
    return 1.-(Diff_ratio_air(model,iso))**n

def Diff_ratio_air(model, iso):
    # returns Di/D for some isotopic species
            

    if model == 'Merlivat':  # From Merlivat 1978
        if iso == '18':
            diff_ratio = 0.9755 # = 1/1.0285 in Barkan
        if iso == '17':
            diff_ratio = (0.9755)**(0.5185) # Barkan and Luz kinetic coefficients
        if iso == 'D':
            diff_ratio = 0.9723
            
    if model == 'Cappa':  # as used in Cappa 2003
        if iso == '18':
            diff_ratio = 0.969
        if iso == '17':
            diff_ratio = 0.969**(0.5185)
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

def Frac_eq(model, iso, T):
    if model == 'Maj':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Majoube 1971
            alpha = np.exp(11.839 / (T + 273.15) - 28.224 * 10 ** (-3))
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Merlivat et Nief 1967 repris par Majoube 1971
            alpha = np.exp(16288 / (T + 273.15) ** 2 - 9.34 * 10 ** (-2))
        elif iso =='17':
            # alphaeq17 = alphaeq18**(0.529) de barkan et luz. MC said 0.5286
            alpha = np.exp(0.5286*(11.839 / (T + 273.15) - 28.224 * 10 ** (-3)))
        else:
            raise ValueError("Isotope invalid. Please use '18','17' or 'D'.")
    elif model == 'El':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Ellehoj 2013
            alpha = np.exp(0.0831 - 49.192 / (T + 273.15) + 8312.5 / (T + 273.15) ** 2)
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Ellehoj 2013
            alpha = np.exp(0.2133 - 203.10 / (T + 273.15) + 48888 / (T + 273.15) ** 2)# - 0.02
        elif iso =='17':
            alpha = np.exp(0.5286*(0.0831 - 49.192 / (T + 273.15) + 8312.5 / (T + 273.15) ** 2))
        else:
            raise ValueError("Isotope invalid. Please use '18','17' or 'D'.")
    else:
        raise ValueError("Model invalid. Please use 'Maj' or 'El'.")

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


##########################################################################

# NEW ROUTINES ADRIEN
# NOUVELLES FONCTIONS
### METAMORPHISME


def Deff(T, rho):
    rhoice = 917

    #Deff = Dv(T) * (3 / 2 * (1 - rho / rhoice) - 1 / 2)
    Deff = Dv(T)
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
def initialize_vapor(tprofile, R18Osnow, RDsnow,R17Osnow, alphamodel='Maj'):
    # get vapor concentration of and isotope concentrations
    # based on the temperature and isotopic profile of the firn matrix

    alphaeq18O = Frac_eq(alphamodel, '18', tprofile - 273.15)  # time vector, forward in time
    alphaeqD = Frac_eq(alphamodel, 'D', tprofile - 273.15)  # time vector, forward in time
    alphaeq17O = Frac_eq(alphamodel, '17', tprofile - 273.15)  # time vector, forward in time

    R18Ovap = R18Osnow / alphaeq18O
    RDvap = RDsnow / alphaeqD
    R17Ovap = R17Osnow / alphaeq17O


    cv = Cv(tprofile)  # vapor concentration in cell

    cv18O = R18Ovap * cv
    cvD = RDvap * cv
    cv17O = RDvap * cv

    return cv, cv18O, cvD,cv17O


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


def get_meta_flux3(rho, R18Osnow, RDsnow,R17Osnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    # compute all the change of mass in the vapor

    # here alphamodel is very important: it determines the isotopic ratio of the interstitial vapor
    # which dictates the isotopic flux
    cv, cv18O, cvD,cv17O = initialize_vapor(tprofile, R18Osnow, RDsnow,R17Osnow, alphamodel)

    k18 = kdiff('Cappa', '18', ndiff)
    kD = kdiff('Cappa', 'D', ndiff)
    k17 = kdiff('Cappa', '17',ndiff)

    alphaeq18O = Frac_eq(alphamodel, '18', tprofile - 273.15)
    alphaeqD = Frac_eq(alphamodel, 'D', tprofile - 273.15)
    alphaeq17O = Frac_eq(alphamodel, '17', tprofile - 273.15)

    tprofilemid = (tprofile[1:] + tprofile[:-1]) / 2
    rhomid = (rho[1:] + rho[:-1]) / 2

    deff = Deff(tprofilemid, rhomid)

    deltacv = get_flux(cv, deff, dz, dt)
    deltacv18O = get_flux(cv18O, (1. - k18) * deff, dz, dt)
    deltacvD = get_flux(cvD, (1. - kD) * deff, dz, dt)
    deltacv17O = get_flux(cv17O, (1. - k17) * deff, dz, dt)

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
    R17Ovapexcess = getRvapexcess(R17Osnow, deltacv, deltacv17O, alphaeq17O, vapscheme)

    return mvapexcess, R18Ovapexcess, RDvapexcess,R17Ovapexcess

def get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    # compute all the change of mass in the vapor

    # here alphamodel is very important: it determines the isotopic ratio of the interstitial vapor
    # which dictates the isotopic flux
    cv, cv18O, cvD,_ = initialize_vapor(tprofile, R18Osnow, RDsnow,np.full(RDsnow.shape,0.), alphamodel)

    k18 = kdiff('Cappa', '18', ndiff)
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

def meta_step3(rho, R18Osnow, RDsnow,R17Osnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    
    
    mvapexcess, R18Ovapexcess, RDvapexcess,R17Ovapexcess = get_meta_flux3(rho, R18Osnow, RDsnow,R17Osnow, tprofile, dz, dt, vapscheme, ndiff, alphamodel)

    Msnow0 = rho * dz
    # mvapini = cv1*dz*(1-rho1/rhoice) # in units of kg/m2
    # Msnow = Msnow0 - mvapini

    Msnowfinal = Msnow0 + mvapexcess

    R18Osnowfinal = (R18Osnow * Msnow0 + mvapexcess * R18Ovapexcess) / Msnowfinal

    RDsnowfinal = (RDsnow * Msnow0 + mvapexcess * RDvapexcess) / Msnowfinal

    R17Osnowfinal = (R17Osnow * Msnow0 + mvapexcess * R17Ovapexcess) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal,R17Osnowfinal, mvapexcess


def meta_step(rho, R18Osnow, RDsnow, tprofile, dz, dt=3600, vapscheme='default', ndiff=1., alphamodel='Maj'):
    
    
    mvapexcess, R18Ovapexcess, RDvapexcess = get_meta_flux(rho, R18Osnow, RDsnow, tprofile, dz, dt, vapscheme, ndiff,alphamodel)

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
def get_evap_flux_Riso(R18Osnow, RDsnow, tatm, R18Ovap, RDvap, h=0.8, ndiff=0.4, alphamodel='Maj'):
    k18O = kdiff('Cappa', '18', ndiff)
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

def get_evap_flux_Riso_new(R18Osnow, RDsnow,R17Osnow, tatm, R18Ovap, RDvap,R17Ovap, h=0.8, ndiff=0.4, alphamodel='Maj'):
    
    k18O = kdiff('Cappa', '18', ndiff)
    k17O = kdiff('Cappa', '17', ndiff)
    kD = kdiff('Cappa', 'D', ndiff)

    alphaeq18O = Frac_eq(alphamodel, '18', tatm - 273.15)
    alphaeq17O = Frac_eq(alphamodel, '17', tatm - 273.15)
    alphaeqD = Frac_eq(alphamodel, 'D', tatm - 273.15)

    #if R18Ovap is not None:
    if np.isfinite(R18Ovap):
        #Your regular Craig and Gordon
        R18Osf = (1 - k18O) / (1 - h) * (1 / alphaeq18O * R18Osnow - h * R18Ovap)
    else:
        # closure assumption formula
        R18Osf = 1 / alphaeq18O * (1 - k18O) / (1 - h * k18O) * R18Osnow

    #if RDvap is not None:
    if np.isfinite(RDvap):
        #Craig and Gordon
        RDsf = (1 - kD) / (1 - h) * (1 / alphaeqD * RDsnow - h * RDvap)
    else:
        # closure assumption formula
        RDsf = 1 / alphaeqD * (1 - kD) / (1 - h * kD) * RDsnow
    
    #if R17Ovap is not None: 
    if np.isfinite(R17Ovap):
        #Craig and Gordon
        R17Osf = (1 - k17O) / (1 - h) * (1 / alphaeq17O * R17Osnow - h * R17Ovap)
    else: 
        # closure assumption formula
        R17Osf = 1 / alphaeq17O * (1 - k17O) / (1 - h * k17O) * R17Osnow
        
    # return isotopic composition of sublimation flux
    return R18Osf, RDsf, R17Osf


# we should repack the sublimation step as we did for the metamorphism:
# deltaD and delta18O together and also update mass inside the step
# + work in density

def sublimation_step3(rho, R18Osnow, RDsnow, R17Osnow, tatm, TE, dz, R18Ovap=None, RDvap=None, R17Ovap=None,ndiff=0.4, alphamodel='Maj',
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

    R18Osf, RDsf,R17Osf = get_evap_flux_Riso_new(R18Osnow, RDsnow,R17Osnow, tatm, R18Ovap, RDvap,R17Ovap, h, ndiff, alphamodel)

    Msnowfinal = Msnow0 - TE

    R18Osnowfinal = (Msnow0 * R18Osnow - TE * R18Osf) / Msnowfinal

    RDsnowfinal = (Msnow0 * RDsnow - TE * RDsf) / Msnowfinal

    R17Osnowfinal = (Msnow0 * R17Osnow - TE * R17Osf) / Msnowfinal

    rhofinal = Msnowfinal / dz

    return rhofinal, R18Osnowfinal, RDsnowfinal,R17Osnowfinal
    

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

    R18Osf, RDsf = get_evap_flux_Riso(R18Osnow, RDsnow, tatm, R18Ovap, RDvap, h, ndiff, alphamodel)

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
        weight = np.array(deptharray < subl_depth_m).astype(float)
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


def get_harmonic_coefficients(timeseries,dt,frequencies):

    # a fourier transform + inverse fourier transform calculator
    # that uses the desired frequencies

    N = len(timeseries)
    xf = np.array(scipy.fft.fftfreq(N, dt)) # frequencies in units of per seconds
    yf = np.array(scipy.fft.fft(timeseries))

    if frequencies is None:
        # extract all positive (>0) frequencies
        m = range(1,N//2)
    else:   
        m = [np.argmin(np.abs(xf-freqi)) for freqi in frequencies]

    aacst = np.abs(yf[0])/N # constant coefficient, not multiplied by two
    ww = 2*np.pi*xf[m]# angular frequencies in gradiants per seconds
    # real and imaginary part of fourier coeffs, factor 2 is for the 2*cosine = exp(i)+exp(-i) and division /N is as in a normal ifft
    aare,aaim = 2*np.real(yf[m])/N,2*np.imag(yf[m])/N
    # if you want to check that the transform and inverse transform worked exactly, compare the original time series with
    #(aacst+np.sum(np.array([(aa[i]*np.cos(ww[i]*tt)-aaim[i]*np.sin(ww[i]*tt)) for i in range(len(ww))]),axis=0))

    return ww,aacst,aare,aaim


# analytic t profile
def get_tanalytic(tsurf,dt,D,t0 = None,showdetails=False,):
    
    # tsurf: time series of surface temperature
    # dt: timestep in seconds
    # D: diffusivity in m2/s
    # this function is called once at the beginning for the VFC call
    
    # computes the fourier transform of the (temperature) time series
    # extracts
    # extracts the 4 coefficients of yearly, 6monthly 4monthly cycles and daily cycle
    # if dt is less than 6-hourly, only extracts the seasonal cycle
    
    
    # get indices of yearly, 6monthly 4monthly and daily cycles
    if dt <=6*3600: # if timestep are 6-hourly (or lower):
        freq_yr = [1,2,3,365.25]
    else:
        # don't try to extract a daily cycle if the resolution is only daily...
        freq_yr = [1,2,3]

    freq = np.array(freq_yr)/24/365.25/3600 # in units of per year to units of per seconds
    
    ww,aacst,aare,aaim = get_harmonic_coefficients(tsurf,dt,freq)
    
    # compute skin depths for each frequency
    dd = [np.sqrt(2*D/wwi) for wwi in ww] # skin temperature width
    
    if showdetails:
        print('period targets and match for tsurf_analytic (units of per year)',freq_yr,np.concatenate([np.round((np.array(ww)/2./np.pi)*24*3600*365.25,6)]))
        print('skin depths for each periods (m)',np.round(dd,2))
    
    # outputs
    # define a function from these coefficients:

    #if len(aare)==4:
    #   aare[3],aaim[3] = 2*aare[3],2*aaim[3] # boosting the daily cycle for an experiment

    if t0 is not None:
        t0 = np.datetime64(t0) # ensure type is numpy datetime64

    def Tanalytic(zz,tt):
        
        if t0 is not None:
            tt = ttconvert(tt,t0)
            
        #tt is a time in seconds since the first date entry of the temperature timeseries
        #zz and tt can both be either float, 1D or 2D arrays (meshgrids)
        #tt should be given in multiples of dt, since index 0 of timeseries
        # temperature profiles of the 4 harmonics
        
        return (aacst+np.sum(np.array([np.exp(-zz/dd[i])*(aare[i]*np.cos(ww[i]*tt-zz/dd[i])-aaim[i]*np.sin(ww[i]*tt-zz*dd[i])) for i in range(len(ww))]),axis=0))
    
    def Tanalytic_and_surface(zz,tt,zmin):

        if t0 is not None:
            tt = ttconvert(tt,t0)

        #tt = ti*dt
        # temperature profile
        # linear interpolation with surface until zmin and then tanalytic
        # suggested value is the depth of the daily cycle (around 8-9cm)
        # in the future, an exponential penetration should be used instead of a lienar fit
        
        tsurfi = np.interp(tt,np.arange(len(tsurf))*dt,tsurf)
        
        return (zz<zmin)*((zz/zmin)*(Tanalytic(zmin,tt)-tsurfi)+tsurfi)+(zz>=zmin)*Tanalytic(zz,tt)
        
    return Tanalytic,Tanalytic_and_surface

def ttconvert(tt,t0):
    # converts input tt to timedelta in seconds from the reference date t0
    if type(tt) == np.datetime64:
        tt = (tt-np.datetime64(t0))/np.timedelta64(1,'s') # convert to seconds
    elif type(tt) == np.ndarray and type(tt[0]) == np.datetime64:
        tt = (tt-np.datetime64(t0))/np.timedelta64(1,'s') # convert to seconds
    return tt