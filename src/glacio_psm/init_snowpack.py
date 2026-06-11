import numpy as np


def init_snowtemperature(sh, lat, param_snowtemperature, dom='ant'):
    '''
    ==================================================================================
    # Parametrisation of mean annual temperature as a function of (altitude, latitude)
    ==================================================================================
    --------------------------------------------------------------
    ## Theoritical temperature gradient with altitude and latitude
    --------------------------------------------------------------
    from Feulner et al., 2013 (DOI: 10.1175/JCLI-D-12-00636.1)
    Fig. 3 and 5 : the lapse rate vs. latitude at high latitude is about 0.55 °C °lat-1
    with a moist-adiabatic lapse rate of 5 °C km-1 everywhere except for Antarctica,
    for Antarctica, a dry-adiabatic lapse rate of 9.8 °C km-1 is assumed.
    ---------------------------------------------------------------
    ## Parametrized temperature gradient with altitude and latitude
    ---------------------------------------------------------------
    Deduced from observations, MAR outputs and physical considerations
    snowtemperature = lat_scale * (lat - lat_ref) - sh_scale * (sh - sh_ref) / 1000. + st_ref
    * st_ref is the mean annual surface temperature (in °C) at the latitude lat_ref (in °N) and altitude sh_ref (in m)
    * lat_scale is the dependency of mean annual temperature to the latitude (in °C/°N)
    * sh_scale is the dependency of mean annual temperature to the altitude (in °C/km)
    lat_scale and sh_scale are linear between sh_bnd_min->val_scale_min and sh_bnd_max->val_scale_max,
    with fixed values bellow sh_bnd_min=val_scale_min and above sh_bnd_max=val_scale_max
    :param sh: surface elevation (in m above sea level -- asl)
    :param lat: latitude (in degree N)
    :param param_snowtemperature: dictionary containing parameters:
            - st_ref: fixed (known) mean surface temperature (in °C) at the latitude lat_ref and altitude sh_ref
            - lat_ref: latitude of known mean surface temperature (in °N)
            - sh_ref: altitude of known mean surface temperature (in m asl)
            - sh_bnd_min: lower bound of altitude for lat_scale and sh_scale linear variations (in m asl)
            - sh_bnd_max: upper bound of altitude for lat_scale and sh_scale linear variations (in m asl)
            - lat_scale_min: value of lat_scale at sh_bnd_min (in °C / °N)
            - lat_scale_max: value of lat_scale at sh_bnd_max (in °C / °N)
            - sh_scale_min: value of sh_scale at sh_bnd_min (in °C / km)
            - sh_scale_max: value of sh_scale at sh_bnd_max (in °C / km)
    :return: st: parametrised mean annual surface temperature (in °C)
    '''
    # load parameters values
    try:
        st_ref = param_snowtemperature['st_ref']
        lat_ref = param_snowtemperature['lat_ref']
        sh_ref = param_snowtemperature['sh_ref']
        sh_bnd_min = param_snowtemperature['sh_bnd_min']
        sh_bnd_max = param_snowtemperature['sh_bnd_max']
        lat_scale_min = param_snowtemperature['lat_scale_min']
        lat_scale_max = param_snowtemperature['lat_scale_max']
        sh_scale_min = param_snowtemperature['sh_scale_min']
        sh_scale_max = param_snowtemperature['sh_scale_max']
    except:
        print('ERROR in init_snowtemperature, param_snowtemperature does not contains all needed parameters')
        raise
    # lat_scale : st dependency to latitude (°C/°N)
    lat_scale = (lat_scale_max - lat_scale_min) / (sh_bnd_max - sh_bnd_min) * (sh - sh_bnd_min) + lat_scale_min
    lat_scale = np.minimum(lat_scale, lat_scale_min)
    lat_scale = np.maximum(lat_scale, lat_scale_max)
    # sh_scale : st dependency to elevation (°C/km)
    sh_scale = (sh_scale_max - sh_scale_min) / (sh_bnd_max - sh_bnd_min) * (sh - sh_bnd_min) + sh_scale_min
    sh_scale = np.minimum(sh_scale, sh_scale_max)
    sh_scale = np.maximum(sh_scale, sh_scale_min)
    # st : parametrised mean annual surface temperature (in °C)
    st = lat_scale * (lat - lat_ref) - sh_scale * (sh - sh_ref) / 1000. + st_ref
    if dom=='gr':
        st[st>0] = 0
    return st

def default_param_snowtemperature_antarctica():
    '''
    # Parameterization mean temperature = function(latitude, altitude) for Antarctica
    =================================================================================
    From observations and MAR, we find 2 regimes in Antarctica:
    * Bellow 500 m a.s.l. : from 1.3 °C/°lat and 6.5 °C/km
    * Above 500 m a.s.l. : 0.6 °C/°lat and 9.8 °C/km
    :return: dictionary containing default values of param_snowtemperature for Antarctica
    '''
    param_snowtemperature_ant = {'st_ref': 0., 'lat_ref': -57.04, 'sh_ref': 0.,
                                 'sh_bnd_min': 0., 'sh_bnd_max': 500.,
                                 'lat_scale_min': 1.41, 'lat_scale_max': 0.734,
                                 'sh_scale_min': 6.5, 'sh_scale_max': 9.8}
    return param_snowtemperature_ant

def default_param_snowtemperature_greenland():
    '''
    # Parameterization mean temperature = function(latitude, altitude) for Greenland
    =================================================================================
    From observations (Hanna et al, 2005), we find 2 regimes in Greenland:
    * Bellow 1000 m a.s.l. : 5.9 °C/km
    * Above 1000 m a.s.l. : 8.2 °C/km
    :return: dictionary containing default values of param_snowtemperature for Greenland
    '''
    param_snowtemperature_gr = {'st_ref': 1.108, 'lat_ref': 60, 'sh_ref': 1000.24,
                                 'sh_bnd_min': 0., 'sh_bnd_max': 1000.,
                                 'lat_scale_min': -0.658, 'lat_scale_max': -0.916,
                                 'sh_scale_min': 5.9, 'sh_scale_max': 8.2}
    return param_snowtemperature_gr

def init_logaccu(st, param_logaccu):
    '''
    ====================================================================================
    # Parametrisation of snow accumulation ln(accumulation) as a function of temperature
    ====================================================================================
    ---------------------------------------------------------
    ## Theoritical ln(accumulation) gradient with temperature
    ---------------------------------------------------------
    ln(accumulation) is linear with temperature when humidity reach saturation, which is usual in polar regions.
    -----------------------------------------------------------
    ## Parameterized ln(accumulation) gradient with temperature
    -----------------------------------------------------------
    Deduced from MAR output and physical considerations
    logaccu = st_scale * (st - st_ref) + logaccu_ref
    * logaccu_ref is the mean annual ln(accumulation) (in ln(kg m-2 yr-1)) at the mean annual temperature st_ref (in °C)
    * st_scale is the dependency of ln(accumulation) to mean annual temperature  (in ln(kg m-2 yr-1)/°C)
    * logaccu_min and logaccu_max are the minimal and maximal bounds for logaccu
    :param st: mean annual temperature (in °C)
    :param param_logaccu: dictionary containing parameters:
           - logaccu_ref: fixed (known) logaccu (in ln(kg m-2 yr-1)) at the mean annual temperature st_ref
           - st_ref: altitude of known mean surface temperature (in m asl)
           - logaccu_min: lower bound for logaccu (in ln(kg m-2 yr-1))
           - logaccu_max: upper bound for logaccu (in ln(kg m-2 yr-1))
           - st_scale: logaccu increase with mean annual temperature (in ln(kg m-2 yr-1) / °C)
    :return: logaccu: parametrised ln(accumulation) (in ln(kg m-2 yr-1))
    '''
    # load parameters values
    try:
        logaccu_ref = param_logaccu['logaccu_ref']
        st_ref = param_logaccu['st_ref']
        logaccu_min = param_logaccu['logaccu_min']
        logaccu_max = param_logaccu['logaccu_max']
        st_scale = param_logaccu['st_scale']
    except:
        print('ERROR in init_logaccu, param_logaccu does not contains all needed parameters')
        raise

    # logaccu : parametrised ln(accumulation)
    logaccu = st_scale * (st - st_ref) + logaccu_ref

    if logaccu_min is not None:
        logaccu = np.maximum(logaccu, logaccu_min)
    if logaccu_max is not None:
        logaccu = np.minimum(logaccu, logaccu_max)
    return logaccu

def default_param_logaccu_antarctica(accu_min=10.):
    '''
    # Parameterization ln(accumulation) = function(temperature) for Antarctica
    ==========================================================================
    :param accu_min: minimal accumulation considered (in kg m-2 yr-1), must be > 0 for computing ln(accumulation)
    :return: dictionary containing default values of param_logaccu for Antarctica
    '''
    param_logaccu_ant = {'logaccu_ref': 3.434, 'st_ref': -59,
                         'logaccu_min': 3.434, 'logaccu_max': None,
                         'st_scale': 0.056}
    return param_logaccu_ant

def default_param_logaccu_greenland(accu_min=10.):
    '''
    # Parameterization ln(accumulation) = function(temperature) for Greenland
    ==========================================================================
    :param accu_min: minimal accumulation considered (in kg m-2 yr-1), must be > 0 for computing ln(accumulation)
    :return: dictionary containing default values of param_logaccu for Antarctica
    '''
    param_logaccu_gr = {'logaccu_ref': 3.594, 'st_ref': -43,
                         'logaccu_min': 5.095, 'logaccu_max': None,
                         'st_scale': 0.064}
    return param_logaccu_gr

def init_surfacedensity(st, param_surfacedensity):
    '''
    ======================================================================
    # Parametrisation of surface snow density as a function of temperature
    ======================================================================
    -----------------------------------------------------------------
    ## Theoritical surface firn density and gradient with temperature
    -----------------------------------------------------------------
    Surface firn density is defined as the mean first meter density of firn.
    At Dome C, mean annual temperature is -45 °C and surface firn density is 320. kg m-3
    Near Dumont d'Urville, mean annual temperature is -15 °C and surface firn density is 450. kg m-3
    ------------------------------------
    ## Parametrized surface firn density
    ------------------------------------
    surfacedensity = (rhos_ref_max - rhos_ref_min) / (st_ref_max - st_ref_min)
    * surfacedensity is linear with temperature, between (st_ref_min, rhos_ref_min) and (st_ref_max, rhos_ref_max)
    * surfacedensity minimum value is rhos_min and surfacedensity maximum value is rhos_max
    :param st: mean annual temperature (in °C)
    :param param_surfacedensity: dictionary containing parameters:
            - st_ref_min : temperature at which surfacedensity = rhos_min (in °C)
            - st_ref_max : temperature at which surfacedensity = rhos_max (in °C)
            - rhos_ref_min : surface firn density at temperature st_ref_min (in kg m-3)
            - rhos_ref_max : surface firn density at temperature st_ref_max (in kg m-3)
            - rhos_min: lower bound for surfacedensity (in kg m-3)
            - rhos_max: upper bound for surfacedensity (in kg m-3)
    :return: surfacedensity: parametrised surface firn density (in kg m-3)
    '''
    # load parameters values
    try:
        st_ref_min = param_surfacedensity['st_ref_min']
        st_ref_max = param_surfacedensity['st_ref_max']
        rhos_ref_min = param_surfacedensity['rhos_ref_min']
        rhos_ref_max = param_surfacedensity['rhos_ref_max']
        rhos_min = param_surfacedensity['rhos_min']
        rhos_max = param_surfacedensity['rhos_max']
    except:
        print('ERROR in param_surfacedensity, param_factors does not contains all needed parameters')
        raise

    # surfacedensity : parametrised surface firn density
    surfacedensity = (rhos_ref_max - rhos_ref_min) / (st_ref_max - st_ref_min) * (st - st_ref_min) + rhos_ref_min

    if rhos_min is not None:
        surfacedensity = np.maximum(surfacedensity, rhos_min)
    if rhos_max is not None:
        surfacedensity = np.minimum(surfacedensity, rhos_max)
    return surfacedensity

def default_param_surfacedensity_antarctica():
    # Parameterization of surface firn density = function(temperature) for Antarctica
    # ===============================================================================
    param_surfacedensity_ant = {'st_ref_min': -50.15, 'st_ref_max': -18.,
                                'rhos_ref_min': 341.55, 'rhos_ref_max': 419.31,
                                'rhos_min': 341.55, 'rhos_max': 415.1}
    return param_surfacedensity_ant

def default_param_surfacedensity_greenland():
    # Parameterization of surface firn density = function(temperature) for Greenland
    # ===============================================================================
    param_surfacedensity_gr = {'st_ref_min': -28.98, 'st_ref_max': 12.01,
                                'rhos_ref_min': 310.38, 'rhos_ref_max': 415.73,
                                'rhos_min': 301.543, 'rhos_max': 398.34}
    return param_surfacedensity_gr

def init_snowdz(st, param_snowdz):
    '''
    ======================================================================
    # Parametrisation of snowpack thickness as a function of temperature
    ======================================================================
    snowdz = sdz_ref_max - (sdz_ref_max - sdz_ref_min) / (st_ref_max - st_ref_min) * (st - st_ref_min)
    * snowdz is linear with temperature, between (st_ref_min, rhos_ref_min) and (st_ref_max, rhos_ref_max)
    * snowdz minimum value is rhos_min and snowdz maximum value is rhos_max
    :param st: mean annual temperature (in °C)
    :param param_snowdz: dictionary containing parameters:
            - st_ref_min : temperature at which snowdz = sdz_min (in °C)
            - st_ref_max : temperature at which snowdz = sdz_max (in °C)
            - sdz_ref_min : snowtickness at temperature st_ref_min (in m)
            - sdz_ref_max : snowtickness at temperature st_ref_max (in m)
            - sdz_min: lower bound for surfacedensity (in m)
            - sdz_max: upper bound for surfacedensity (in m)
    :return: snowdz: parametrised snowdz (in m)
    '''
    try:
        st_ref_min = param_snowdz['st_ref_min']
        st_ref_max = param_snowdz['st_ref_max']
        sdz_ref_min = param_snowdz['sdz_ref_min']
        sdz_ref_max = param_snowdz['sdz_ref_max']
        sdz_min = param_snowdz['sdz_min']
        sdz_max = param_snowdz['sdz_max']
    except:
        print('ERROR in param_snowdz, param_factors does not contains all needed parameters')
        raise

    # sdz : parametrised snow dz
    sdz = sdz_ref_max - (sdz_ref_max - sdz_ref_min) / (st_ref_max - st_ref_min) * (st - st_ref_min)

    if sdz_min is not None:
        sdz = np.maximum(sdz, sdz_min)
    if sdz_max is not None:
        sdz = np.minimum(sdz, sdz_max)
    return sdz

def default_param_snowdz_greenland():
    # Parameterization of snow thickness = function(temperature) for Greenland
    # ===============================================================================
    param_snowdz_gr = {'st_ref_min': -14.7, 'st_ref_max': -8.7,
                                'sdz_ref_min':0.5, 'sdz_ref_max': 10,
                                'sdz_min': 0.5, 'sdz_max': 10}
    return param_snowdz_gr

## Parametrisation of firn density #
## ------------------------------- #

# constants
# =========
# C0, C1 : constant, 0.07 for z <= 550 kg m-3
C0 = 0.07
C1 = 0.03
# rho_ice : ice density [kg m-3]
rho_ice = 917.
# E_formula
# g : gravity [m s-2]
gravit = 9.81
# E_c : activation energy [J mol-1]
E_c = 60000
# E_g : activation energy [J mol-1]
E_g = 42400
# Ra : gas constant [J mol-1 K-1]
Ra = 8.3144621


def E_formula(st, Const, alpha=1):
    return Const * gravit * np.exp((E_g - E_c) / (Ra * (st + 273.15))) * rho_ice * alpha


def alpha0(logaccu, alpha0_min=0.25):
    # alpha0 : model-to-observation ratio (MO) correction from Ligtenberg et al 2011 for rho <= 550 kg m-3
    return np.maximum(1.435 - 0.151 * logaccu, alpha0_min)


def alpha1(logaccu, alpha1_min=0.25):
    # alpha1 : model-to-observation ratio (MO) correction from Ligtenberg et al 2011 for rho <= 550 kg m-3
    # Cécile Agosta : beta and gamma factors tuned to fit observed z830
    beta, gamma = 0.9, 0.9
    return np.maximum(2.366 * beta - 0.293 * gamma * logaccu, alpha1_min)


def rho_formula(z_profile, st, surfacedensity, Const, alpha=1):
    eformula = E_formula(st, Const, alpha)
    rho = np.exp(eformula * z_profile) / (rho_ice / surfacedensity - 1. + np.exp(eformula * z_profile)) * rho_ice
    return rho


def z550(st, logaccu, surfacedensity):
    """
    depth to which the density of 550 kg m-3 is reached
    :param st: mean surface temperature [°C]
    :param logaccu
    :return: depth [m]
    """
    # alpha0 : MO correction from Ligtenberg et al 2011 for rho <= 550 kg m-3
    z550 = np.log((rho_ice / surfacedensity - 1.) / (rho_ice / 550. - 1.)) / E_formula(st, C0, alpha=alpha0(logaccu))
    return z550


def init_snowdensity(z_profile, st, logaccu, surfacedensity):
    """
    snow density at a depth z
    :param z_profile: depth [m]
    :param st: mean surface temperature [°C]
    :param surfacedensity: surface snow density [kg m-3]
    :return: init_snowdensity: snow density at a depth z [kg m-3]
    """
    # alpha : MO correction from Ligtenberg et al 2011
    rho0 = rho_formula(z_profile, st, surfacedensity, C0, alpha=alpha0(logaccu))
    z550_loc = z550(st, logaccu, surfacedensity)
    rho1 = rho_formula(z_profile - z550_loc, st, 550., C1, alpha=alpha1(logaccu))
    rho = np.where(z_profile <= z550_loc, rho0, rho1)
    return rho


def z830(st, logaccu, surfacedensity):
    """
    depth to which the density of 550 kg m-3 is reached
    :param st: mean surface temperature [°C]
    :param sh: altitude [
    :return: depth [m]
    """
    # alpha1 : MO correction from Ligtenberg et al 2011
    z830 = z550(st, logaccu, surfacedensity) + \
           np.log((rho_ice / 550. - 1.) / (rho_ice / 830. - 1.)) / E_formula(st, C1, alpha1(logaccu))
    return z830


def init_snowpack(z_profile, sh, lat, dom):
    if dom=='gr':
        param_snowtemperature = default_param_snowtemperature_greenland()
        param_logaccu = default_param_snowtemperature_greenland()
        param_surfacedensity = default_param_surfacedensity_greenland()
    elif dom=='ant':
        param_snowtemperature = default_param_snowtemperature_antarctica()
        param_logaccu = default_param_snowtemperature_antarctica()
        param_surfacedensity = default_param_surfacedensity_antarctica()

    # mean annual temperature
    st = init_snowtemperature(sh, lat, param_snowtemperature=param_snowtemperature)
    # mean ln(accumulation)
    logaccu = init_logaccu(st, param_logaccu=param_logaccu)
    # surface firn density
    surfacedensity = init_surfacedensity(st, param_surfacedensity=param_surfacedensity)
    # density profile
    rho = init_snowdensity(z_profile, st, logaccu, surfacedensity)
    return st, rho
