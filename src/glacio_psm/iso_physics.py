# Here we collected some canonical physical properties of snow and snow isotopes
# including diffusivities, fractionation coefficients

import numpy as np

def Diffusivity_ice(T):
    #Gkinis 2014: Based on isotopic probe experiments, there is a strong consensus that the ice diffusivity  coefficient is the same for H2 18O, D2O and T2O (Ramseier, 1967; Blicks et al., 1966; Itagaki, 1967; Delibaltas et al., 1966)
    
    D0 = 9.13e-4 #m2.sec-1
    Q = 59.820e3 # J.mol−1
    R = 8.314 # J.mol-1.K-1
    
    Dice = D0*np.exp(-Q/(R*T)) # in m2 per seconds

    return Dice

def Frac_eq(model, iso, T):
    
    # equilibrium fractionation coefficients
    
    if model == 'Maj':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Majoube 1971
            alpha = np.exp(11.839 / T - 28.224 * 10 ** (-3))
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Merlivat et Nief 1967 repris par Majoube 1971
            alpha = np.exp(16288 / T ** 2 - 9.34 * 10 ** (-2))
        elif iso =='17':
            # alphaeq17 = alphaeq18**(0.529) de barkan et luz. MC said 0.5286
            alpha = np.exp(0.5286*(11.839 / T - 28.224 * 10 ** (-3)))
        else:
            raise ValueError("Isotope invalid. Please use '18','17' or 'D'.")
    
    elif model == 'El':
        if iso == '18':
            # Coefficient de fractionnement à l'équilibre de O18 de Ellehoj 2013
            alpha = np.exp(0.0831 - 49.192 / T + 8312.5 / T ** 2)
        elif iso == 'D':
            # Coefficient de fractionnement à l'équilibre de D de Ellehoj 2013
            alpha = np.exp(0.2133 - 203.10 / T + 48888 / T ** 2)# - 0.02
        elif iso =='17':
            alpha = np.exp(0.5286*(0.0831 - 49.192 / T + 8312.5 / T ** 2))
        else:
            raise ValueError("Isotope invalid. Please use '18','17' or 'D'.")
    else:
        raise ValueError("Model invalid. Please use 'Maj' or 'El'.")

    return alpha
    
def kdiff(model,iso,n):
    return 1.-(Diff_ratio_air(model,iso))**n

def Diff_ratio_air(model, iso):
    # returns Di/D for some isotopic species

    if model == 'Merlivat':  # From Merlivat 1978
        if iso == '18':
            diff_ratio = 0.9723 # = 1/1.0285 in Barkan
        if iso == '17':
            diff_ratio = (0.9723)**(0.5185) # Barkan and Luz kinetic coefficients
        if iso == 'D':
            diff_ratio = 0.9755
            
    if model == 'Cappa':  # as used in Cappa 2003
        if iso == '18':
            diff_ratio = 0.969
        if iso == '17':
            diff_ratio = 0.969**(0.5185)
        if iso == 'D':
            diff_ratio = 0.984

    return diff_ratio
        
def Dv(T, P=650.):
    # Water vapour diffusivity in air (m^2 s^-1)
    # eq 19 in Johnsen 2000
    # in cm2 s−1 , where T is absolute temperature, P the ambient pressure (atm)
    # in m2 s-1 -> extra 10**(-4) factor
    
    P0 = 1013.25  # standard atmospheric pressure (mbar)
    T0 = 273.15

    return 2.11e-5 * (T / T0) ** (1.94) * (P0 / P)

def GoffGratch(TA, state):
    # Calcul de Pression de vapeur saturante (Pa) par rapport au solide,
    # d'après la relation de Goff and Gratch.

    # TA : temperature de l'air en K
    # state : 'ice' ou 'liq'

    if state == 'ice':
        PsatO = 6.1173  # en hPa, Pression de vapeur saturante par rapport à la glace à To=273.15 K
        logPsat = -9.09718 * (273.15 / TA - 1) - 3.56654 * np.log10(273.15 / TA) + 0.876793 * (
                1 - TA / 273.15) + np.log10(PsatO)
    elif state == 'liq':
        Psat0 = 1013.25  # en hPa 'steam-point' pressure at 1atm, T=373.15K
        logPsat = -7.90298 * (373.16 / TA - 1) + 5.02808 * np.log10(373.16 / TA) - 1.3816 * 10 ** (-7) * (
                10 ** (11.344 * (1 - TA / 373.16)) - 1) \
                  + 8.1328 * 10 ** (-3) * (10 ** (-3.49149 * (373.16 / TA - 1)) - 1) + np.log10(Psat0)
    else:
        raise ValueError("Type invalide. Utilisez 'ice' ou 'liq'.")

    Psat = 10 ** logPsat * 100

    return Psat
    
def Diffusivity(rho, temp, sp):
    # Set physical constants
    R = 8.314478  # Gas constant (J/(K * mol))
    M = 18.02e-3  # molar weight of H2O molecule (kg/mol)
    rhoice = 917  # density of ice (kg/m3)

    # Saturation vapour pressure over ice (Pa)
    psat = GoffGratch(temp, 'ice')

    alphaeq18 = Frac_eq('Maj', '18', temp)  # 'Maj' or 'El'
    alphaeqD = Frac_eq('Maj', 'D', temp)  # 'Maj' or 'El'

    # Water vapour diffusivity in air (m^2 s^-1)
    Da = Dv(temp,sp)

    Da18 = Da * Diff_ratio_air('Merlivat','18')
    DaD = Da * Diff_ratio_air('Merlivat','D')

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

    return Dfirn18,DfirnD

    
def Diffusivity_triple(rho, temp, sp):
    # Set physical constants
    R = 8.314478  # Gas constant (J/(K * mol))
    M = 18.02e-3  # molar weight of H2O molecule (kg/mol)
    rhoice = 917  # density of ice (kg/m3)

    # Saturation vapour pressure over ice (Pa)
    psat = GoffGratch(temp, 'ice')

    alphaeq18 = Frac_eq('Maj', '18', temp)  # 'Maj' or 'El'
    alphaeqD = Frac_eq('Maj', 'D', temp)  # 'Maj' or 'El'
    alphaeq17 = Frac_eq('Maj', '17', temp)  # 'Maj' or 'El'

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


#############################################################################
#############################################################################
# OLD version

def Diffusivity_OLD(rho, temp, sp):
    # !!output in cm!!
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
    D18 = (kM * psat * invtau * Da18 * (1 / rho - 1 / kRhoIce)) / (kR * temp * alpha18)# * 1e4
    DD = (kM * psat * invtau * DaD * (1 / rho - 1 / kRhoIce)) / (kR * temp * alphaD)# * 1e4

    return D18, DD