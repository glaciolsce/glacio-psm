import xarray as xr
import numpy as np
from glacio_psm import VFC_generator
import matplotlib.pyplot as plt
import datetime as dt
import time as tm
import pandas as pd
import datetime

#===============================================================
# For an indivudal core
#===============================================================

#===============================================================
# load data
#===============================================================
print("LOAD DATA")

#path = '/Users/clds/Library/CloudStorage/ProtonDrive-christopheLDS@proton.me-folder/PyCharmProjects/glacio-psm/data/'
path = '/home/aooms/THESE/data/glacio-psm-dataclds/'

prec_LMDZ = xr.open_dataarray(path + 'prec_LMDZ.nc')
prec_d18 = xr.open_dataarray(path + 'precipd18_LMDZ.nc')
sp_LMDZ = xr.open_dataarray(path +'sp_LMDZ.nc')
prec_dD = xr.open_dataarray(path +'precipdD_LMDZ.nc')
temp_LMDZ = xr.open_dataarray(path +'temp_LMDZ.nc')

evap_DC = pd.read_csv(path +'lmdz_DC2.csv')
evap_DC["time_counter"] = pd.to_datetime(evap_DC["time_counter"])
evap_DC = evap_DC.set_index("time_counter")
evap_DC = evap_DC['evap']

#===========================================
# selecting grid point:
LON = [123.3 ]
LAT = [-75.1 ]
NAME = ['DC']

# LON = [0.1]
# LAT = [-75.0 ]
# NAME = ['EDML']

prec_LMDZ = prec_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
sp_LMDZ = sp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
temp_LMDZ = temp_LMDZ.sel(lon = LON, lat = LAT, method="nearest")
precipd18_LMDZ = prec_d18.sel(lon = LON, lat = LAT, method="nearest")
precipdD_LMDZ = prec_dD.sel(lon = LON, lat = LAT, method="nearest")

########################################################################################################################
#time slice reduction
timesli = slice(datetime.date(1980,1,1),datetime.date(2020,1,1))

prec_LMDZ = prec_LMDZ.sel(time=timesli)
#sp_LMDZ = sp_LMDZ.sel(time=timesli)
temp_LMDZ = temp_LMDZ.sel(time=timesli)
precipd18_LMDZ = precipd18_LMDZ.sel(time=timesli)
precipdD_LMDZ = precipdD_LMDZ.sel(time=timesli)
evap_DC = evap_DC.loc[timesli]

#========================================================================================================================

time_LMDZ = prec_LMDZ.time.values
time_in = time_LMDZ.astype('int64') // 1_000_000_000 # datetime => timestamps in sec.

#=====================================================================================================================
# delete unused dimensions
temp = temp_LMDZ.squeeze()
prec = prec_LMDZ.squeeze()
precipd18O = precipd18_LMDZ.squeeze()
precipdD = precipdD_LMDZ.squeeze()
sp = sp_LMDZ.squeeze()

#convert into ndarray
temp0 = temp.values.astype('float64')
prec0 = prec.values.astype('float64')
precipd18O0 = precipd18O.values.astype('float64')
precipdD0 = precipdD.values.astype('float64')
sp0 = sp.values.astype('float64')


evap_DC0 = evap_DC.values*2*3600*24 #passage en kg.m2.day (factor 2 is a correction for LMDZ outputs to fit obs.)

##########
## multiply 


N = 25
#N = 500
N = 5


#convert into ndarray
temp = np.tile(temp0,N)
prec = np.tile(prec0,N) # cheat and inflate precip to have longer ice-cores
precipd18O = np.tile(precipd18O0,N)
precipdD = np.tile(precipdD0,N)
time_in = np.arange(len(temp))*24*3600
sp = sp0

evap_DC = np.tile(evap_DC0,N) #passage en kg.m2.day (factor 2 is a correction for LMDZ outputs to fit obs.)

print( '{0} x {1} = {2} years '.format(N,int(len(temp0)/365.25),int(len(temp)/365.25)))

############
res = 1e-3
print("PRECIP INTERMITENCY")

ds0 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',diffusion=None,
                  surface = False)

ds0.attrs['label']='precip + densification'

print("DIFFUSION (FIRN and ICE)")

#ds1 = VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,rho_profil=None,diffusion='mean')
ds2 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',diffusion='mean',
                  surface = False)

ds2.attrs['label'] = 'add diffusion'

print("SUBLIMATION")


ds3 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',diffusion='mean',sublimation='onestep',
                  evap_flux=evap_DC,surface = False)

ds3.attrs['label'] = 'add sublimation'

print("Metamorphism")


ds4 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',
                  diffusion='mean',sublimation='onestep',metamorphism='mockup',
                  evap_flux=evap_DC,surface = False)

ds4.attrs['label'] = 'add meta'

print("Thinning")


ds5 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',
                  diffusion='mean',sublimation='onestep',metamorphism='mockup',
                  evap_flux=evap_DC,surface = False,thinning_profil='basic')

ds5.attrs['label'] = 'add thinning'

print("Everything with timeloop (SLOW)")

ds6 = VFC_generator.VFC_wrapper(time_in,temp,prec,precipd18O,precipdD,res = res,rho_profil='HL',
                      diffusion='mean',sublimation='timeloop',metamorphism='timeloop',
                      evap_flux=evap_DC,surface = False,thinning_profil='basic',
                                   Tamplitude_daily = 0.)# seting amplitude to 0 reduces the timeloop exec by 4 compared to the default behaviour with 4 temporal tiepoints. feel free to test the daily cycle on a shorter time period
    
ds6.attrs['label'] = 'everything with timeloop'


fig,ax = plt.subplots(1,2,figsize=(16,9))
for dsi in [ds0,ds2,ds3,ds4,ds5,ds6]:
    ax[0].plot(dsi['depth'],dsi['d18O'],label=dsi.label)
    ax[1].plot(dsi['depth'],dsi['rho'])
#ax[1].axhline(806,label='rho_crit_ice',color='red',ls='--')
ax[0].legend(loc='lower right')
ax[0].set_title('lmdz {0} x {1} = {2} years '.format(N,int(len(temp0)/365.25),int(len(temp)/365.25)))
for axi in ax:
    axi.set_xlabel('Depth [m]')
ax[0].set_ylabel('d18O')
ax[1].set_ylabel('rho [kg/m3]')
