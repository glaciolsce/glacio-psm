import numpy as np
import matplotlib.pyplot as plt
from glacio_psm import VFC_generator
import pandas as pd
from glacio_psm.utils import utils

#===========================================

df = pd.read_csv('VFC_test_case_1_DC_LMDZ_inputs.csv')

time_in = df['time'].values
temp = df['temp'].values
prec = df['precip'].values
precipd18O = df['precipd18O'].values
precipdD = df[('precipdD')].values
sp = np.mean(df['sp'])
noise_level = np.mean(df['noise_level'])
noise_scale = np.mean(df['noise_scale'])

rho = [300] #ou un polynome

# rho = rho*np.ones(len(time))
# rho = np.random.uniform(350, 450, len(time))

depth_max = (np.sum(prec) / np.mean(rho) * 997) /1000 #total amount of snow in m
res = 1e-3 #snow resolution for calculation of the VFC (m)
depth_comput = np.arange(0, depth_max, res) #computation grid for VFC (mètre)

#===============================================================================
#VFC
#===============================================================================

depth, time, d18O_from_temp, d18O_from_temp_diff, dD, dD_diff, rho, sigma18, sigmaD =\
    VFC_generator.Virtual_Firn_Core_generator_1D(
    time_in, temp, prec, precipd18O, precipdD, sp, noise_level, noise_scale, depth_comput, d18_from_temp=False)


time = utils.convert_to_datetime_vectorize(time)
time = utils.convert_to_decimalyear_vectorize(time)

plt.figure(1)
plt.title('Test calculation at DC')
plt.plot(time, d18O_from_temp, label = 'd18O from temperature (0.49 - 30.79 (‰◦C−1))')
plt.plot(time, d18O_from_temp_diff, label = 'd18O_diff from temperature')

plt.xlabel('time')
plt.ylabel('d18O (per mil)')
plt.legend()

df = pd.read_csv('VFC_test_case_1_DC_outputs.csv')

time = df['time'].values
d18O_from_temp = df['d18O_from_temp'].values
d18O_from_temp_diff = df['d18O_from_temp_diff'].values

plt.figure(2)
plt.title('Reference VFC at DC from temp')

plt.plot(time, d18O_from_temp, label = 'd18O from temperature (0.49 - 30.79 (‰◦C−1))')
plt.plot(time, d18O_from_temp_diff, label = 'd18O_diff from temperature')

plt.xlabel('time')
plt.ylabel('d18O (per mil)')
plt.legend()

time = df['time'].values
d18O_from_temp = df['d18O'].values
d18O_from_temp_diff = df['d18O_diff'].values

plt.figure(3)
plt.title('Reference VFC at DC from d18 of precip')

plt.plot(time, d18O_from_temp, label = 'd18O  (0.49 - 30.79 (‰◦C−1))')
plt.plot(time, d18O_from_temp_diff, label = 'd18O_diff')

plt.xlabel('time')
plt.ylabel('d18O (per mil)')
plt.legend()

plt.show()

