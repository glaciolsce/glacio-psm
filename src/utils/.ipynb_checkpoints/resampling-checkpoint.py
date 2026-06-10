import pickle
import numpy as np
from numba import guvectorize
import xarray as xr
import pandas as pd

#=================================================================================
# Python script to correctly resample VFC using rho for weighted means
# FIRST PART : resampling using time resolution (annual, monthly, etc.)
# SECOND PART : resampling using depth (slice) resolution (in cm., mm., etc.)
#=================================================================================

#=================================================================================
# LOAD 1mm resolution outputs
#=================================================================================

path = 'D:/Data/VFC_Antarctica_full/VFC_high_res/'

d18O_diff = xr.open_dataarray(path + 'd18O_diff_out_1mm_noise_0.nc')
d18O_diff = xr.open_dataarray(path + 'd18O_out_1mm_noise_0.nc')

depth = xr.open_dataarray(path +'depth_out_1mm_noise_0.nc')
d18O = xr.open_dataarray(path +'d18O_out_1mm_noise_0.nc')
d18O_diff = xr.open_dataarray(path +'d18O_diff_out_1mm_noise_0.nc')
time = xr.open_dataarray(path +'time_out_1mm_noise_0.nc')
dD = xr.open_dataarray(path +'dD_out_1mm_noise_0.nc')
dD_diff = xr.open_dataarray(path +'dD_diff_out_1mm_noise_0.nc')
rho = xr.open_dataarray(path +'rho_out_1mm_noise_0.nc')

#
# with open(path + 'depth_out_1mm_noise_0', 'rb') as fichier:
#     # mean daily surface temperature in Kelvin
#     depth = pickle.load(fichier)
# with open(path + 'time_out_1mm_noise_0', 'rb') as fichier:
#     # mean isotopique composition of precipitation in per mil
#     time = pickle.load(fichier)
# with open(path + 'dD_out_1mm_noise_0', 'rb') as fichier:
#     # mean isotopique composition of precipitation in per mil
#     dD = pickle.load(fichier)
# with open(path + 'dD_diff_out_1mm_noise_0', 'rb') as fichier:
#     # boolean mask for Antarctique definition
#     dD_diff = pickle.load(fichier)
# with open(path + 'rho_out_1mm_noise_0', 'rb') as fichier:
#     # high resolution elevation measurements in meters
#     rho = pickle.load(fichier)

# with open(path + 'd18O_diff_out_1mm_noise_0', 'rb') as fichier:
#     # precipitation amount in kg.m2.day-1
#     d18O_diff = pickle.load(fichier)
# with open(path + 'd18O_out_1mm_noise_0', 'rb') as fichier:
#     # mean surface pressure in hPa
#     d18O = pickle.load(fichier)
# with open(path + 'depth_out_1mm_noise_0', 'rb') as fichier:
#     # mean daily surface temperature in Kelvin
#     depth = pickle.load(fichier)
# with open(path + 'time_out_1mm_noise_0', 'rb') as fichier:
#     # mean isotopique composition of precipitation in per mil
#     time = pickle.load(fichier)
# with open(path + 'dD_out_1mm_noise_0', 'rb') as fichier:
#     # mean isotopique composition of precipitation in per mil
#     dD = pickle.load(fichier)
# with open(path + 'dD_diff_out_1mm_noise_0', 'rb') as fichier:
#     # boolean mask for Antarctique definition
#     dD_diff = pickle.load(fichier)
# with open(path + 'rho_out_1mm_noise_0', 'rb') as fichier:
#     # high resolution elevation measurements in meters
#     rho = pickle.load(fichier)

# ===========================================
# Resampling icecore: by time
# ===========================================

def resample(parameter, axis, weight, newaxis):

    if newaxis[0] > newaxis[-1]:

        newaxis = np.concatenate([newaxis, [0]])

        newaxis = np.flip(newaxis)
        axis = np.flip(axis)
        parameter = np.flip(parameter)
        weight = np.flip(weight)

        ind = np.argwhere(~np.isnan(parameter))

        sum_yz, _ = np.histogram(axis[ind], bins=newaxis, weights=parameter[ind] * weight[ind])
        sum_z, _ = np.histogram(axis[ind], bins=newaxis, weights=weight[ind])

        # sum_yz, _ = np.histogram(axis, bins=newaxis, weights=parameter * weight)
        # sum_z, _ = np.histogram(axis, bins=newaxis, weights=weight)

        parameter_res = sum_yz / sum_z

        parameter_res = np.flip(parameter_res)

    else:
        if newaxis[0] > 0:
            newaxis = np.concatenate([[0], newaxis])
        else:
            diff = np.mean(np.diff(newaxis))
            newaxis = np.concatenate([newaxis, [newaxis[-1] + diff]])

        ind = np.argwhere(~np.isnan(parameter))

        sum_yz, _ = np.histogram(axis[ind], bins=newaxis, weights=parameter[ind] * weight[ind])
        sum_z, _ = np.histogram(axis[ind], bins=newaxis, weights=weight[ind])

        # sum_yz, _ = np.histogram(axis, bins=newaxis, weights=parameter * weight)
        # sum_z, _ = np.histogram(axis, bins=newaxis, weights=weight)

        parameter_res = sum_yz / sum_z

    return parameter_res[:]

@guvectorize("(float64[:], float64[:], float64[:], float64[:], float64[:])",
             "(n), (n), (n), (m) -> (m)")
             # nopython=True, target='parallel')
def resample_gufunc(param, axis, weight, newaxis, param_res):
    param_res[:] = resample(param, axis, weight, newaxis)

time_month = pd.date_range(start="1979-01-31", end="2024-12-31", freq="M")
time_month = np.flip(time_month.astype('int64') // 1_000_000_000)
# resolution = 60*60*24*30.5 #resolution mensuelle
# time_month = np.flip(np.arange(time.min()+ resolution, time.max() + resolution, resolution))

time_month = xr.DataArray(time_month, dims="time")
time_month = time_month.broadcast_like(time.mean(dim='z'))
time_month['time'] = time_month[1, 1, :].values

d18O_month = xr.apply_ufunc(
    resample_gufunc,
    d18O.load(),
    time.load(),
    rho.load(),
    time_month.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

d18O_diff_month = xr.apply_ufunc(
    resample_gufunc,
    d18O_diff.load(),
    time.load(),
    rho.load(),
    time_month.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_month = xr.apply_ufunc(
    resample_gufunc,
    d18O.load(),
    time.load(),
    rho.load(),
    time_month.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_diff_month = xr.apply_ufunc(
    resample_gufunc,
    d18O_diff.load(),
    time.load(),
    rho.load(),
    time_month.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

path_out = 'D:/Data/VFC_Antarctica_full/'

d18O_month.to_netcdf(path_out +'d18O_monthly.nc')
d18O_diff_month.to_netcdf(path_out +'d18O_diff_month.nc')
dD_month.to_netcdf(path_out +'dD_monthly.nc')
dD_diff_month.to_netcdf(path_out +'dD_diff_monthly.nc')

#====================================================
# new_resolution determination in timestamp
#====================================================
time_year = pd.date_range(start="1979-12-31", end="2024-12-31", freq="Y")
time_year = np.flip(time_year.astype('int64') // 1_000_000_000)

time_year = xr.DataArray(time_year, dims="time")
time_year = time_year.broadcast_like(time.mean(dim='z'))
time_year['time'] = time_year[1, 1, :].values

#====================================================
# calculation in //
#====================================================

d18O_yearly = xr.apply_ufunc(
    resample_gufunc,
    d18O.load(),
    time.load(),
    rho.load(),
    time_year.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

d18O_diff_yearly = xr.apply_ufunc(
    resample_gufunc,
    d18O_diff.load(),
    time.load(),
    rho.load(),
    time_year.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_yearly = xr.apply_ufunc(
    resample_gufunc,
    d18O.load(),
    time.load(),
    rho.load(),
    time_year.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_diff_yearly = xr.apply_ufunc(
    resample_gufunc,
    d18O_diff.load(),
    time.load(),
    rho.load(),
    time_year.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["time"]],
    output_core_dims=[["time"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

#====================================================
# SAVING in pickle
#====================================================

path_out = 'D:/Data/VFC_Antarctica_full/'

d18O_yearly.to_netcdf(path_out +'d18O_annual.nc')
d18O_diff_yearly.to_netcdf(path_out +'d18O_diff_annual.nc')
dD_yearly.to_netcdf(path_out +'dD_annual.nc')
dD_diff_yearly.to_netcdf(path_out +'dD_diff_annual.nc')

# path_out = 'D:/Data/VFC_Antarctica_full/'
#
# model = 'yearly'
#
# with open(path_out + 'd18O_yearly',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_yearly, fichier)
#
# with open(path_out + 'd18O_diff_yearly' ,
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_diff_yearly, fichier)
#
# with open(path_out + 'dD_yearly',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(dD_month, fichier)
#
# with open(path_out + 'dD_diff_yearly',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(dD_diff_yearly, fichier)

#====================================================
# new_resolution determination in depth (m)
#====================================================

resolution = 0.015 #new resolution in meters
newdepth = np.arange(depth.min(), depth.max(), resolution)

newdepth = xr.DataArray(newdepth, dims="new_z")
newdepth = newdepth.broadcast_like(time.mean(dim='z'))

#====================================================
# calculation in //
#====================================================

d18O_new = xr.apply_ufunc(
    resample_gufunc,
    d18O.load(),
    depth.load(),
    rho.load(),
    newdepth.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["new_z"]],
    output_core_dims=[["new_z"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

d18O_diff_new = xr.apply_ufunc(
    resample_gufunc,
    d18O_diff.load(),
    depth.load(),
    rho.load(),
    newdepth.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["new_z"]],
    output_core_dims=[["new_z"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_new = xr.apply_ufunc(
    resample_gufunc,
    dD.load(),
    depth.load(),
    rho.load(),
    newdepth.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["new_z"]],
    output_core_dims=[["new_z"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

dD_diff_new = xr.apply_ufunc(
    resample_gufunc,
    dD_diff.load(),
    depth.load(),
    rho.load(),
    newdepth.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["new_z"]],
    output_core_dims=[["new_z"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

time_new = xr.apply_ufunc(
    resample_gufunc,
    time.load(),
    depth.load(),
    rho.load(),
    newdepth.load(),
    input_core_dims=[["z"], ["z"], ["z"], ["new_z"]],
    output_core_dims=[["new_z"]],
    # exclude_dims=set(("time", "poly")),          # "time" n’apparaît plus dans la sortie
    dask="parallelized",
    output_dtypes=[np.dtype("float64")],
    # dask_gufunc_kwargs=dict(output_sizes={"depth": depth_VFC['depth'].size}),
)

#====================================================
# SAVING in pickle
#====================================================

path_out = 'D:/Data/VFC_Antarctica_full/'

d18O_new.to_netcdf(path_out +'d18O_15mm.nc')
d18O_diff_new.to_netcdf(path_out +'d18O_diff_15mm.nc')
dD_new.to_netcdf(path_out +'dD_15mm.nc')
dD_diff_new.to_netcdf(path_out +'dD_diff_15mm.nc')
time_new.to_netcdf(path_out +'time_15mm.nc')
newdepth.to_netcdf(path_out +'depth_15mm.nc')

# path_out = 'D:/Data/VFC_Antarctica_full/'
#
# with open(path_out + 'd18O_15mm_res',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_new, fichier)
#
# with open(path_out + 'd18O_diff_15mm_res',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(d18O_diff_new, fichier)
#
# with open(path_out + 'time_15mm_res',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(time_new, fichier)
#
# with open(path_out + 'depth_15mm_res',
#           'wb') as fichier:
#     # Enregistrer le DataFrame dans le fichier
#     pickle.dump(newdepth, fichier)

#====================================================