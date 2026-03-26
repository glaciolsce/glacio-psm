import datetime as dt
import time as tm
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

import numpy as np
import xarray as xr

from glacio_psm.vfc import Virtual_Firn_Core_generator_1D, resample_ice_cores
from glacio_psm.visualisation import (
    plot_isotopic_signal_vs_depth,
    plot_time_vs_isotopic_signal,
)


def convert_to_datetime(timestamp_dates):
    res = dt.datetime(1900, 1, 1)
    if ~np.isnan(timestamp_dates):
        res = dt.datetime.fromtimestamp(float(timestamp_dates))
    return res


fonction_convert_to_datetime = np.vectorize(convert_to_datetime)


def main():
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data/")
    parser.add_argument("--longitude", type=float, default=[122.0], nargs="+")
    parser.add_argument("--latitude", type=float, default=[-80.0], nargs="+")
    args = parser.parse_args()

    single_place = len(args.longitude) == 1 and len(args.latitude) == 1

    prec_LMDZ = xr.open_dataarray(args.data_dir + "prec_LMDZ.nc")
    prec_d18 = xr.open_dataarray(args.data_dir + "precipd18_LMDZ.nc")
    sp_LMDZ = xr.open_dataarray(args.data_dir + "sp_LMDZ.nc")
    prec_dD = xr.open_dataarray(args.data_dir + "precipdD_LMDZ.nc")
    temp_LMDZ = xr.open_dataarray(args.data_dir + "temp_LMDZ.nc")

    LON = args.longitude
    # LON = slice(None, None, None)
    LAT = args.latitude
    # LAT = slice(-60, None)
    method = "nearest"
    # method = None
    prec_LMDZ = prec_LMDZ.sel(lon=LON, lat=LAT, method=method)
    sp_LMDZ = sp_LMDZ.sel(lon=LON, lat=LAT, method=method)
    temp_LMDZ = temp_LMDZ.sel(lon=LON, lat=LAT, method=method)
    precipd18_LMDZ = prec_d18.sel(lon=LON, lat=LAT, method=method)
    precipdD_LMDZ = prec_dD.sel(lon=LON, lat=LAT, method=method)
    # ========================================================================================================================

    time_LMDZ = prec_LMDZ.time.values
    time = time_LMDZ.astype("int64") // 1_000_000_000  # datetime => timestamps in sec.

    # =====================================================================================================================
    # delete unused dimensions
    temp = temp_LMDZ.squeeze()
    prec = prec_LMDZ.squeeze()
    precipd18O = precipd18_LMDZ.squeeze()
    precipdD = precipdD_LMDZ.squeeze()
    sp = sp_LMDZ.squeeze()

    # convert into ndarray
    temp = temp.values
    prec = prec.values
    precipd18O = precipd18O.values
    precipdD = precipdD.values
    sp = sp.values
    rho = [400.0]  # ou un polynome

    # rho = rho*np.ones(len(time))
    # rho = np.random.uniform(350, 450, len(time))

    depth_max = (np.sum(prec) / np.mean(rho) * 997) / 1000  # total amount of snow in m
    res = 1e-3  # snow resolution for calculation of the VFC (m)
    depth_comput = np.arange(0, depth_max, res)  # computation grid for VFC (mètre)
    # depth_comput = xr.DataArray(depth_comput, dims="z")
    # depth_comput = depth_comput.broadcast_like(sp)

    # define stratigraphic noise:
    noise_level = 0
    noise_scale = 0
    # noise_scale = xr.DataArray(0.0)
    # noise_scale = noise_scale.broadcast_like(sp)
    #
    # noise_level = xr.DataArray(0.0)
    # noise_level = noise_level.broadcast_like(sp)

    # ===============================================================================
    # VFC
    # ===============================================================================
    start_time = tm.time()

    print("Time", time, len(time))
    # print("Temp", temp, len(temp))
    # print("Prec", prec, len(prec))
    # print("Prec180", precipd18O, len(precipd18O))
    # print("PrecD", precipdD, len(precipdD))
    print("Temp", np.shape(temp), len(temp))
    print("Prec", np.shape(prec), len(prec))
    print("Prec180", np.shape(precipd18O), len(precipd18O))
    print("PrecD", np.shape(precipdD), len(precipdD))
    print("SP", np.shape(sp), sp)
    print("NL", noise_level)
    print("NS", noise_scale)
    print("depth", depth_comput, len(depth_comput))
    # exit()
    with ThreadPoolExecutor() as executor:
        for (
            depth,
            time,
            d18O,
            d18O_diff,
            dD,
            dD_diff,
            rho,
            sigma18,
            sigmaD,
        ) in executor.map(
            Virtual_Firn_Core_generator_1D,
            repeat(time),
            repeat(temp),
            repeat(prec),
            repeat(precipd18O),
            repeat(precipdD),
            repeat(sp),
            [noise_level],
            [noise_scale],
            [depth_comput],
            # rho_surface=None,
            # rho_profil=None,
            # rho_profil_model="Snowpack",
        ):
            pass

    # depth, time, d18O, d18O_diff, dD, dD_diff, rho, sigma18, sigmaD = (
    #     VFC_generator.Virtual_Firn_Core_generator_1D(
    #         time,
    #         temp,
    #         prec,
    #         precipd18O,
    #         precipdD,
    #         sp,
    #         noise_level,
    #         noise_scale,
    #         depth_comput,
    #         rho_surface=None,
    #         rho_profil=None,
    #         rho_profil_model="Snowpack",
    #     )
    # )

    end_time = tm.time()

    elapsed_time = end_time - start_time
    print(f"Time passed: {elapsed_time}s")

    plot_isotopic_signal_vs_depth(depth, d18O, d18O_diff)
    time_resampled, d18O_diff_resampled = resample_ice_cores(depth, time, d18O_diff)
    time_dt = fonction_convert_to_datetime(time)
    time_resampled_dt = fonction_convert_to_datetime(time_resampled)

    plot_time_vs_isotopic_signal(
        time_dt, time_resampled_dt, d18O_diff, d18O_diff_resampled
    )


if __name__ == "__main__":
    main()
