import concurrent.futures

import numpy as np
import xarray as xr

from glacio_psm.VFC_generator import Virtual_Firn_Core_generator_1D

DEPTH_OUTPUT = np.arange(0, 20, 0.05)


def run_pixel(lat: float, lon: float, time, surf_temp, precip_amount, **kwargs):
    try:
        print(f"{time.shape=}")
        print(f"{surf_temp.shape=}")
        print(f"{precip_amount.shape=}")

        output = Virtual_Firn_Core_generator_1D(
            time,
            surf_temp,
            precip_amount,
            depth_output=DEPTH_OUTPUT,
            domaine="Ant",
            diffusion="seasonal",
            **kwargs,
        )

        # Validate output
        if kwargs["output_format"] == "vfc" and len(output) != 5:
            raise RuntimeError(
                f"Output format vfc should return tuple of size 5, instead of {len(output)}"
            )
        elif kwargs["output_format"] == "full" and len(output) != 17:
            raise RuntimeError(
                f"Output format full should return tuple of size 17, instead of {len(output)}"
            )

        for a in output:
            if a is not None:
                print(f"output array: {a.shape=}")
        return lat, lon, *output
    except Exception as e:
        # n = len(DEPTH_OUTPUT)
        # depth = depositiontime = d18O = dD = rho = np.full(n, np.nan)
        print(f"Pixel ({lat},{lon}) failed: {e}")
        return None


def _validate_data_var(ds: xr.Dataset, var_name: str, description: str) -> None:
    if var_name not in ds.data_vars:
        raise ValueError(
            f"Variable: {var_name} with {description} must be present in the xrrray.Dataset"
        )


def generate_from_dataset(
    input_data: xr.Dataset,
    *args,
    parallel: bool = True,
    num_processes: int = 4,
    **kwargs,
) -> xr.Dataset:
    # Make sure all variables are there
    _validate_data_var(input_data, "precip", "total precipitation")
    # _validate_data_var(input_data, "precipd18", "")  # TODO: this is optional
    # _validate_data_var(input_data, "precipdD", "")  # TODO: this is optional
    _validate_data_var(input_data, "psol", "surface pressure")
    _validate_data_var(input_data, "tsol", "surface temperature")

    time = input_data.time.values.astype("int64") // 1_000_000_000
    print(input_data)
    lats, lons = input_data.lat, input_data.lon

    # TODO: require depth_output to be passed, which is required for preparation of the output xarray.Dataset
    n_depth = len(DEPTH_OUTPUT)
    shape = (len(lats), len(lons), n_depth)
    output_ds = xr.Dataset(
        coords={"lat": lats, "lon": lons, "depth": DEPTH_OUTPUT},
        data_vars={
            "depositiontime": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "d18O": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "dD": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "sigma18": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "sigmaD": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "sigma18_firn": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "sigmaD_firn": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "sigma_ice": (["lat", "lon", "depth"], np.full(shape, np.nan)),
            "rho": (["lat", "lon", "depth"], np.full(shape, np.nan)),
        },
    )
    out_depth = np.full(shape, np.nan)
    out_depositiontime = np.full(shape, np.nan)

    max_workers = num_processes if parallel else 1
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                run_pixel,
                lat,
                lon,
                time,
                input_data.tsol[:, lat, lon],
                input_data.precip[:, lat, lon],
                **kwargs,
            )
            for lat in range(len(lats))
            for lon in range(len(lons))
        ]

        completed = 0
        for future in concurrent.futures.as_completed(futures):
            if kwargs["output_format"] == "vfc":
                lat, lon, depth, depositiontime, d18O, dD, rho = future.result()
            elif kwargs["output_format"] == "full":
                (
                    lat,
                    lon,
                    depth,
                    depositiontime,
                    d18O,
                    dD,
                    sigma18,
                    sigmaD,
                    sigma18_firn,
                    sigmaD_firn,
                    sigma_ice,
                    rho,
                    precip_amount,
                    precipd18O,
                    precipdD,
                    surf_depth,
                    d18O_array,
                    dD_array,
                    rho_array,
                ) = future.result()

            # out_depth[lat, lon] = depth
            output_ds.depositiontime[lat, lon, :] = depositiontime
            output_ds.d18O[lat, lon, :] = d18O
            output_ds.dD[lat, lon, :] = dD
            output_ds.sigma18[lat, lon, :] = sigma18
            output_ds.sigmaD[lat, lon, :] = sigmaD
            # output_ds.sigma18_firn[lat, lon, :] = sigma18_firn
            # output_ds.sigmaD_firn[lat, lon, :] = sigmaD_firn
            # output_ds.sigma_ice[lat, lon, :] = sigma_ice
            output_ds.rho[lat, lon, :] = rho
            completed += 1
            # if completed % 500 == 0:
            print(f"{completed}/{len(futures)} pixels done")
            print(f"{depositiontime=}")

    print(f"{output_ds=}")
