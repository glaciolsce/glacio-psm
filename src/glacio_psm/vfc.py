import concurrent.futures

import numpy as np
import xarray as xr

from glacio_psm.VFC_generator import Virtual_Firn_Core_generator_1D

DEPTH_OUTPUT = np.arange(0, 20, 0.05)


def run_single_latlon_computation(
    lat: float, lon: float, time, surf_temp, precip_amount, **kwargs
):
    try:
        print(f"{time.shape=}")
        print(f"{surf_temp.shape=}")
        print(f"{precip_amount.shape=}")

        output = Virtual_Firn_Core_generator_1D(
            time,
            surf_temp,
            precip_amount,
            # res=1e-1,
            depth_output=DEPTH_OUTPUT,
            # domaine="Ant",
            # diffusion="seasonal",
            **kwargs,
        )

        # Validate output
        if kwargs["output_format"] == "vfc" and len(output) != 5:
            raise RuntimeError(
                f"Output format vfc should return tuple of size 5, instead of {len(output)}"
            )
        elif kwargs["output_format"] == "full" and len(output) != 20:
            raise RuntimeError(
                f"Output format full should return tuple of size 20, instead of {len(output)}"
            )

        for a in output:
            if a is not None:
                print(f"output array: {a.shape=}")
            else:
                print("NULL")
        return lat, lon, *output
    except Exception as e:
        print(f"Latlon calculation ({lat},{lon}) failed: {e}")
        return None


def _validate_data_var(ds: xr.Dataset, var_name: str, description: str) -> None:
    if var_name not in ds.data_vars:
        raise ValueError(
            f"Variable: {var_name} with {description} must be present in the xrrray.Dataset"
        )

# generate_in_parallel -> xr.Dataset
# generate_in_parallel -> None; -> write the files directly to the disk?
def generate_from_dataset(
    input_data: xr.Dataset,
    *args,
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
    lats, lons = input_data.lat, input_data.lon

    # If we use a single dataset
    output_ds = _prepare_output_dataset(
        time, lats, lons, DEPTH_OUTPUT, output_format=kwargs["output_format"]
    )
    # If not, prepare one dataset for each variable?
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [
            executor.submit(
                run_single_latlon_computation,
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

        num_completed = 0
        output_format = kwargs["output_format"]
        for future in concurrent.futures.as_completed(futures):
            if output_format == "vfc":
                lat, lon, depth, depositiontime, d18O, dD, rho = future.result()
            elif output_format == "full":
                (
                    lat,
                    lon,
                    # Depth shape
                    depth,
                    depositiontime,
                    d18O,
                    dD,
                    rho,
                    sigma18,
                    sigmaD,
                    # Depth firn shape
                    sigma18_firn,
                    sigmaD_firn,
                    sigma_ice,
                    # Input shape
                    precip_amount,
                    precipd18O,
                    precipdD,
                    # Null?
                    surf_depth,
                    d18O_array,
                    dD_array,
                    rho_array,
                    temp_array,
                    # Depth firn shape
                    thinning,
                    borehole_temp,
                ) = future.result()

            output_ds.depositiontime[lat, lon, :] = depositiontime
            output_ds.d18O[lat, lon, :] = d18O
            output_ds.dD[lat, lon, :] = dD
            output_ds.rho[lat, lon, :] = rho
            if output_format == "full":
                output_ds.sigma18[lat, lon, :] = sigma18
                output_ds.sigmaD[lat, lon, :] = sigmaD
                output_ds.sigma18_firn[lat, lon, :] = sigma18_firn
                output_ds.sigmaD_firn[lat, lon, :] = sigmaD_firn
                output_ds.sigma_ice[lat, lon, :] = sigma_ice
                output_ds.thinning[lat, lon, :] = thinning
                output_ds.borehole_temp[lat, lon, :] = borehole_temp
            num_completed += 1
            print(f"{num_completed}/{len(futures)} latlon done")

    print(f"{output_ds=}")


def _prepare_output_dataset(
    time, latitudes, lontitudes, depth, output_format: str = "vfc"
) -> xr.Dataset:
    """
    Prepare the 'empty' output dataset with all variables and dimensions.
    """
    coords = {"lat": latitudes, "lon": lontitudes, "depth": depth}
    shape_depth = (len(latitudes), len(lontitudes), len(depth))
    data_vars = {
        "depositiontime": (
            ["lat", "lon", "depth"],
            np.full(shape_depth, np.nan),
        ),
        "d18O": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
        "dD": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
        "rho": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
    }

    # Properties specific to full output
    if output_format == "full":
        data_vars.update(
            {
                "sigma18": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "sigmaD": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "sigma18_firn": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "sigmaD_firn": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "sigma_ice": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "thinning": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
                "borehole_temp": (
                    ["lat", "lon", "depth"],
                    np.full(shape_depth, np.nan),
                ),
            }
        )
    return xr.Dataset(coords=coords, data_vars=data_vars)
