import concurrent.futures
import time as tm
import traceback

import numpy as np
import xarray as xr

from glacio_psm.glacio_psm import glacio_psm_1D


def compute_over_latlon(
    lat: float, lon: float, time: np.ndarray, *args, output_format: str, **kwargs
):
    """Compute glacio_psm_1D over a single lat-lon point.

    This function accepts either scalars or Numpy ndarrays, just as glacio_psm_1D would.

    Args:
        lat: latitude of the point
        lon: longitude of the point
        time: array of timestamps
        *args, **kwargs: all arguments passed to glacio_psm_1D

    Returns:
        tuple: lat/lon of computed point, elapsed time in seconds, and
               a short (vfc, 5 items) or long (full, 20 items) collection of
               glacio_psm_1D result variables.
    """
    t0 = tm.time()
    try:
        output = glacio_psm_1D(
            time,
            *args,
            **kwargs,
        )
        _validate_output(output, output_format)
        elapsed_time = tm.time() - t0
        return lat, lon, elapsed_time, *output
    except Exception as e:
        print(f"Failure while computing over point (idx_lat={lat}, idx_lon={lon}): {e}")
        traceback.print_exc()


def _validate_output(outputs: tuple, format: str) -> None:
    """Validate output of the computation over lat-lon point.

    Args:
        outputs:
        format: 
    Raises:
        RuntimeError: if the output data is invalid
    """
    if format == "vfc" and len(outputs) != 5:
        raise RuntimeError(
            f"Output format vfc should return tuple of size 5, instead of {len(outputs)}"
        )
    elif format == "full" and len(outputs) != 20:
        raise RuntimeError(
            f"Output format full should return tuple of size 20, instead of {len(outputs)}"
        )


def _validate_data_var(ds: xr.Dataset, var_name: str, description: str) -> None:
    if var_name not in ds.data_vars:
        raise ValueError(
            f"Variable: {var_name} with {description} must be present in the xrrray.Dataset"
        )


def compute_over_dataset(
    input_data: xr.Dataset,
    *args,
    depth_output: np.ndarray,
    output_format: str = "vfc",
    num_processes: int = 4,
    **kwargs,
) -> xr.Dataset:
    # Make sure all variables are there
    _validate_data_var(input_data, "precip", "total precipitation")
    _validate_data_var(input_data, "psol", "surface pressure")
    _validate_data_var(input_data, "tsol", "surface temperature")

    time = input_data.time.values.astype("int64") // 1_000_000_000
    lats, lons = input_data.lat, input_data.lon

    # If we use a single dataset
    output_ds = _prepare_output_dataset(
        time, lats, lons, depth_output, output_format=output_format
    )
    # If not, prepare one dataset for each variable?
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [
            executor.submit(
                compute_over_latlon,
                lat,
                lon,
                time,
                input_data.tsol[:, lat, lon],
                input_data.precip[:, lat, lon],
                # TODO:adding precipd18O and/or percipD results in an error
                # Error: cannot reindex or align along dimension 'time' because the (pandas) index has duplicate values
                # precipd18O=input_data.precipd18[:, lat, lon],
                # precipdD=input_data.precipdD[:, lat, lon],
                depth_output=depth_output,
                output_format=output_format,
                **kwargs,
            )
            for lat in range(len(lats))
            for lon in range(len(lons))
        ]

        num_completed = 0
        for future in concurrent.futures.as_completed(futures):
            if output_format == "vfc":
                # Result depth is not used
                idx_lat, idx_lon, elapsed_time, _, depositiontime, d18O, dD, rho = (
                    future.result()
                )
            elif output_format == "full":
                (
                    idx_lat,
                    idx_lon,
                    elapsed_time,
                    _,  # Result depth is not used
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

            output_ds.depositiontime[idx_lat, idx_lon, :] = depositiontime
            output_ds.d18O[idx_lat, idx_lon, :] = d18O
            output_ds.dD[idx_lat, idx_lon, :] = dD
            output_ds.rho[idx_lat, idx_lon, :] = rho
            if output_format == "full":
                output_ds.sigma18[idx_lat, idx_lon, :] = sigma18
                output_ds.sigmaD[idx_lat, idx_lon, :] = sigmaD
                output_ds.sigma18_firn[idx_lat, idx_lon, :] = sigma18_firn
                output_ds.sigmaD_firn[idx_lat, idx_lon, :] = sigmaD_firn
                output_ds.sigma_ice[idx_lat, idx_lon, :] = sigma_ice
                output_ds.thinning[idx_lat, idx_lon, :] = thinning
                output_ds.borehole_temp[idx_lat, idx_lon, :] = borehole_temp
            num_completed += 1
            print(
                f"Completed {num_completed}/{len(futures)} latlon point "
                f"(lat={output_ds.lat[idx_lat]:.2f}, lon={output_ds.lon[idx_lon]:.2f}) "
                f"in {elapsed_time:.3f}s"
            )

    return output_ds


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
