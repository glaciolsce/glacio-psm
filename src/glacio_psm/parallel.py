"""Parallel execution of the glacio_psm_1D() method.

This module allows to compute the 1D virtual firn cores over a 2D lat-lon domain.
Each point computation is performed in a single column, so there is no communication
necessary between the points. Because of this, the parallelism is simple.

For the parallel execution, we use the process-based futures.

Typical usage:

    from glacio_psm.parallel import compute_on_latlon_domain
    import xarray as xr
    import numpy as np

    input = xr.open_dataset("./data.nc")
    output = compute_on_latlon_domain(input,
                                      depth_output=np.arange(0, 20, 0.05),
                                      output_format="vfc",
                                      num_processes=4)
"""

import concurrent.futures
import time as tm
import traceback

import numpy as np
import pandas as pd
import xarray as xr

from glacio_psm.glacio_psm import glacio_psm_1D


def compute_on_latlon_domain(
    input_ds: xr.Dataset,
    depth_output: np.ndarray = np.arange(0, 20, 0.01),
    output_format: str = "vfc",
    num_processes: int = 4,
    **kwargs,
) -> xr.Dataset:
    """Compute virtual firn cores (VFC) over 2D lat-lon domain.

    The size of the domain is the whole available lat-lon in the input dataset.
    If you need a smaller domain, use xarray's sel()/isel() methods to create
    a new dataset before.

    Args:
        input_ds: input dataset with required variables
        depth_output: vertical dimension of the virtual firn cores
        output_format: vfc or full, dictates the number and type of results variables
        num_processes: number of parallel resources to us

    Returns:
        xarray.Dataset: output dataset with all result dimensions and variables
    """
    # Make sure that necessary variables are there
    if "precip" not in input_ds.data_vars:
        raise ValueError("Variable precip must be present in the input xarray.Dataset")
    if "tsol" not in input_ds.data_vars:
        raise ValueError("Variable tsol must be present in the input xarray.Dataset")

    # Assume, time is already in seconds
    time = input_ds.time.values
    # Convert time: if not in seconds, make the conversion from nanoseconds!
    if (
        type(time[0]) is np.datetime64
        or type(time[0]) is pd.Timestamp
    ):
        time = time.astype("int64") // 1e9  # datetime => timestamps in sec.

    # Currently, we return only one single dataset.
    # TODO: add separate Datasets for each return variable
    output_ds = _prepare_output_dataset(
        input_ds.lat, input_ds.lon, depth_output, output_format=output_format
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [
            executor.submit(
                compute_over_latlon_point,
                lat,
                lon,
                time=time,
                # Required variables
                surf_temp=input_ds.tsol[:, lat, lon].values,
                precip_amount=input_ds.precip[:, lat, lon].values,
                # Optional variables
                precipd18O=input_ds.precipd18[:, lat, lon].values
                if "precipd18" in input_ds
                else None,
                precipdD=input_ds.precipdD[:, lat, lon].values
                if "precipdD" in input_ds
                else None,
                depth_output=depth_output,
                output_format=output_format,
                **kwargs,
            )
            for lat in range(len(input_ds.lat))
            for lon in range(len(input_ds.lon))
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
                    sigma18_firn,
                    sigmaD_firn,
                    sigma_ice,
                    # These 3 variables have the same shape as the input data
                    # They are actually slightly modified input data!
                    precip_amount,
                    precipd18O,
                    precipdD,
                    # TODO: Surface data is not returned for the moment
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


def compute_over_latlon_point(
    lat: float, lon: float, time: np.ndarray, *args, output_format: str, **kwargs
):
    """Compute glacio_psm_1D() over a single lat-lon point.

    This function accepts either scalars or Numpy ndarrays, just as
    glacio_psm_1D() would. It is mostly use in the parallel execution,
    however, it can be used standalone as well.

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
        _check_num_output_vars(output, output_format)
        elapsed_time = tm.time() - t0
        return lat, lon, elapsed_time, *output
    except Exception as e:
        print(f"Failure while computing over point (idx_lat={lat}, idx_lon={lon}): {e}")
        traceback.print_exc()


def _check_num_output_vars(outputs: tuple, format: str) -> None:
    """Check number of output variables after a computation over lat-lon point.

    Check if, given a requested output format, the number of return variables is correct.

    Args:
        outputs: collection of result variables
        format: output format used (vfc or full)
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


def _prepare_output_dataset(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    depth: np.ndarray,
    output_format: str = "vfc",
) -> xr.Dataset:
    """
    Prepare the 'empty' output dataset with correct dimensions, variables, and shapes.

    Args:
        latitudes: latitudes coords
        longitude: longitude coords
        depth: vertical dimension of virtual firn cores
        output_format: vfc or full, differs in the number of output variables

    Returns:
        xarray.Dataset: empty output dataset with correct dimensions and variables
    """
    coords = {"lat": latitudes, "lon": longitudes, "depth": depth}
    shape_depth = (len(latitudes), len(longitudes), len(depth))
    data_vars = {
        "depositiontime": (
            ["lat", "lon", "depth"],
            np.full(shape_depth, np.nan),
        ),
        "d18O": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
        "dD": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
        "rho": (["lat", "lon", "depth"], np.full(shape_depth, np.nan)),
    }

    # Variables specific to full output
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
