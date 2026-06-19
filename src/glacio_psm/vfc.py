import xarray as xr
import concurrent.futures
from glacio_psm.VFC_generator import Virtual_Firn_Core_generator_1D


def _validate_data_var(ds: xr.Dataset, var_name: str, description: str) -> None:
    if var_name not in ds.data_vars:
        raise ValueError(
            f"Variable: {var_name} with {description} must be present in the xrrray.Dataset"
        )


def generate_from_dataset(
    input_data: xr.Dataset, *args, parallel: bool = True, **kwargs
) -> xr.Dataset:
    # Make sure all variables are there
    _validate_data_var(input_data, "precip", "total precipitation")
    _validate_data_var(input_data, "precipd18", "")  # TODO: this is optional
    _validate_data_var(input_data, "precipdD", "")  # TODO: this is optional
    _validate_data_var(input_data, "psol", "surface pressure")
    _validate_data_var(input_data, "tsol", "surface temperature")
    # * lon-lat and time coordinates
    # return generate_from_dataarrays(
    #     input_data["tsol"],
    #     input_data["precip"],
    #     input_data["precipd18"],
    #     input_data["precipdD"],
    #     *args,
    #     parallel=parallel,
    #     **kwargs,
    # )


# def generate_from_dataarrays(
#     surface_temperature: xr.DataArray,
#     precipitation: xr.DataArray,
#     precipitation_d18O: xr.DataArray,
#     precipitation_dD: xr.DataArray,
#     *args,
#     parallel: bool = True,
#     **kwargs,
# ) -> xr.Dataset:
    # TODO: validate time
    time = input_data.time.values.astype("int64") // 1_000_000_000
    input_data = input_data.stack(points=("lat", "lon"))

    # with concurrent.futures.ProcessPoolExecutor() as executor
    for (lon, lat), point in input_data.groupby("points"):
        print(f"Processing: lon={lon:.2f}, lat={lat:.2f}")
        # Remove singleton dimensions
        point = point.squeeze() 

        output = Virtual_Firn_Core_generator_1D(
            time,
            point.tsol,
            point.precip,
            point.precipd18,
            point.precipdD,
            **kwargs,
        )
        (
            depth,
            depositiontime,
            d18O,
            dD,
            sigma18,
            sigmaD,
            rho,
            precip_amount,
            precipd18O,
            precipdD,
            surf_depth,
            d18O_array,
            dD_array,
            rho_array,
        ) = output
        print(output)
    return
    # ds = xr.Dataset(
    #     data_vars=dict(
    #         # precipinput
    #         precip=(["time"], precip_amount),
    #         precipd18O=(["time"], precipd18O.data),
    #         precipdexc=(["time"], precipdD.data - 8 * precipd18O.data),
    #         # surfacepart
    #         surfd18O=(["time", "surfdepth"], d18O_array),
    #         surfdexc=(["time", "surfdepth"], dD_array - 8 * d18O_array),
    #         surfrho=(["time", "surfdepth"], rho_array),
    #         # firncorepart
    #         rho=(["depth"], rho),
    #         d18O=(["depth"], d18O),
    #         dexc=(["depth"], dD - 8 * d18O),
    #         sigma18=(["depth"], sigma18 * 100),
    #         sigmaD=(["depth"], sigmaD * 100),
    #         deposition_time=(["depth"], depositiontime),
    #     ),
    #     coords=dict(
    #         time=time,
    #         depth=depth,
    #         surfdepth=surf_depth,
    #     ),
    # )

    return ds
