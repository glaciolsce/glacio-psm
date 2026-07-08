"""Add make_vfc command for easy testing and running of VFC computation.

Run `make_vfc --help` in order to see all the available options.
"""

from argparse import ArgumentParser
from time import time
from typing import Any

import numpy as np
import xarray as xr

from glacio_psm.parallel import compute_on_latlon_domain


def main():
    """Parse CLI arguments and run paralle VFC computation"""
    parser = ArgumentParser()
    parser.add_argument("dataset", help="Path to the input dataset")
    parser.add_argument(
        "--latitude",
        type=float,
        nargs="+",
        required=True,
        help="Latitude coords, either a single value or a slice: START END [STEP]",
    )
    parser.add_argument(
        "--longitude",
        type=float,
        nargs="+",
        required=True,
        help="Longitude coords, either a single value or a slice: START END [STEP]",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=4,
        help="Number of parallel resources to use",
    )
    parser.add_argument(
        "--output-depth",
        type=float,
        nargs="+",
        required=True,
        help="Vertical dimension of the VFC (expressed as START END STEP)",
    )
    parser.add_argument(
        "--output-dataset",
        type=str,
        default="output_dataset.nc",
        help="Path to the output dataset",
    )
    parser.add_argument("--surface-pressure", type=float, help="Mean surface pressure")
    parser.add_argument(
        "--noise-level",
        type=float,
        help="Relative amount of noise compared to the input signal (0%% to 100%% here [0,1])",
    )
    parser.add_argument(
        "--noise-scale-m",
        type=float,
        help="Length at which the noise impacts the signal (in m, from 1e-2 to 1e-1 m of snow)",
    )
    parser.add_argument(
        "--mixing-scale-m", type=float, help="Width of the mixing surface layer (in m)"
    )
    parser.add_argument(
        "--domain",
        choices=["Ant", "Green"],
        help="Domain used to compute surface density and/or density profil using SNOWPACK",
    )
    parser.add_argument(
        "--metamorphism",
        choices=["timeloop", "mockup"],
        help=(
            "Determines how to apply metamorphism: None (no meta), 'timeloop' "
            "(apply meta in the timeloop), 'mockup' (replaces metamorphism with a 3cm smoothing)"
        ),
    )
    parser.add_argument(
        "--sublimation",
        choices=["timeloop", "onestep"],
        help="Determines how to apply sublimation",
    )
    parser.add_argument(
        "--save-surface",
        action="store_true",
        default=False,
        help="Store upper surface of the VFC at each timestep",
    )
    parser.add_argument(
        "--firn-temperature-profile",
        choices=["analytic", "numeric"],
        help=(
            "Temperature profile for metamorphism. Default is `analytic`. "
            "If `numeric`, the temperature profile updates at each timestep with "
            "numerical scheme. It's approx. 3 times slower. Dont use `numeric` "
            "with hourly output, it will be too slow"
        ),
    )
    parser.add_argument(
        "--tamplitude-daily",
        type=float,
        help=(
            "Amplitude of the daily cycle for the sublimation and metamorphism processes. "
            "Only used if dt = 24*3600 s (daily)"
        ),
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["vfc", "full"],
        default="vfc",
        help="Select type of the generated output (vfc or full)",
    )
    args = parser.parse_args()

    args.latitude = _float_or_slice(args.latitude, "--latitude")
    args.longitude = _float_or_slice(args.longitude, "--longitude")

    if type(args.latitude) is not type(args.longitude):
        raise ValueError(
            f"Both arguments --latitude/--longitude must be of the same type, but {type(args.latitude)} is not {type(args.longitude)}"
        )

    # Open and select single lat-lon point
    if isinstance(args.latitude, float) and isinstance(args.longitude, float):
        input_ds = xr.open_dataset(args.dataset).sel(
            lat=[args.latitude], lon=[args.longitude], method="nearest"
        )
    # Or, open and select slices of lat-lon points
    elif isinstance(args.latitude, slice) and isinstance(args.longitude, slice):
        input_ds = xr.open_dataset(args.dataset).sel(
            lat=args.latitude, lon=args.longitude
        )

    if len(args.output_depth) != 3:
        raise ValueError("Output depth must consists 3-float range: START END STEP")

    # Prepare additional arguments.
    # In order, to not duplicate default values of glacio_psm_1D,
    # an optional argument is passed only if it was specifyed in the CLI.
    # INFO: not all arguments are covered, because some of them would be hard to
    # pass from the command line (like: rho_surface or rho_profil). However, it
    # is always possible to find a way (e.g. with the use of CSV files, or other)
    # so that when it's needed, we can improve this script!
    opt_args = {}

    def _add_if_not_none(name: str, value: Any):
        if value is not None:
            opt_args[name] = value

    # Make a connection between CLI arguments to glacio_psm_1D() keyword args
    _add_if_not_none("sp", args.surface_pressure)
    _add_if_not_none("noise_level", args.noise_level)
    _add_if_not_none("noise_scale_m", args.noise_scale_m)
    _add_if_not_none("mixing_scale_m", args.mixing_scale_m)
    _add_if_not_none("domaine", args.domain)
    _add_if_not_none("metamorphism", args.metamorphism)
    _add_if_not_none("sublimation", args.sublimation)
    _add_if_not_none("save_surface", args.save_surface)
    _add_if_not_none("firn_temperature_profile", args.firn_temperature_profile)
    _add_if_not_none("Tamplitude_daily", args.tamplitude_daily)

    t0 = time()
    output_ds = compute_on_latlon_domain(
        input_ds,
        output_format=args.output_format,
        depth_output=np.arange(*args.output_depth),
        num_processes=args.num_processes,
        **opt_args,
    )
    t1 = time()
    print(f"All computation took: {t1 - t0:.3f}s")
    print("Saving output...")
    output_ds.to_netcdf(args.output_dataset)
    print("All done!")


def _float_or_slice(values: list[float], arg_name: str) -> float | slice:
    """Prepare a float or a slice from the list of values.

    Args:
        values: list of floats
        arg_name: the name of validated argument (for better debug info)

    Raises:
        ValueError: if a float or a slice can't be returned
    """
    if len(values) == 1:
        return values[0]
    elif 2 <= len(values) <= 3:
        return slice(*values)
    else:
        raise ValueError(f"Argument {arg_name} must be a list of 1, 2, or 3 floats")


if __name__ == "__main__":
    main()
