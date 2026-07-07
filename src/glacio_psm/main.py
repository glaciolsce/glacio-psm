from argparse import ArgumentParser
from time import time_ns
from typing import Any

import numpy as np
import xarray as xr

from glacio_psm.parallel import generate_from_dataset


def float_or_slice(values: list[float], arg_name: str) -> float | slice:
    if len(values) == 1:
        return values[0]
    elif 2 <= len(values) <= 3:
        return slice(*values)
    else:
        raise ValueError(f"Argument {arg_name} must be a list of 1, 2, or 3 floats")


def main():
    parser = ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--latitude", type=float, nargs="+", required=True)
    parser.add_argument("--longitude", type=float, nargs="+", required=True)
    parser.add_argument("--output-depth", type=float, nargs="+", required=True)
    parser.add_argument("--surface-pressure", type=float, help="Mean surface pressure")
    parser.add_argument(
        "--surface-density", type=float, help="Constant surface density"
    )
    parser.add_argument("--noise-level")
    parser.add_argument("--noise-scale-m")
    parser.add_argument("--mixing-scale-m")
    parser.add_argument("--density-profil")
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["vfc", "full"],
        default="vfc",
        help="Select type of the generated output (vfc or full)",
    )

    args = parser.parse_args()

    args.latitude = float_or_slice(args.latitude, "--latitude")
    args.longitude = float_or_slice(args.longitude, "--longitude")

    if type(args.latitude) is not type(args.longitude):
        raise ValueError(
            f"Both arguments --latitude/--longitude must be of the same type, but {type(args.latitude)} is not {type(args.longitude)}"
        )

    # Open and select single lat-lon point
    if isinstance(args.latitude, float) and isinstance(args.longitude, float):
        dataset = xr.open_dataset(args.dataset).sel(
            lat=[args.latitude], lon=[args.longitude], method="nearest"
        )
    # Or, open and select slices of lat-lon points
    elif isinstance(args.latitude, slice) and isinstance(args.longitude, slice):
        dataset = xr.open_dataset(args.dataset).sel(
            lat=args.latitude, lon=args.longitude
        )

    if len(args.output_depth) != 3:
        raise ValueError("Output depth must consists 3-float range: START END STEP")

    # Prepare additional arguments.
    # In order, to not duplicate default values of Virtual_Firn_Core_generator_1D,
    # an optional argument is passed only if it was specifyed in the CLI.
    opt_args = {}

    def _add_if_not_none(name: str, value: Any):
        if value is not None:
            opt_args[name] = value

    _add_if_not_none("sp", args.surface_pressure)
    _add_if_not_none("rho_surface", args.surface_density)

    t0 = time_ns()
    generate_from_dataset(
        dataset,
        output_format=args.output_format,
        depth_output=np.arange(*args.output_depth),
        **opt_args,
    )
    t1 = time_ns()
    print(f"All took: {(t1 - t0) / 1e6}ms")


if __name__ == "__main__":
    main()
