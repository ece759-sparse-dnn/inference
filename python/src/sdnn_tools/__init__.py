"""Utilities for Sparse DNN Graph Challenge."""

import argparse
from pathlib import Path

from . import constants, convert, download, fetch, layout, reference


def main() -> None:
    parser = argparse.ArgumentParser(prog="sdnn-tools")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data root (default: $SDNN_DATA_DIR, else <repo>/data)",
    )

    subparsers = parser.add_subparsers(
        title="subcommands", description="Available subcommands", required=True
    )

    download_parser = subparsers.add_parser(
        "download",
        help="Download unserialized graph challenge datasets into <data>/raw",
    )
    download_parser.add_argument(
        "-s",
        type=int,
        nargs="+",
        help="Size(s) of dataset (Neurons) to download data for",
        default=[1024],
        choices=constants.SIZES,
        metavar="SIZE",
    )
    download_parser.set_defaults(func=download.download)

    convert_parser = subparsers.add_parser(
        "convert", help="Serialize <data>/raw TSVs into <data>/bin .npy files"
    )
    convert_parser.add_argument(
        "-s",
        type=int,
        nargs="+",
        help="Size(s) of dataset (Neurons) to convert data for",
        default=[1024],
        choices=constants.SIZES,
        metavar="SIZE",
    )
    convert_parser.add_argument(
        "--force", action="store_true", help="Re-convert even if already present"
    )
    convert_parser.set_defaults(func=convert.convert)

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Download and serialize datasets into <data>/bin in one pass, without raw TSVs",
    )
    fetch_parser.add_argument(
        "-s",
        type=int,
        nargs="+",
        help="Size(s) of dataset (Neurons) to fetch",
        default=[1024],
        choices=constants.SIZES,
        metavar="SIZE",
    )
    fetch_parser.add_argument(
        "--force", action="store_true", help="Re-fetch even if already present"
    )
    fetch_parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Times to restart a size after a failed transfer (default: 2)",
    )
    fetch_parser.set_defaults(func=fetch.fetch)

    verify_parser = subparsers.add_parser(
        "verify", help="Run the reference inference and compare against truth"
    )
    verify_parser.add_argument(
        "-s",
        type=int,
        nargs="+",
        help="Size(s) of dataset (Neurons) to verify",
        default=[1024],
        choices=constants.SIZES,
        metavar="SIZE",
    )
    verify_parser.add_argument(
        "--layers",
        type=int,
        default=120,
        choices=constants.DEPTHS,
        help="Network depth to run (default: 120)",
    )
    verify_parser.set_defaults(func=reference.verify)

    args: argparse.Namespace = parser.parse_args()
    layout.set_data_root(args.data_dir)
    args.func(args)
