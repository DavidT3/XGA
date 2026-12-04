#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/3/26, 10:51 AM. Copyright (c) The Contributors.
"""Utilities for packaging slimmed XGA test data archives and extracting them in CI."""

import argparse
import os
import tarfile
from datetime import datetime
from pathlib import Path

from astropy.io import fits

# Standard filenames for the compressed test dataset archives uploaded to the GitHub Release
DAXA_ARCHIVE_NAME = "xga-test-daxa-output.tar.gz"
XGA_OUTPUT_ARCHIVE_NAME = "xga-test-xga-output.tar.gz"


def _collect_daxa_test_files(repo_root: Path) -> list[Path]:
    """
    Collect the minimal subset of processed DAXA observation files and XGA test census/blacklist CSVs
    required by ``tests/test_data/config/xga.cfg``.

    :param Path repo_root: Path to the XGA repository root directory.
    :return: Sorted list of file paths relative to ``repo_root``.
    :rtype: list[Path]
    """
    selected: list[Path] = []

    # All processed DAXA observation directories used by the test suite live under this path
    proc_root = repo_root / "tests" / "test_data" / "daxa_output" / "archives" / "xga_tests" / "processed_data"

    # For XMM-Newton we only need the final merged cleaned event lists, spacecraft attitude files,
    #  CCF index files, and SAS summary files referenced in tests/test_data/config/xga.cfg
    #  (skipping raw ODFs and intermediate unmerged event lists saves ~1.5 GB)
    xmm_root = proc_root / "xmm_pointed"
    if xmm_root.is_dir():
        for pat in (
            "*/events/*finalevents.fits",
            "*/P*OBX000ATTTSR0000.FIT",
            "*/ccf.cif",
            "*/*SUM.SAS",
        ):
            selected.extend(p.relative_to(repo_root) for p in xmm_root.glob(pat) if p.is_file())

    # For eRASS1 we only need the cleaned event lists configured under [ERASS_FILES] in xga.cfg
    erass_root = proc_root / "erosita_all_sky_de_dr1"
    if erass_root.is_dir():
        for pat in ("*/events/*finalevents.fits",):
            selected.extend(p.relative_to(repo_root) for p in erass_root.glob(pat) if p.is_file())

    # For Chandra we include the cleaned event lists, housekeeping files (aspect solution, bad-pixel map,
    #  and mask), and pre-generated images/exposure maps configured under [CHANDRA_FILES] in xga.cfg
    chandra_root = proc_root / "chandra"
    if chandra_root.is_dir():
        for pat in (
            "*/events/*cleanevents.fits",
            "*/misc/*aspectsolution.fits",
            "*/misc/*badpix.fits",
            "*/misc/*mask.fits",
            "*/images/*image.fits",
            "*/images/*expmap.fits",
        ):
            selected.extend(p.relative_to(repo_root) for p in chandra_root.glob(pat) if p.is_file())

    # Include any pre-built observation census and blacklist CSVs in the test configuration directories
    #  if they exist on disk (they are gitignored, though XGA will also regenerate them on import if absent)
    config_root = repo_root / "tests" / "test_data" / "config"
    for tel_dir in ("xmm", "erass", "chandra", "erosita"):
        tel_cfg = config_root / tel_dir
        if tel_cfg.is_dir():
            selected.extend(p.relative_to(repo_root) for p in tel_cfg.glob("*.csv") if p.is_file())

    # Deduplicate and return in deterministic sorted order
    return sorted(set(selected))


def _collect_xga_output_files(repo_root: Path) -> list[Path]:
    """
    Collect all pre-generated files under ``tests/test_data/xga_output/``, excluding transient ``tempdir_*``
    working directories.

    :param Path repo_root: Path to the XGA repository root directory.
    :return: Sorted list of file paths relative to ``repo_root``.
    :rtype: list[Path]
    """
    xga_out_root = repo_root / "tests" / "test_data" / "xga_output"
    if not xga_out_root.is_dir():
        return []

    selected: list[Path] = []
    for path in xga_out_root.rglob("*"):
        # Only archive actual files; directory entries are created automatically during extraction
        if not path.is_file():
            continue

        # Skip any leftover temporary SAS/eSASS/XSPEC working directories created during local test runs
        if any(part.startswith("tempdir_") for part in path.parts):
            continue

        selected.append(path.relative_to(repo_root))

    return sorted(selected)


def package_assets(
    repo_root: Path,
    output_dir: Path,
) -> None:
    """
    Build compressed tarballs for the XGA test dataset (``daxa_output`` and ``xga_output``).

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path output_dir: Directory where ``*.tar.gz`` archives will be written.
    """
    # Ensure the destination directory for the built tarballs exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Package the slimmed DAXA processed observation files preserving paths relative to repo_root
    daxa_files = _collect_daxa_test_files(repo_root)
    if daxa_files:
        daxa_tar_path = output_dir / DAXA_ARCHIVE_NAME
        with tarfile.open(daxa_tar_path, "w:gz") as tar:
            for rel_path in daxa_files:
                tar.add(repo_root / rel_path, arcname=str(rel_path))
        print(f"Packaged {len(daxa_files)} files into {daxa_tar_path}")

    # Package the pre-generated XGA products in tests/test_data/xga_output/ preserving paths relative to repo_root
    xga_files = _collect_xga_output_files(repo_root)
    if xga_files:
        xga_tar_path = output_dir / XGA_OUTPUT_ARCHIVE_NAME
        with tarfile.open(xga_tar_path, "w:gz") as tar:
            for rel_path in xga_files:
                tar.add(repo_root / rel_path, arcname=str(rel_path))
        print(f"Packaged {len(xga_files)} files into {xga_tar_path}")


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """
    Safely extract a ``.tar.gz`` archive into ``dest_dir`` after validating that all member paths stay
    within ``dest_dir``.

    :param Path tar_path: Path to the ``.tar.gz`` archive.
    :param Path dest_dir: Destination directory for extraction.
    """
    # Ensure the target extraction directory exists and resolve any symlinks in its path
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()

    # Verify that every member inside the tarball resolves within dest_dir before extracting
    #  to guard against path-traversal entries (such as '../'), and use Python's 'data' filter
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_target = (resolved_dest / member.name).resolve()
            if os.path.commonpath([str(resolved_dest), str(member_target)]) != str(resolved_dest):
                raise ValueError(f"Refusing to extract unsafe tar member path: {member.name}")
        tar.extractall(path=resolved_dest, filter="data")


def extract_assets(
    repo_root: Path,
    assets_dir: Path,
) -> None:
    """
    Extract any available test dataset archives from ``assets_dir`` into ``repo_root``.

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path assets_dir: Directory containing downloaded ``*.tar.gz`` release assets.
    """
    # Extract the DAXA observation data and pre-generated XGA output archives directly into the repository root
    #  because their internal paths already begin with 'tests/test_data/...'
    for repo_archive in (DAXA_ARCHIVE_NAME, XGA_OUTPUT_ARCHIVE_NAME):
        archive_path = assets_dir / repo_archive
        if archive_path.is_file():
            print(f"Extracting {archive_path} into {repo_root}")
            _safe_extract_tar(archive_path, repo_root)

    # WORKAROUND / BODGE FOR XMM SAS mifbuild IN CI:
    #  xga.generate.sas.misc.mifbuild (xga/generate/sas/misc.py:67) checks whether the FITS 'DATE' header of
    #  tests/test_data/xga_output/xmm/ccf.mif matches today's date (datetime.today().strftime("%Y-%m-%d")).
    #  When they do not match, mifbuild runs 'cifbuild masterindex=yes calindexset=ccf.mif', which traverses and
    #  reads the FITS header of all ~4,000 CCF files in $SAS_CCFPATH. Over the mount-s3 FUSE mount of
    #  s3://nasa-heasarc/xmm/data/CCF, that full-directory scan takes ~14 minutes per job, whereas subsequent
    #  per-ObsID cifbuild calls that reuse an existing ccf.mif only touch ~30 CCF files and complete in ~0.1s.
    #  Until mifbuild's daily-regeneration policy or CI calibration staging is revisited, we stamp today's date
    #  into the extracted ccf.mif primary header so mifbuild reuses the pre-generated master index file.
    mif_path = repo_root / "tests" / "test_data" / "xga_output" / "xmm" / "ccf.mif"
    if mif_path.is_file():
        today_str = datetime.today().strftime("%Y-%m-%dT00:00:00")
        with fits.open(mif_path, mode="update") as mif_hdul:
            mif_hdul[0].header["DATE"] = today_str
            mif_hdul.flush()
        print(f"Updated DATE header of {mif_path} to {today_str} to prevent full S3 mifbuild rebuild in CI")


def main() -> None:
    """CLI entry point for packaging or extracting XGA CI test data archives."""
    parser = argparse.ArgumentParser(description="Package or extract XGA CI test data archives.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Configure the 'package' subcommand used locally by maintainers when building release tarballs
    pkg_parser = subparsers.add_parser("package", help="Package local test data into tar.gz archives.")
    pkg_parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the XGA repository root.",
    )
    pkg_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist/test-assets"),
        help="Output directory for generated tar.gz archives.",
    )

    # Configure the 'extract' subcommand used inside the Fornax container during GitHub Actions runs
    ext_parser = subparsers.add_parser("extract", help="Extract downloaded CI test data archives.")
    ext_parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the XGA repository root.",
    )
    ext_parser.add_argument(
        "--assets-dir",
        type=Path,
        required=True,
        help="Directory containing downloaded tar.gz release assets.",
    )

    # Parse CLI arguments and dispatch to the requested subcommand with resolved absolute paths
    args = parser.parse_args()
    if args.command == "package":
        package_assets(
            repo_root=args.repo_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
    elif args.command == "extract":
        extract_assets(
            repo_root=args.repo_root.resolve(),
            assets_dir=args.assets_dir.resolve(),
        )


if __name__ == "__main__":
    main()
