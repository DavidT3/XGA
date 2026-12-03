#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/03/26. Copyright (c) The Contributors.
"""Utilities for packaging slimmed XGA test/calibration archives and extracting them in CI."""

import argparse
import os
import tarfile
from pathlib import Path

from astropy.io import fits

# Standard filenames for the compressed archives uploaded to the GitHub Release
#  that hosts the XGA test dataset and mission calibration files
DAXA_ARCHIVE_NAME = "xga-test-daxa-output.tar.gz"
XGA_OUTPUT_ARCHIVE_NAME = "xga-test-xga-output.tar.gz"
XMM_CCF_ARCHIVE_NAME = "xga-test-xmm-ccf.tar.gz"
EROSITA_CALDB_ARCHIVE_NAME = "xga-test-erosita-caldb.tar.gz"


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


def _collect_referenced_ccf_filenames(repo_root: Path) -> list[str]:
    """
    Inspect all ``ccf.cif`` FITS files in ``tests/test_data/`` and return the unique ``.CCF`` filenames
    referenced in their ``CAL_INDEX`` tables.

    :param Path repo_root: Path to the XGA repository root directory.
    :return: Sorted list of unique ``.CCF`` filenames.
    :rtype: list[str]
    """
    # Find every XMM calibration index file in the test dataset (both in the DAXA processed_data
    #  directories and any copied into xga_output)
    test_data_root = repo_root / "tests" / "test_data"
    cif_files = list(test_data_root.rglob("ccf.cif"))
    ccf_names: set[str] = set()

    # Open each ccf.cif FITS file and read the FILE column of the CAL_INDEX table so we only
    #  package the ~164 .CCF calibration files actually required by the test observations
    #  rather than the full multi-gigabyte XMM CCF repository
    for cif_path in cif_files:
        with fits.open(cif_path) as hdul:
            if "CAL_INDEX" in hdul and "FILE" in hdul["CAL_INDEX"].data.names:
                for raw_name in hdul["CAL_INDEX"].data["FILE"]:
                    clean_name = str(raw_name).strip()
                    if clean_name:
                        ccf_names.add(clean_name)

    return sorted(ccf_names)


def package_assets(
    repo_root: Path,
    output_dir: Path,
    xmm_ccf_dir: Path | None = None,
    erosita_caldb_dir: Path | None = None,
) -> None:
    """
    Build compressed tarballs for the XGA test dataset and optional mission calibration subsets.

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path output_dir: Directory where ``*.tar.gz`` archives will be written.
    :param Path xmm_ccf_dir: Optional local ``SAS_CCFPATH`` directory from which to package the referenced
        XMM ``.CCF`` files.
    :param Path erosita_caldb_dir: Optional local eROSITA DR1 CalDB directory to package.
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

    # If a local SAS_CCFPATH directory was supplied, package only the .CCF files referenced by the test ccf.cif files
    if xmm_ccf_dir is not None:
        ccf_names = _collect_referenced_ccf_filenames(repo_root)
        if not ccf_names:
            raise FileNotFoundError("No ccf.cif files found under tests/test_data/ to determine required CCF files.")

        ccf_tar_path = output_dir / XMM_CCF_ARCHIVE_NAME
        with tarfile.open(ccf_tar_path, "w:gz") as tar:
            for ccf_name in ccf_names:
                ccf_file = xmm_ccf_dir / ccf_name
                if not ccf_file.is_file():
                    raise FileNotFoundError(f"Referenced CCF file not found in {xmm_ccf_dir}: {ccf_name}")
                # Store each .CCF file at the root of the archive so it extracts flat into $SAS_CCFPATH
                tar.add(ccf_file, arcname=ccf_name)
        print(f"Packaged {len(ccf_names)} XMM CCF files into {ccf_tar_path}")

    # If a local eROSITA DR1 CalDB directory was supplied, package its directory tree relative to the CalDB root
    if erosita_caldb_dir is not None:
        if not erosita_caldb_dir.is_dir():
            raise FileNotFoundError(f"eROSITA CalDB directory does not exist: {erosita_caldb_dir}")

        caldb_tar_path = output_dir / EROSITA_CALDB_ARCHIVE_NAME
        with tarfile.open(caldb_tar_path, "w:gz") as tar:
            for item in sorted(erosita_caldb_dir.rglob("*")):
                if item.is_file() or item.is_symlink():
                    rel_item = item.relative_to(erosita_caldb_dir)
                    tar.add(item, arcname=str(rel_item))
        print(f"Packaged eROSITA CalDB from {erosita_caldb_dir} into {caldb_tar_path}")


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
    support_data_dir: Path,
) -> None:
    """
    Extract any available test and calibration archives from ``assets_dir`` into ``repo_root`` and
    ``support_data_dir``.

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path assets_dir: Directory containing downloaded ``*.tar.gz`` release assets.
    :param Path support_data_dir: Support data directory (e.g. ``/opt/support-data`` in ``fornax-hea``).
    """
    # Extract the DAXA observation data and pre-generated XGA output archives directly into the repository root
    #  because their internal paths already begin with 'tests/test_data/...'
    for repo_archive in (DAXA_ARCHIVE_NAME, XGA_OUTPUT_ARCHIVE_NAME):
        archive_path = assets_dir / repo_archive
        if archive_path.is_file():
            print(f"Extracting {archive_path} into {repo_root}")
            _safe_extract_tar(archive_path, repo_root)

    # Extract the XMM-Newton CCF files into $SUPPORT_DATA_DIR/xmm_ccf
    #  (which fornax_env_setup.sh exports as SAS_CCFPATH)
    xmm_ccf_archive = assets_dir / XMM_CCF_ARCHIVE_NAME
    if xmm_ccf_archive.is_file():
        xmm_ccf_dest = support_data_dir / "xmm_ccf"
        print(f"Extracting {xmm_ccf_archive} into {xmm_ccf_dest}")
        _safe_extract_tar(xmm_ccf_archive, xmm_ccf_dest)

    # Extract the eROSITA DR1 CalDB into $SUPPORT_DATA_DIR/erosita_caldb4DR1
    #  (which fornax_env_setup.sh exports as CALDB)
    erosita_caldb_archive = assets_dir / EROSITA_CALDB_ARCHIVE_NAME
    if erosita_caldb_archive.is_file():
        erosita_caldb_dest = support_data_dir / "erosita_caldb4DR1"
        print(f"Extracting {erosita_caldb_archive} into {erosita_caldb_dest}")
        _safe_extract_tar(erosita_caldb_archive, erosita_caldb_dest)


def main() -> None:
    """CLI entry point for packaging or extracting XGA CI test and calibration archives."""
    parser = argparse.ArgumentParser(description="Package or extract XGA CI test and calibration archives.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Configure the 'package' subcommand used locally by maintainers when building release tarballs
    pkg_parser = subparsers.add_parser("package", help="Package local test and calibration data into tar.gz archives.")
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
    pkg_parser.add_argument(
        "--xmm-ccf-dir",
        type=Path,
        default=None,
        help="Optional path to local SAS_CCFPATH directory to package referenced .CCF files.",
    )
    pkg_parser.add_argument(
        "--erosita-caldb-dir",
        type=Path,
        default=None,
        help="Optional path to local eROSITA DR1 CalDB directory to package.",
    )

    # Configure the 'extract' subcommand used inside the Fornax container during GitHub Actions runs
    ext_parser = subparsers.add_parser("extract", help="Extract downloaded CI test and calibration archives.")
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
    ext_parser.add_argument(
        "--support-data-dir",
        type=Path,
        default=Path(os.environ.get("SUPPORT_DATA_DIR", "/opt/support-data")),
        help="Target support-data directory for mission calibration files.",
    )

    # Parse CLI arguments and dispatch to the requested subcommand with resolved absolute paths
    args = parser.parse_args()
    if args.command == "package":
        package_assets(
            repo_root=args.repo_root.resolve(),
            output_dir=args.output_dir.resolve(),
            xmm_ccf_dir=args.xmm_ccf_dir.resolve() if args.xmm_ccf_dir is not None else None,
            erosita_caldb_dir=args.erosita_caldb_dir.resolve() if args.erosita_caldb_dir is not None else None,
        )
    elif args.command == "extract":
        extract_assets(
            repo_root=args.repo_root.resolve(),
            assets_dir=args.assets_dir.resolve(),
            support_data_dir=args.support_data_dir.resolve(),
        )


if __name__ == "__main__":
    main()
