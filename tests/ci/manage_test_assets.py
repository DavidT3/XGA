#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/12/26, 2:00 PM. Copyright (c) The Contributors.
"""Utilities for packaging slimmed XGA test data archives and extracting them in CI."""

import argparse
import os
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd

# Standard filenames for the compressed test dataset archives uploaded to the GitHub Release
DAXA_ARCHIVE_NAME = "xga-test-daxa-output.tar.gz"
XGA_OUTPUT_ARCHIVE_NAME = "xga-test-xga-output.tar.gz"

#  Keep the APEC version in one place so archive and table names remain synchronized when HEASoft changes
XSPEC_APEC_VERSION = "3.1.3"
XSPEC_APEC_ARCHIVE_NAME = f"xga-test-xspec-apec-{XSPEC_APEC_VERSION}.tar.gz"
XSPEC_APEC_FILES: tuple[str, ...] = (
    f"apec_v{XSPEC_APEC_VERSION}_coco.fits",
    f"apec_v{XSPEC_APEC_VERSION}_line.fits",
)
_DEFAULT_FORNAX_MODELDATA_DIR = Path("/shared-storage/support-data/heasoft-6.36/spectral/modelData")

# Valid GitHub Actions test group names for per-group xga_output filtering
VALID_TEST_GROUPS: tuple[str, ...] = (
    #  Core source, product, source, sample, and model tests
    "core-and-product-tests",
    #  XMM photometry and light-curve tests
    "sas-phot-lc",
    #  XMM spectroscopy tests
    "sas-spec",
    #  eROSITA photometry, light-curve, and miscellaneous tests
    "esass-phot-lc-misc",
    #  eROSITA spectroscopy tests
    "esass-spec",
    #  Global XSPEC fitting tests
    "xspec-general-fit",
    #  Annular and cross-ARF profile fitting tests
    "xspec-profile-fit",
    #  Higher-level physical analysis tests
    "sourcetools-physics",
)

# Missions with explicit inventory filtering rules. Other discovered missions are preserved rather than filtered
FILTERED_OUTPUT_TELESCOPES: tuple[str, ...] = ("xmm", "erass")

# AnnularSpectra set_ident values required as inputs by downstream test groups:
#  - 43417875: 4-annulus XMM set inspected by tests/test_sources/test_retrieval_correctness.py (core-and-product-tests)
#  - 46714976, 26023640: 3-annulus XMM (with cross-ARFs) and eRASS sets fitted in tests/test_xspec/test_fit_profile.py
#  - 59797959, 85262974, 45745299, 42813653: annular sets whose XSPEC fit results are loaded by tests/test_sourcetools/
_KEPT_ANNULAR_SPEC_IDENTS: tuple[str, ...] = (
    "43417875",
    "46714976",
    "26023640",
    "59797959",
    "85262974",
    "45745299",
    "42813653",
)

# Global circular spectrum outer-radius tags required as inputs by downstream test groups:
#  - ro0.04062762519124138: 500 kpc spectra for 1eRASS-J150407.6-024816
#  - ro0.04875315022948965: R500 (600 kpc) spectra for 1eRASS-J150407.6-024816
#  - ro0.12227784385281919: 500 kpc spectra for A3158
_KEPT_GLOBAL_SPEC_RADII: tuple[str, ...] = (
    "ro0.04062762519124138",
    "ro0.04875315022948965",
    "ro0.12227784385281919",
)


def is_os_metadata_file(path: Path) -> bool:
    """
    Determine whether a path is an operating-system metadata file that should not be treated as an XGA product.

    :param Path path: File path to inspect.
    :return: ``True`` for Finder metadata and AppleDouble companion files.
    :rtype: bool
    """
    #  macOS Finder metadata and AppleDouble files are not science products
    return path.name == ".DS_Store" or path.name.startswith("._")


def discover_output_telescopes(xga_out_root: Path) -> list[str]:
    """
    Discover telescope directories present in the XGA output tree.

    :param Path xga_out_root: Root directory containing per-telescope output directories.
    :return: Sorted telescope directory names.
    :rtype: list[str]
    """
    #  Discover directories dynamically so newly supported missions are not silently skipped
    return sorted(path.name for path in xga_out_root.iterdir() if path.is_dir())


def is_needed_by_any_test_group(
    tel: str,
    dir_name: str,
    row: dict[str, str],
) -> bool:
    """
    Determine whether an ``inventory.csv`` row in ``tests/test_data/xga_output/<tel>/<dir_name>/`` is required
    as an input by at least one GitHub Actions test group (excluding products that exist solely as the final
    endpoints of generation or fitting tests, such as non-``0.5-2.0 keV`` images/exposure maps, PSF grids,
    PSF-corrected images, ungrouped/non-default spectra, and sample annular spectrum endpoints).

    :param str tel: Telescope directory name.
    :param str dir_name: Subdirectory name under ``<tel>`` (an ObsID or ``"combined"``).
    :param dict[str, str] row: Parsed ``inventory.csv`` row.
    :return: ``True`` if the product is consumed as an input by at least one CI test group.
    :rtype: bool
    """
    rtype = row.get("type", "")
    info_key = row.get("info_key", "")
    src_name = row.get("src_name", "")
    file_name = row.get("file_name", "")

    # Only baseline 0.5-2.0 keV images and exposure maps (not non-default bands or PSF-corrected images) are
    #  consumed as inputs across test groups
    if rtype in ("image", "expmap"):
        return info_key == "bound_0.5-2.0" and "psfcorr" not in file_name

    # Combined eRASS event lists are required when initializing sources with eRASS data
    if rtype == "events":
        return tel == "erass" and dir_name == "combined"

    # LightCurve products for 1eRASS-J150407.6-024816 are inspected by core-and-product-tests
    if rtype == "lightcurve":
        return src_name == "1eRASS-J150407.6-024816"

    # Keep only standard grouped (min_counts=5, one_rmf=True) global and annular spectra used by downstream tests
    if rtype == "spectrum":
        if "grpFalse" in file_name or "mincnt50" in file_name or "onermfFalse" in file_name:
            return False
        if "_ident" in file_name:
            return any(f"ident{ident}" in file_name for ident in _KEPT_ANNULAR_SPEC_IDENTS)
        return any(rad_tag in file_name for rad_tag in _KEPT_GLOBAL_SPEC_RADII)

    return False


def collect_daxa_test_files(repo_root: Path) -> list[Path]:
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


def collect_xga_output_files(repo_root: Path) -> list[Path]:
    """
    Collect pre-generated files under ``tests/test_data/xga_output/`` that are required as inputs by at least
    one GitHub Actions test group, excluding transient ``tempdir_*`` working directories, machine-specific
    calibration indices, and test-endpoint products (non-``0.5-2.0 keV`` images/exposure maps, PSF grids,
    PSF-corrected images, ungrouped/non-default spectra, ``profiles/`` pickles, and ``test_figures/`` / ``test_data/``
    outputs).

    :param Path repo_root: Path to the XGA repository root directory.
    :return: Sorted list of file paths relative to ``repo_root``.
    :rtype: list[Path]
    """
    xga_out_root = repo_root / "tests" / "test_data" / "xga_output"
    if not xga_out_root.is_dir():
        return []

    #  Build the archive through two paths: missions with explicit filtering rules use inventory-driven selection,
    #  while other discovered missions retain their products so future telescope support does not silently drop data
    selected: set[Path] = set()
    for tel in discover_output_telescopes(xga_out_root):
        tel_dir = xga_out_root / tel
        if not tel_dir.is_dir():
            continue

        if tel not in FILTERED_OUTPUT_TELESCOPES:
            #  No mission-specific filtering rules exist for this telescope. Preserve its products while still
            #  excluding transient directories, calibration indices, and OS metadata
            selected.update(
                path.relative_to(repo_root)
                for path in tel_dir.rglob("*")
                if path.is_file()
                and not any(part.startswith("tempdir_") for part in path.parts)
                and path.name not in ("ccf.mif", "ccf.cif")
                and not is_os_metadata_file(path)
            )
            continue

        # Include all pre-generated XSPEC fit outputs and inventories (consumed by sourcetools-physics)
        xspec_dir = tel_dir / "XSPEC"
        if xspec_dir.is_dir():
            for path in xspec_dir.rglob("*"):
                if path.is_file() and not is_os_metadata_file(path):
                    selected.add(path.relative_to(repo_root))

        # For each per-ObsID and 'combined' directory, inspect inventory.csv and collect only the files belonging
        #  to rows needed as inputs by at least one CI test group
        for child_dir in sorted(tel_dir.iterdir()):
            if (
                not child_dir.is_dir()
                or child_dir.name in ("XSPEC", "profiles")
                or child_dir.name.startswith("tempdir_")
            ):
                continue

            inv_path = child_dir / "inventory.csv"
            if not inv_path.is_file():
                continue

            #  Collect companion files alongside each retained inventory row while excluding calibration indices
            #  and operating-system metadata that should never be packaged
            all_dir_files = {
                p.relative_to(child_dir).as_posix()
                for p in child_dir.rglob("*")
                if p.is_file() and p.name not in ("ccf.mif", "ccf.cif") and not is_os_metadata_file(p)
            }
            keep_rel_files: set[str] = {"inventory.csv"}
            #  Read inventory fields as strings so ObsIDs with leading zeroes and empty fields are preserved. Convert
            #  rows to dictionaries so the existing filtering and companion-file helpers can be reused unchanged
            inventory = pd.read_csv(inv_path, dtype=str, keep_default_na=False)
            for row in inventory.to_dict(orient="records"):
                if is_needed_by_any_test_group(tel, child_dir.name, row):
                    keep_rel_files |= claimed_files_for_row(row, all_dir_files)

            for rel_fn in keep_rel_files:
                target = child_dir / rel_fn
                if target.is_file():
                    selected.add(target.relative_to(repo_root))

    return sorted(selected)


def should_keep_inventory_row(
    test_group: str,
    tel: str,
    dir_name: str,
    row: dict[str, str],
) -> bool:
    """
    Determine whether an ``inventory.csv`` row in ``tests/test_data/xga_output/<tel>/<dir_name>/`` should be
    retained for the specified GitHub Actions ``test_group``.

    :param str test_group: Name of the GitHub Actions test group (one of ``VALID_TEST_GROUPS``).
    :param str tel: Telescope directory name.
    :param str dir_name: Subdirectory name under ``<tel>`` (an ObsID or ``"combined"``).
    :param dict[str, str] row: Parsed ``inventory.csv`` row.
    :return: ``True`` if the product row and its files should be kept on disk for ``test_group``.
    :rtype: bool
    """
    # Exclude any inventory row whose files are purely test endpoints and are omitted when packaging
    #  xga-test-xga-output.tar.gz
    if not is_needed_by_any_test_group(tel, dir_name, row):
        return False

    # The sourcetools-physics group runs higher-level physical measurements (radial_brightness, deprojection,
    #  gas density, hydrostatic mass, temperature/entropy profiles) that depend on all packaged input products
    if test_group == "sourcetools-physics":
        return True

    rtype = row.get("type", "")
    info_key = row.get("info_key", "")
    src_name = row.get("src_name", "")
    file_name = row.get("file_name", "")
    obs_id_val = row.get("obs_id") or row.get("obs_ids", "")

    # 1. Baseline 0.5-2.0 keV images, exposure maps, and combined eRASS event lists:
    #    Every test group initializes GalaxyCluster or ClusterSample instances whose __init__ automatically calls
    #    evselect_image, eexpmap, emosaic, or evtool_expmap if 0.5-2.0 keV photometry is missing on disk.
    #    Keeping the baseline 0.5-2.0 keV images and exposure maps avoids redundant SAS/eSASS image generation during
    #    source setup while omitting non-default energy bands (e.g. 2.0-10.0 keV, 0.5-5.0 keV), PSF grids, and
    #    PSF-corrected images so that sas-phot-lc and esass-phot-lc-misc generate those from scratch.
    if rtype in ("image", "expmap") and info_key == "bound_0.5-2.0" and "psfcorr" not in file_name:
        # In esass-phot-lc-misc, TestESASSPiecewise.test_evtool_expmap_stacking_run calls evtool_expmap(src) on
        #  1eRASS-J150407.6-024816 (ObsIDs 227093/227090/224093) to test combined eRASS event list, image, and
        #  exposure map stacking, so we omit 1eRASS-J150407.6-024816 from erass/combined/ for that group while
        #  keeping A3158 (ObsIDs 057144/052144/058141) for test_src_rate_maps_exist
        if test_group == "esass-phot-lc-misc" and tel == "erass" and dir_name == "combined":
            return "057144" in obs_id_val
        return True

    if rtype == "events" and tel == "erass" and dir_name == "combined":
        if test_group == "esass-phot-lc-misc":
            return src_name == "A3158"
        return True

    # 2. Light curves:
    #    Only core-and-product-tests (tests/test_products/test_lightcurve.py) loads pre-generated LightCurve and
    #    AggregateLightCurve products for 1eRASS-J150407.6-024816; sas-phot-lc and esass-phot-lc-misc must not see
    #    pre-generated light curves so evselect_lightcurve and srctool_lightcurve execute fresh pipeline runs
    if rtype == "lightcurve":
        return test_group == "core-and-product-tests" and src_name == "1eRASS-J150407.6-024816"

    # 3. Spectra and AnnularSpectra:
    #    - core-and-product-tests (tests/test_products/test_spec.py) inspects pre-generated 500 kpc circular spectra
    #      (ro0.04062762519124138) and the 4-annulus XMM AnnularSpectra set (ident43417875) for 1eRASS-J150407.6-024816.
    #    - xspec-general-fit (tests/test_xspec/test_fit_general.py) uses pre-generated 500 kpc circular spectra for
    #      A3158 (ro0.12227784385281919) so ClusterSample fits only need to generate 1eRASS-J150407.6-024816 spectra
    #      via _pregen_spectra, exercising integrated spectrum generation + XSPEC fitting without timing out.
    #    - xspec-profile-fit (tests/test_xspec/test_fit_profile.py) uses the pre-generated 3-annulus AnnularSpectra
    #      sets for 1eRASS-J150407.6-024816 (XMM ident46714976 with cross-ARFs and eRASS ident26023640) so XSPEC
    #      annular and cross-ARF profile fits run directly against existing spectra, while TestXSPECProfileSample
    #      still exercises _pregen_spec_prof on the uncached 4-annulus R500 sample configuration.
    #    - sas-spec and esass-spec receive NO pre-generated spectra so evselect_spectrum, specgroup_pha,
    #      ResponseGenerator, and srctool_spectrum are tested from scratch.
    if rtype == "spectrum":
        if test_group == "core-and-product-tests":
            return src_name == "1eRASS-J150407.6-024816" and (
                "ro0.04062762519124138" in file_name or "ident43417875" in file_name
            )
        if test_group == "xspec-general-fit":
            return src_name == "A3158" and "ro0.12227784385281919" in file_name
        if test_group == "xspec-profile-fit":
            return src_name == "1eRASS-J150407.6-024816" and (
                "ident46714976" in file_name or "ident26023640" in file_name
            )
        return False

    return False


def claimed_files_for_row(row: dict[str, str], dir_files: set[str]) -> set[str]:
    """
    Return the set of filenames inside a single ``<tel>/<obs_id_or_combined>/`` directory that belong to a
    kept ``inventory.csv`` row (including companion background, response, cross-ARF, detector map, and log files).

    :param dict[str, str] row: Kept ``inventory.csv`` row dictionary.
    :param set[str] dir_files: Set of all filenames currently present in that directory.
    :return: Subset of ``dir_files`` associated with ``row``.
    :rtype: set[str]
    """
    fn = row["file_name"]
    rtype = row["type"]
    obs_id = row.get("obs_id") or row.get("obs_ids", "")
    inst = row.get("inst") or row.get("insts", "")
    src_name = row["src_name"]
    stem = Path(fn).stem

    # Always keep the primary product file and its SAS/eSASS stdout/stderr logs if present
    claimed: set[str] = {fn, f"{stem}_stdout.log", f"{stem}_stderr.log"}

    if rtype == "spectrum" and fn.endswith("_spec.fits"):
        # Spectrum rows also own their background spectrum, source/background RMFs & ARFs, XMM universal RMF,
        #  and XMM detector maps
        prefix = fn[: -len("_spec.fits")]
        claimed.update(
            {
                f"{prefix}_backspec.fits",
                f"{prefix}.arf",
                f"{prefix}.rmf",
                f"{prefix}_back.arf",
                f"{prefix}_back.rmf",
                f"{obs_id}_{inst}_{src_name}_universal.rmf",
                f"{obs_id}_{inst}_detmap.fits",
                f"{obs_id}_{inst}_bin200_detmap.fits",
            }
        )
        # Annular spectrum rows with an '_ident<id>_' tag also own any cross-ARF files and logs for that set_ident
        if "_ident" in fn:
            ident = "ident" + fn.split("_ident", 1)[1].split("_", 1)[0]
            for f in dir_files:
                if f"_{ident}_cross_" in f or f.startswith(f"{ident}_cross_arfs/"):
                    claimed.add(f)

    elif rtype == "lightcurve" and fn.endswith("_corrlcurve.fits"):
        # LightCurve rows also own their unsubtracted source/background light curves and eSASS debug FITS files
        lc_prefix = fn[: -len("_corrlcurve.fits")]
        claimed.update(
            {
                f"{lc_prefix}_lcurve.fits",
                f"{lc_prefix}_backlcurve.fits",
                f"{lc_prefix}_debug.fits",
                f"{lc_prefix}_back_debug.fits",
            }
        )

    elif rtype == "image" and "psfcorr_img.fits" in fn:
        # PSF-corrected images in XMM directories have intermediate 4-binned image chunks
        for f in dir_files:
            if f.startswith(f"{obs_id}_{inst}_4bin_"):
                claimed.add(f)

    return claimed & dir_files


def filter_xga_output_for_group(repo_root: Path, test_group: str) -> None:
    """
    Prune ``tests/test_data/xga_output/`` in place (both ``inventory.csv`` entries and files on disk) so that
    only the pre-generated products appropriate for ``test_group`` remain visible to XGA.

    :param Path repo_root: Path to the XGA repository root directory.
    :param str test_group: Name of the GitHub Actions test group (one of ``VALID_TEST_GROUPS``).
    """
    if test_group not in VALID_TEST_GROUPS:
        raise ValueError(f"Unknown test group '{test_group}'. Valid groups: {VALID_TEST_GROUPS}")

    xga_out_root = repo_root / "tests" / "test_data" / "xga_output"
    if not xga_out_root.is_dir():
        return

    removed_files = 0
    removed_rows = 0

    for tel in discover_output_telescopes(xga_out_root):
        tel_dir = xga_out_root / tel
        if not tel_dir.is_dir():
            continue

        if tel not in FILTERED_OUTPUT_TELESCOPES:
            #  No mission-specific filtering rules exist for this telescope, so leave its products untouched
            continue

        # 1. Remove pre-generated XSPEC fit results and saved 1D/3D profiles for every group except
        #    sourcetools-physics so that XSPEC and product tests never short-circuit on cached fit results
        if test_group != "sourcetools-physics":
            for sub_name in ("XSPEC", "profiles"):
                sub_dir = tel_dir / sub_name
                if sub_dir.is_dir():
                    for f in sub_dir.rglob("*"):
                        if f.is_file():
                            removed_files += 1
                    shutil.rmtree(sub_dir)

        # 2. Filter each per-ObsID and 'combined' product directory and its inventory.csv
        for child_dir in sorted(tel_dir.iterdir()):
            if not child_dir.is_dir() or child_dir.name in ("XSPEC", "profiles"):
                continue

            inv_path = child_dir / "inventory.csv"
            if not inv_path.is_file():
                continue

            #  Read all fields as strings to preserve ObsIDs, instrument identifiers, and empty values
            inventory = pd.read_csv(inv_path, dtype=str, keep_default_na=False)
            fieldnames = list(inventory.columns)
            rows = inventory.to_dict(orient="records")

            #  Filter rows for this test group and remove duplicate registrations while preserving original order
            kept_rows: list[dict[str, str]] = []
            seen_keys: set[tuple[str, str, str, str, str]] = set()
            for row in rows:
                obs_key = row.get("obs_id") or row.get("obs_ids", "")
                inst_key = row.get("inst") or row.get("insts", "")
                # For annular spectra, include the annulus index from file_name in the deduplication key so
                #  individual annuli (which share info_key) are all preserved while duplicate runs are dropped
                ann_suffix = ""
                fn = row.get("file_name", "")
                if "_ident" in fn:
                    ann_suffix = fn.split("_ident", 1)[1]
                dedup_key = (
                    row.get("type", ""),
                    row.get("src_name", ""),
                    row.get("info_key", "") + ann_suffix,
                    obs_key,
                    inst_key,
                )
                if dedup_key in seen_keys:
                    removed_rows += 1
                    continue
                if should_keep_inventory_row(test_group, tel, child_dir.name, row):
                    seen_keys.add(dedup_key)
                    kept_rows.append(row)
                else:
                    removed_rows += 1

            #  Rewrite inventory.csv with only the kept, deduplicated rows while preserving column order
            pd.DataFrame(kept_rows, columns=fieldnames).to_csv(inv_path, index=False)

            #  Determine which files belong to retained rows, including companion spectra, responses, and logs.
            #  The inventory itself is always retained so subsequent product lookup remains possible
            all_dir_files = {p.relative_to(child_dir).as_posix() for p in child_dir.rglob("*") if p.is_file()}
            keep_files: set[str] = {"inventory.csv"}
            for row in kept_rows:
                keep_files |= claimed_files_for_row(row, all_dir_files)

            #  Delete unclaimed files so products outside this test group cannot be loaded through stale inventory
            #  entries or leftover files
            for rel_fn in sorted(all_dir_files - keep_files):
                target = child_dir / rel_fn
                if target.is_file():
                    target.unlink()
                    removed_files += 1

    print(
        f"Filtered xga_output for test group '{test_group}': "
        f"removed {removed_rows} inventory rows and {removed_files} files."
    )


def resolve_local_heasoft_modeldata_dir(explicit_dir: Path | None = None) -> Path | None:
    """
    Locate the local HEASoft ``spectral/modelData`` directory containing the configured XSPEC APEC tables.

    :param Path | None explicit_dir: Optional user-supplied path to ``spectral/modelData``.
    :return: Resolved directory path if found and containing the configured APEC files, otherwise ``None``.
    :rtype: Path | None
    """
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)

    # Check $HEADAS/../spectral/modelData if HEADAS is set in the environment
    headas_env = os.environ.get("HEADAS")
    if headas_env:
        headas_path = Path(headas_env).resolve()
        candidates.append(headas_path.parent / "spectral" / "modelData")
        candidates.append(headas_path / "spectral" / "modelData")

    # Also check the active conda environment's heasoft/spectral/modelData directory
    candidates.append(Path(sys.prefix).resolve() / "heasoft" / "spectral" / "modelData")

    for cand in candidates:
        if cand.is_dir() and all((cand / fn).is_file() for fn in XSPEC_APEC_FILES):
            return cand

    return None


def package_assets(
    repo_root: Path,
    output_dir: Path,
    heasoft_modeldata_dir: Path | None = None,
) -> None:
    """
    Build compressed tarballs for the XGA test dataset (``daxa_output``, ``xga_output``, and configured XSPEC APEC
    modelData tables).

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path output_dir: Directory where ``*.tar.gz`` archives will be written.
    :param Path | None heasoft_modeldata_dir: Optional path to the local HEASoft ``spectral/modelData`` directory
        containing the configured APEC continuum and line FITS files.
    """
    # Ensure the destination directory for the built tarballs exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Package the slimmed DAXA processed observation files preserving paths relative to repo_root
    daxa_files = collect_daxa_test_files(repo_root)
    if daxa_files:
        daxa_tar_path = output_dir / DAXA_ARCHIVE_NAME
        with tarfile.open(daxa_tar_path, "w:gz") as tar:
            for rel_path in daxa_files:
                tar.add(repo_root / rel_path, arcname=str(rel_path))
        print(f"Packaged {len(daxa_files)} files into {daxa_tar_path}")

    # Package the pre-generated XGA products in tests/test_data/xga_output/ preserving paths relative to repo_root
    xga_files = collect_xga_output_files(repo_root)
    if xga_files:
        xga_tar_path = output_dir / XGA_OUTPUT_ARCHIVE_NAME
        with tarfile.open(xga_tar_path, "w:gz") as tar:
            for rel_path in xga_files:
                tar.add(repo_root / rel_path, arcname=str(rel_path))
        print(f"Packaged {len(xga_files)} files into {xga_tar_path}")

    # Package the configured XSPEC APEC continuum and line FITS tables so CI jobs can extract them from the GitHub
    #  Release without querying HEASARC on cache misses
    modeldata_dir = resolve_local_heasoft_modeldata_dir(heasoft_modeldata_dir)
    if modeldata_dir is not None:
        apec_tar_path = output_dir / XSPEC_APEC_ARCHIVE_NAME
        with tarfile.open(apec_tar_path, "w:gz") as tar:
            for apec_fn in XSPEC_APEC_FILES:
                tar.add(modeldata_dir / apec_fn, arcname=apec_fn)
        print(f"Packaged {len(XSPEC_APEC_FILES)} XSPEC APEC files from {modeldata_dir} into {apec_tar_path}")
    else:
        print(
            f"Warning: Could not locate {XSPEC_APEC_FILES[0]} and {XSPEC_APEC_FILES[1]} locally; "
            f"skipping {XSPEC_APEC_ARCHIVE_NAME}."
        )


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """
    Safely extract a ``.tar.gz`` archive into ``dest_dir`` using Python's ``data`` extraction filter.

    :param Path tar_path: Path to the ``.tar.gz`` archive.
    :param Path dest_dir: Destination directory for extraction.
    """
    # Ensure the target extraction directory exists and resolve any symlinks in its path
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()

    # Extract in a single streaming pass using Python's 'data' filter (PEP 706), which rejects path-traversal
    #  entries ('../'), absolute paths, and symlinks pointing outside the destination directory without
    #  decompressing the gzip stream twice via a separate tar.getmembers() pre-scan
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=resolved_dest, filter="data")


def extract_assets(
    repo_root: Path,
    assets_dir: Path,
    test_group: str | None = None,
    xspec_modeldata_dir: Path = _DEFAULT_FORNAX_MODELDATA_DIR,
) -> None:
    """
    Extract any available test dataset archives from ``assets_dir`` into ``repo_root``, optionally pruning
    ``tests/test_data/xga_output/`` for a specific GitHub Actions ``test_group`` and populating the container's
    XSPEC ``modelData`` directory.

    :param Path repo_root: Path to the XGA repository root directory.
    :param Path assets_dir: Directory containing downloaded ``*.tar.gz`` release assets.
    :param str | None test_group: Optional GitHub Actions test group name (from ``VALID_TEST_GROUPS``) used to filter
        ``tests/test_data/xga_output/`` so only the pre-generated products appropriate for that group remain.
    :param Path xspec_modeldata_dir: Destination directory for the configured XSPEC APEC modelData tables when
        running inside the Fornax container.
    """
    # Extract the DAXA observation data and pre-generated XGA output archives directly into the repository root
    #  because their internal paths already begin with 'tests/test_data/...'
    for repo_archive in (DAXA_ARCHIVE_NAME, XGA_OUTPUT_ARCHIVE_NAME):
        archive_path = assets_dir / repo_archive
        if archive_path.is_file():
            print(f"Extracting {archive_path} into {repo_root}")
            safe_extract_tar(archive_path, repo_root)

    # If the configured XSPEC APEC archive is present and the parent HEASoft spectral directory exists (as inside the
    #  Fornax container), extract the APEC continuum and line tables directly into xspec_modeldata_dir
    apec_archive_path = assets_dir / XSPEC_APEC_ARCHIVE_NAME
    if apec_archive_path.is_file() and xspec_modeldata_dir.parent.is_dir():
        print(f"Extracting {apec_archive_path} into {xspec_modeldata_dir}")
        safe_extract_tar(apec_archive_path, xspec_modeldata_dir)

    # Remove any pre-generated XMM-Newton calibration index files (ccf.mif and per-ObsID ccf.cif) present in
    #  already-uploaded xga_output archives so XGA's mifbuild and cifbuild wrappers generate fresh indices
    #  matching the CCF files available in the CI environment's SAS_CCFPATH
    xmm_out_root = repo_root / "tests" / "test_data" / "xga_output" / "xmm"
    if xmm_out_root.is_dir():
        for ccf_index in (
            *xmm_out_root.glob("ccf.mif"),
            *xmm_out_root.glob("*/ccf.cif"),
        ):
            if ccf_index.is_file():
                ccf_index.unlink()
                print(f"Removed pre-generated calibration index {ccf_index} so SAS regenerates it in CI")

    #  Remove operating-system metadata files that may have been packaged in an archive, including Finder metadata
    #  and AppleDouble companion files
    xga_out_root = repo_root / "tests" / "test_data" / "xga_output"
    if xga_out_root.is_dir():
        for path in xga_out_root.rglob("*"):
            if path.is_file() and is_os_metadata_file(path):
                path.unlink()

    # If a specific CI test group was requested, prune tests/test_data/xga_output/ to the products for that group
    if test_group is not None:
        filter_xga_output_for_group(repo_root, test_group)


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
    pkg_parser.add_argument(
        "--heasoft-modeldata-dir",
        type=Path,
        default=None,
        help="Optional path to the local HEASoft spectral/modelData directory containing the configured APEC files.",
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
    ext_parser.add_argument(
        "--test-group",
        type=str,
        choices=VALID_TEST_GROUPS,
        default=None,
        help="Optional GitHub Actions test group name to filter tests/test_data/xga_output/ after extraction.",
    )
    ext_parser.add_argument(
        "--xspec-modeldata-dir",
        type=Path,
        default=_DEFAULT_FORNAX_MODELDATA_DIR,
        help="Destination directory for XSPEC modelData files inside the Fornax container.",
    )

    # Parse CLI arguments and dispatch to the requested subcommand with resolved absolute paths
    args = parser.parse_args()
    if args.command == "package":
        package_assets(
            repo_root=args.repo_root.resolve(),
            output_dir=args.output_dir.resolve(),
            heasoft_modeldata_dir=args.heasoft_modeldata_dir.resolve()
            if args.heasoft_modeldata_dir is not None
            else None,
        )
    elif args.command == "extract":
        extract_assets(
            repo_root=args.repo_root.resolve(),
            assets_dir=args.assets_dir.resolve(),
            test_group=args.test_group,
            xspec_modeldata_dir=args.xspec_modeldata_dir,
        )


if __name__ == "__main__":
    main()
