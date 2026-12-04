#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/3/26, 8:54 AM. Copyright (c) The Contributors.
"""Shared test fixtures, paths, and factory functions for the XGA test suite."""

import os

import numpy as np
import pandas as pd
from astropy.units import Quantity

from xga import OUTPUT
from xga.samples import ClusterSample
from xga.sources import GalaxyCluster

# We explicitly import these with an alias to stop ruff getting mad that they aren't used in this file
from .source_info import (
    EXPECTED_ERO_OBS as EXPECTED_ERO_OBS,
)
from .source_info import (
    EXPECTED_XMM_OBS as EXPECTED_XMM_OBS,
)
from .source_info import SRC_INFO, SUPP_SRC_INFO

MISC_OUTPUT_TESTS = os.path.join(OUTPUT, "test_figures")
os.makedirs(MISC_OUTPUT_TESTS, exist_ok=True)

EXTERNAL_TEST_DATA_PATH = os.path.join(OUTPUT, "test_data", "external_data")
os.makedirs(EXTERNAL_TEST_DATA_PATH, exist_ok=True)

# Making a df to make a sample from
column_names = ["name", "ra", "dec", "z", "r500"]
cluster_data = np.array(
    [
        [SRC_INFO["name"], SRC_INFO["ra"], SRC_INFO["dec"], SRC_INFO["z"], 500],
        [SUPP_SRC_INFO["name"], SUPP_SRC_INFO["ra"], SUPP_SRC_INFO["dec"], SUPP_SRC_INFO["z"], 500],
    ]
)

CLUSTER_SMP = pd.DataFrame(data=cluster_data, columns=column_names)
CLUSTER_SMP[["ra", "dec", "z", "r500"]] = CLUSTER_SMP[["ra", "dec", "z", "r500"]].astype(float)


# We use a factory pattern to provide the test sources, this is because they are expensive to instantiate
#  and we don't want to do it at import time, as the configuration might not be set up yet.
_CACHED_SOURCES: dict[str, GalaxyCluster] = {}
_CACHED_SAMPLES: dict[str, ClusterSample] = {}


def get_test_source(
    telescope: str | list[str] = "all",
    shared: bool = True,
    load_fits: bool = True,
    multi_tile_erass: bool = True,
) -> GalaxyCluster:
    """
    A factory function to provide test sources. This is used to avoid instantiating them at import time.

    :param str/list[str] telescope: The telescope(s) for which we want a source. Options are 'all', 'xmm', 'erass',
        'erosita', 'chandra', or a list of those mission names.
    :param bool shared: Whether to return a shared (cached) instance or a fresh one.
    :param bool load_fits: Only applied if shared=False, and controls whether the fresh GalaxyCluster
        instance is set to load existing XSPEC fit information from disk.
    :param bool multi_tile_erass: If True, pass a 2.9 deg eRASS search distance when eRASS is used so 3 sky tiles
        are loaded; if False, use the default search distance so only 1 sky tile is loaded.
    :return: The requested source.
    :rtype: GalaxyCluster
    """
    global _CACHED_SOURCES

    # Reset the load_fits argument to True if shared=True
    load_fits = True if shared else load_fits

    # Validate and normalise the requested telescope argument (supporting 'all', single mission, or list of missions)
    valid_tels = {"xmm", "erass", "erosita", "chandra"}
    if isinstance(telescope, str):
        if telescope == "all":
            tel_arg: str | list[str] | None = None
        elif telescope in ["erass", "erosita"]:
            tel_arg = "erass"
        elif telescope in valid_tels:
            tel_arg = telescope
        else:
            raise ValueError(f"Unknown mission name: {telescope}")
    elif isinstance(telescope, list):
        for tel in telescope:
            if tel not in valid_tels:
                raise ValueError(f"Unknown mission name: {tel}")
        tel_arg = ["erass" if tel == "erosita" else tel for tel in telescope]
    else:
        raise TypeError(f"telescope must be a string or list of strings, not {type(telescope)}")

    # Configure the eRASS search distance depending on whether multiple sky tiles or a single tile are requested.
    #  We use 2.9 deg (rather than the full 3.6 deg skytile width used when downloading the test archive) because
    #  for 1eRASS_J150407.6-024816 the 3 skytiles with actual source coverage (227093 at 0.51 deg, 224093 at
    #  2.54 deg, and 227090 at 2.84 deg) all lie within 2.9 deg, while the 2 non-overlapping neighbouring tiles
    #  (227096 at 3.23 deg and 230093 at 3.47 deg) are excluded up front — avoiding wasted exposure map generation
    #  for tiles that obs_check would immediately disassociate
    uses_erass = tel_arg is None or tel_arg == "erass" or (isinstance(tel_arg, list) and "erass" in tel_arg)
    search_dist = {"erass": Quantity(2.9, "deg")} if (multi_tile_erass and uses_erass) else None

    # Construct the cache key from the normalised telescope selection and multi-tile flag
    if tel_arg is None:
        tel_key = "all"
    elif isinstance(tel_arg, list):
        tel_key = "_".join(sorted(tel_arg))
    else:
        tel_key = tel_arg
    cache_key = f"{tel_key}_multi{multi_tile_erass}" if uses_erass else tel_key

    # If a shared instance is requested, and we have one cached, return it
    if shared and cache_key in _CACHED_SOURCES:
        return _CACHED_SOURCES[cache_key]

    # Otherwise we set up the requested source instance for testing.
    ra_val = float(SRC_INFO["ra"])  # type: ignore[arg-type]
    dec_val = float(SRC_INFO["dec"])  # type: ignore[arg-type]
    z_val = float(SRC_INFO["z"])  # type: ignore[arg-type]
    name_val = str(SRC_INFO["name"])
    src = GalaxyCluster(
        ra_val,
        dec_val,
        z_val,
        r500=Quantity(500, "kpc"),
        name=name_val,
        use_peak=False,
        telescope=tel_arg,
        search_distance=search_dist,
        load_profiles=False,
        load_fits=load_fits,
    )

    # If a shared instance was requested, cache it
    if shared:
        _CACHED_SOURCES[cache_key] = src

    return src


def get_test_sample(telescope: str = "all", shared: bool = True, load_fits: bool = True) -> ClusterSample:
    """
    A factory function to provide test ClusterSample instances without instantiating them at import time.

    :param str telescope: The telescope for which we want a sample. Options are 'all', 'xmm', 'erass'.
    :param bool shared: Whether to return a shared (cached) instance or a fresh one.
    :param bool load_fits: Only applied if shared=False, and controls whether the fresh ClusterSample
        instance is set to load existing XSPEC fit information from disk.
    :return: The requested ClusterSample instance.
    :rtype: ClusterSample
    """
    global _CACHED_SAMPLES

    # Reset the load_fits argument to True if shared=True
    load_fits = True if shared else load_fits

    # If a shared instance is requested, and we have one cached, return it
    if shared and telescope in _CACHED_SAMPLES:
        return _CACHED_SAMPLES[telescope]

    # Otherwise we set up the requested ClusterSample instance for testing.
    #  As in get_test_source, we use a 2.9 deg eRASS search distance so that 1eRASS_J150407.6-024816 matches all 3
    #  of its valid overlapping skytiles (227093, 224093, 227090) without generating exposure maps for distant
    #  non-overlapping skytiles beyond 2.9 deg, while A3158 still matches 3 initial skytiles (057144, 052144,
    #  058141) of which 2 are disassociated by obs_check (reducing A3158 from 6 pre-cleaning tiles to 3)
    if telescope == "all":
        smp = ClusterSample(
            CLUSTER_SMP["ra"].to_numpy(),
            CLUSTER_SMP["dec"].to_numpy(),
            CLUSTER_SMP["z"].to_numpy(),
            CLUSTER_SMP["name"].to_numpy(),
            r500=Quantity(CLUSTER_SMP["r500"].to_numpy(), "kpc"),
            use_peak=False,
            search_distance={"erass": Quantity(2.9, "deg")},
            load_fits=load_fits,
        )
    elif telescope == "xmm":
        smp = ClusterSample(
            CLUSTER_SMP["ra"].to_numpy(),
            CLUSTER_SMP["dec"].to_numpy(),
            CLUSTER_SMP["z"].to_numpy(),
            CLUSTER_SMP["name"].to_numpy(),
            r500=Quantity(CLUSTER_SMP["r500"].to_numpy(), "kpc"),
            use_peak=False,
            telescope="xmm",
            load_fits=load_fits,
        )
    elif telescope in ["erass", "erosita"]:
        smp = ClusterSample(
            CLUSTER_SMP["ra"].to_numpy(),
            CLUSTER_SMP["dec"].to_numpy(),
            CLUSTER_SMP["z"].to_numpy(),
            CLUSTER_SMP["name"].to_numpy(),
            r500=Quantity(CLUSTER_SMP["r500"].to_numpy(), "kpc"),
            use_peak=False,
            telescope="erass",
            search_distance={"erass": Quantity(2.9, "deg")},
            load_fits=load_fits,
        )
    else:
        raise ValueError(f"Unknown mission name: {telescope}")

    if shared:
        _CACHED_SAMPLES[telescope] = smp

    return smp
