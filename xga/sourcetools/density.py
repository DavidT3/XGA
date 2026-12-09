#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/16/26, 12:58 PM. Copyright (c) The Contributors.

"""XGA submodule that implements methods to create sets of spatially resolved density measurements (e.g. profiles)
for extended X-ray sources.
"""

from typing import Any
from warnings import warn

import numpy as np
from abel.basex import basex_transform
from abel.dasch import onion_peeling_transform, three_point_transform, two_point_transform
from abel.daun import daun_transform
from abel.direct import direct_transform
from abel.hansenlaw import hansenlaw_transform
from abel.onion_bordas import onion_bordas_transform
from astropy.constants import m_p
from astropy.units import Quantity, kpc
from tqdm import tqdm

from xga import ABUND_TABLES, MEAN_MOL_WEIGHT, NHC, NUM_CORES

from ..exceptions import (
    ModelNotAssociatedError,
    NoProductAvailableError,
    ParameterNotAssociatedError,
)
from ..generate.multitelescope.phot import all_telescope_combined_expmaps, all_telescope_combined_images
from ..generate.sas._common import region_setup
from ..imagetools.profile import radial_brightness
from ..imagetools.psf import rl_psf
from ..models import BaseModel1D
from ..products.profile import GasDensity3D, SurfaceBrightness1D
from ..samples.extended import ClusterSample
from ..sources import BaseSource, GalaxyCluster
from ..sourcetools import ang_to_rad
from ..xspec.fakeit import cluster_cr_conv
from ..xspec.fit import single_temp_apec
from ._common import _get_all_telescopes
from .misc import model_check
from .temperature import ALLOWED_ANN_METHODS, min_cnt_proj_temp_prof, min_snr_proj_temp_prof

ALLOWED_INV_ABEL = [
    "direct",
    "basex",
    "hansen_law_ho0",
    "hansen_law_ho1",
    "onion_bordas",
    "onion_peeling",
    "two_point",
    "three_point",
    "daun",
]


def _dens_setup(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    abund_table: str,
    lo_en: Quantity,
    hi_en: Quantity,
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: int | float | None = None,
    over_sample: float | None = None,
    obs_id: dict[str, str | list] | None = None,
    inst: dict[str, str | list] | None = None,
    conv_temp: Quantity | dict[str, Quantity] | None = None,
    conv_outer_radius: Quantity | str = "r500",
    conv_inner_radius: str | Quantity = Quantity(0, "arcsec"),
    num_cores: int = NUM_CORES,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
    timeout: Quantity = Quantity(300, "s"),
) -> tuple[
    ClusterSample | list[GalaxyCluster],
    dict[str, list[Quantity]],
    dict[str, list[str | None]],
    dict[str, list[str | None]],
    list[str],
]:
    """
    An internal function which exists because all the density profile methods that I have planned
    need the same product checking and setup steps. This function checks that all necessary
    spectra/fits have been generated/run, then uses them to calculate the conversion factors from
    count-rate/volume to squared hydrogen number density.

    :param Union[GalaxyCluster, ClusterSample] sources: The source objects/sample object for which
        the density profile is being found.
    :param str abund_table: Which abundance table should be used for the XSPEC fit, FakeIt run, and
        for the electron/hydrogen number density ratio.
    :param Quantity lo_en: The lower energy limit of the combined ratemap used to calculate density.
    :param Quantity hi_en: The upper energy limit of the combined ratemap used to calculate density.
    :param bool group_spec: Whether the spectra that were fitted for the desired result were grouped.
    :param int min_counts: The minimum counts per channel, if the spectra that were fitted for the
        desired result were grouped by minimum counts.
    :param int/float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted
        for the desired result were grouped by minimum signal-to-noise.
    :param float over_sample: The level of oversampling applied on the spectra that were fitted.
    :param Dict[str, str]/Dict[str, list] obs_id: A specific ObsID(s) to measure the density from.
        This should be a dictionary of strings if a single source is being analysed, or a dictionary
        of lists of ObsIDs the same length as the number of sources otherwise. The dictionary should
        have keys for every telescope associated to the Source/Sample. If a source in a sample
        doesn't have data associated to one of the telescopes, use an empty string for its place in
        the list. The default is None, in which case the combined data will be used to measure the
        density profile.
    :param Dict[str, str]/Dict[str, list] inst: A specific instruments(s) to measure the density
        from. This should be a dictionary of strings if a single source is being analysed, or if the
        same instrument should be used for every source in the sample, or a dictionary of lists of
        instruments the same length as the number of sources otherwise. The dictionary should have
        keys for every telescope associated to the Source/Sample. The default is None, in which case
        the combined data will be used to measure the density profile.
    :param Quantity/Dict[str, Quantity] conv_temp: If set this will override XGA measured
        temperatures within the conv_outer_radius, and the fakeit run to calculate the normalisation
        conversion factor will use these temperatures. This can be set as a quantity, or a
        dictionary of quantites with telescope keys to specifiy telescope specific temperatures. The
        quantity should have an entry for each cluster being analysed. Default is None.
    :param str/Quantity conv_outer_radius: The outer radius within which to generate spectra and
        measure temperatures for the conversion factor calculation, default is 'r500'. An astropy
        quantity may also be passed, with either a single value or an entry for each cluster being
        analysed.
    :param str/Quantity conv_inner_radius: The inner radius of spectra from which to measure temperatures for the
        conversion factor calculation. Default is 0 arcseconds, producing a core-included circular spectrum.
        Supports either a single value or an entry for each cluster being analysed.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :param int num_cores: The number of cores that the evselect call and XSPEC functions are allowed
        to use.
    :param Quantity timeout: How long xspec should run for before timing out.
    :return: The source object(s)/sample that was passed in, a dictionary of an array of the
        calculated conversion factors to take the count-rate/volume to a number density of hydrogen
        for each telescope, the parsed obs_id variable, and the parsed inst variable.
    :rtype: Tuple[Union[ClusterSample, List], Dict[str, List[Quantity]], Union[Dict[str, str],
        Dict[str, list]], Union[Dict[str, str], Dict[str, list]]]
    """
    # Make sure that we have generated the ratemaps we're going to need
    # TODO Once spectrum fitting functions have a telescope argument, then so will the _dens_setup function, and
    #  then we can pass it through here
    all_telescope_combined_images(sources, lo_en, hi_en, telescope=telescope, num_cores=num_cores)
    all_telescope_combined_expmaps(sources, lo_en, hi_en, telescope=telescope, num_cores=num_cores)

    # If the user didn't specify a particular telescope, or telescopes, from which we are to
    #  produce spectra, we fetch all telescope names associated with at least one source
    if telescope is None:
        # returns a list of associated telescopes, for BaseSources, BaseSamples, and lists of source objects
        src_telescopes = _get_all_telescopes(sources)
    elif isinstance(telescope, str):
        src_telescopes = [telescope]
    else:
        src_telescopes = telescope

    # If a single source is passed it goes in a list, so we can iterate over the one-element list the same
    #  way we iterate over a sample instance
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    # Perform some checks on the ObsID and instrument parameters to make sure that they are in the
    # correct format if they have been set. We don't need to check that the ObsIDs are associated
    # with the sources here, because that will happen when the ratemaps are retrieved from the
    # source objects.
    parsed_obs_id: dict[str, list[str | None]] = {}
    parsed_inst: dict[str, list[str | None]] = {}
    if all([obs_id is not None, inst is not None]):
        if isinstance(obs_id, dict):
            # checking that there is a key for every telescope associated with the sample/source
            if not set(src_telescopes) == set(obs_id.keys()):
                raise KeyError(
                    "If setting the 'obs_id' argument, there must be a key for each "
                    "telescope associated with the Sample/Source."
                )

            # if the dict has str values, making them into a list for use later
            if all(isinstance(obs_id[key], str) for key in obs_id):
                if len(src_list) > 1:
                    raise ValueError(
                        "If multiple sources are being analysed, then the 'obs_id' "
                        "argument must be input as a dictionary of lists, with one "
                        "entry per source."
                    )
                for key, val in obs_id.items():
                    if isinstance(val, str):
                        parsed_obs_id[key] = [val]

            elif all(isinstance(obs_id[key], list) for key in obs_id):
                if any(len(obs_id[key]) != len(src_list) for key in obs_id):
                    raise ValueError(
                        "If you set the 'obs_id' argument as a dictionary of lists, "
                        "there must be one entry per source being analysed in each "
                        "list."
                    )
                for key, val in obs_id.items():
                    if isinstance(val, list):
                        parsed_obs_id[key] = val
            else:
                raise ValueError(
                    "If the 'obs_id' argument is set, it must be a dictionary with "
                    "telescope keys and values that are either a string of one ObsID "
                    "if one source is being analysed, or a list with an ObsID for "
                    "each source. If the telescope is not associated to a source put "
                    "in an empty string."
                )
        else:
            # Explicitly reject non-dict obs_id inputs (such as bare strings or lists) instead of silently leaving
            #  parsed_obs_id empty
            raise TypeError(
                "If the 'obs_id' argument is set, it must be a dictionary with telescope keys and string or list "
                "values."
            )

        if isinstance(inst, dict):
            # checking that there is a key for every telescope associated with the sample/source
            if not set(src_telescopes) == set(inst.keys()):
                raise KeyError(
                    "If setting the 'inst' argument, there must be a key for each "
                    "telescope associated with the Sample/Source."
                )

            # if the dict has str values, making them into a list for use later
            if all(isinstance(inst[key], str) for key in inst):
                for key, val in inst.items():
                    if isinstance(val, str):
                        parsed_inst[key] = [val]

            elif all(isinstance(inst[key], list) for key in inst):
                if any(len(inst[key]) != len(src_list) for key in inst):
                    raise ValueError(
                        "If you set the 'inst' argument as a dictionary of lists, there"
                        " must be one entry per source being analysed in each list."
                    )
                for key, val in inst.items():
                    if isinstance(val, list):
                        parsed_inst[key] = val

            else:
                raise ValueError(
                    "If the 'inst' argument is set, it must be a dictionary with "
                    "telescope keys and values that are either a string of one "
                    "instrument, or a list with an instrument for each source. If the "
                    "telescope is not associated to a source put in an empty string."
                )
        else:
            # Explicitly reject non-dict inst inputs (such as bare strings or lists) instead of silently leaving
            #  parsed_inst empty
            raise TypeError(
                "If the 'inst' argument is set, it must be a dictionary with telescope keys and string or list values."
            )

    elif all([obs_id is None, inst is None]):
        parsed_obs_id = {tel: [None] * len(src_list) for tel in src_telescopes}
        parsed_inst = {tel: [None] * len(src_list) for tel in src_telescopes}
    else:
        raise ValueError(
            "If a value is supplied for 'obs_id', then a value must be supplied for 'inst' as well, and vice versa."
        )

    if not all([type(src) is GalaxyCluster for src in src_list]):
        raise TypeError("Only GalaxyCluster sources can be passed to the density profile methods.")

    # Triggers an exception if the abundance table name passed isn't recognized
    if abund_table not in ABUND_TABLES:
        ab_list = ", ".join(ABUND_TABLES)
        raise ValueError(f"{abund_table} is not in the accepted list of abundance tables; {ab_list}")

    # This check will eventually become obsolete, but I haven't yet implemented electron to proton
    # ratios for all allowed abundance tables - so this just checks whether the chosen table has an
    # ratio associated.
    try:
        e_to_p_ratio = NHC[abund_table]
    except KeyError as err:
        raise NotImplementedError(
            "That is an acceptable abundance table, but I haven't added the conversion factor to the dictionary yet"
        ) from err

    # Setting up the temperatures used for the calculation of the emissivity-to-density conversion factor
    temps: dict[str, Any]
    if conv_temp is not None:
        if isinstance(conv_temp, Quantity):
            if not conv_temp.isscalar and len(conv_temp) != len(src_list):
                raise ValueError(
                    "If there are multiple entries in 'conv_temp', then there must be "
                    "the same number of entries as there are sources being analysed."
                )
            # if conv_temp is input as a quantity, we will convert it to the correct format
            temps = {key: conv_temp for key in src_telescopes}

        elif isinstance(conv_temp, dict):
            if any(not conv_temp[key].isscalar and len(conv_temp[key]) != len(src_list) for key in conv_temp):
                raise ValueError(
                    "If there are multiple entries in 'conv_temp', then there must be "
                    "the same number of entries as there are sources being analysed."
                )
            temps = conv_temp
        else:
            raise ValueError(
                "If 'conv_temp' argument is set, it must be either a Quantity, or a "
                "dictionary of Quantities, with key for each telescope associated "
                "to the Source/Sample."
            )
    else:
        # Check that the spectra we will be relying on for conversion calculation have been fitted,
        # calling this function will also make sure that they are generated
        single_temp_apec(
            src_list,
            conv_outer_radius,
            conv_inner_radius,
            abund_table=abund_table,
            group_spec=group_spec,
            min_counts=min_counts,
            min_sn=min_sn,
            over_sample=over_sample,
            num_cores=num_cores,
            stacked_spectra=stacked_spectra,
            telescope=telescope,
            timeout=timeout,
        )

        # Then we need to grab the temperatures and pass them through to the cluster conversion
        # factor calculator - this may well change as I intend to let cluster_cr_conv grab
        # temperatures for itself at some point
        temps = {key: [] for key in src_telescopes}
        for src in src_list:
            for tel in src_telescopes:
                try:
                    # A temporary temperature variable - the 'fit_conf' value is set as a dictionary with an entry for
                    #  the abundance table because that is the only possible change from default single_temp_apec
                    #  fitting for the call in this function
                    if tel in ["erosita", "erass"]:
                        # A temporary temperature variable
                        temp_temp = src.get_temperature(
                            conv_outer_radius,
                            tel,
                            "constant*tbabs*apec",
                            conv_inner_radius,
                            group_spec,
                            min_counts,
                            min_sn,
                            over_sample,
                            stacked_spectra=stacked_spectra,
                            fit_conf={"abund_table": abund_table},
                        )[0]
                    else:
                        temp_temp = src.get_temperature(
                            conv_outer_radius,
                            tel,
                            "constant*tbabs*apec",
                            conv_inner_radius,
                            group_spec,
                            min_counts,
                            min_sn,
                            over_sample,
                            fit_conf={"abund_table": abund_table},
                        )[0]
                except (ModelNotAssociatedError, ParameterNotAssociatedError):
                    warn(f"{src.name}'s temperature fit was not successful - defaulting to 3 keV", stacklevel=2)
                    temp_temp = Quantity(3, "keV")
                temps[tel].append(temp_temp.value)

        for key in temps:
            # If there is only one source, then we don't want to parse a list into the Quantity object
            if len(temps[key]) == 1:
                temps[key] = Quantity(temps[key][0], "keV")
            else:
                temps[key] = Quantity(temps[key], "keV")

    # This call actually does the fakeit calculation of the conversion factors, then stores them in
    # the XGA Spectrum objects
    cluster_cr_conv(
        src_list,
        conv_outer_radius,
        conv_inner_radius,
        temps,
        abund_table=abund_table,
        num_cores=num_cores,
        group_spec=group_spec,
        min_counts=min_counts,
        min_sn=min_sn,
        over_sample=over_sample,
        stacked_spectra=stacked_spectra,
        telescope=telescope,
    )

    # This where the combined conversion factor that takes a count-rate/volume to a squared number
    # density of hydrogen
    to_dens_convs: dict[str, list[Quantity]] = {key: [] for key in src_telescopes}
    # These are from the distance and redshift, also the normalizing 10^-14 (see my paper for
    #  more of an explanation)
    for src_ind, src in enumerate(src_list):
        for tel in src_telescopes:
            # Both the angular_diameter_distance and redshift are guaranteed to be present here
            #  because redshift is REQUIRED to define GalaxyCluster objects
            factor = (4 * np.pi * (src.angular_diameter_distance.to("cm") * (1 + src.redshift)) ** 2) / (
                e_to_p_ratio * 10**-14
            )
            # If we use inst = None in this function, then when we look for spectra to retrieve
            # a conversion factor for, it can retrieve spectra of individual instruments too
            # but if inst = None, we only want to retreive combined instrument spectra
            lookup_inst: str | None
            lookup_obs: str | None
            if tel in ["erosita", "erass"]:
                if parsed_inst[tel][src_ind] is None:
                    lookup_inst = "combined"
                else:
                    lookup_inst = parsed_inst[tel][src_ind]

                if len(src.obs_ids[tel]) > 1:
                    lookup_obs = "combined"
                else:
                    lookup_obs = src.obs_ids[tel][0]

            else:
                lookup_obs = parsed_obs_id[tel][src_ind]
                lookup_inst = parsed_inst[tel][src_ind]

            total_factor = factor * src.norm_conv_factor(
                conv_outer_radius,
                tel,
                lo_en,
                hi_en,
                conv_inner_radius,
                group_spec,
                min_counts,
                min_sn,
                over_sample,
                lookup_obs,
                lookup_inst,
            )
            to_dens_convs[tel].append(total_factor)

    return src_list, to_dens_convs, parsed_obs_id, parsed_inst, src_telescopes


def _run_sb(
    src: GalaxyCluster,
    telescope: str,
    outer_radius: Quantity,
    use_peak: bool,
    lo_en: Quantity,
    hi_en: Quantity,
    psf_corr: bool,
    psf_model: str,
    psf_bins: int,
    psf_algo: str,
    psf_iter: int,
    pix_step: int,
    min_snr: float,
    obs_id: str | None = None,
    inst: str | None = None,
) -> SurfaceBrightness1D | None:
    """
    An internal function for the Surface Brightness based density functions, which just quickly
    assembles the requested surface brightness profile.

    :param GalaxyCluster src: A GalaxyCluster object to generate a brightness profile for.
    :param str telescope: The telescope from which to calculate a surface brightness profile from.
    :param Quantity outer_radius: The desired outer radius of the brightness profile.
    :param bool use_peak: If true the measured peak will be used as the central coordinate of the
        profile.
    :param Quantity lo_en: The lower energy limit of the combined ratemap used to calculate density.
    :param Quantity hi_en: The upper energy limit of the combined ratemap used to calculate density.
    :param bool psf_corr: Default True, whether PSF corrected ratemaps will be used to make the
        surface brightness profile, and thus the density (if False density results could be
        incorrect).
    :param str psf_model: If PSF corrected, the PSF model used.
    :param int psf_bins: If PSF corrected, the number of bins per side.
    :param str psf_algo: If PSF corrected, the algorithm used.
    :param int psf_iter: If PSF corrected, the number of algorithm iterations.
    :param int pix_step: The width (in pixels) of each annular bin for the profiles, default is 1.
    :param int/float min_snr: The minimum allowed signal-to-noise for the surface brightness
        profiles. Default is 0, which disables automatic re-binning.
    :param str obs_id: The ObsID of the ratemap that should be used to generate the brightness
        profile, default is None in which case the combined ratemap will be used.
    :param str inst: The instrument of the ratemap that should be used to generate the brightness
        profile, default is None in which case the combined ratemap will be used.
    :return: The requested surface brightness profile stored in a dictionary for each telescope.
    :rtype: SurfaceBrightness1D
    """
    try:
        if telescope in ["erosita", "erass"]:
            if len(src.obs_ids[telescope]) > 1:
                use_combined = True
            else:
                use_combined = False
                obs_id = src.obs_ids[telescope][0]

        else:
            if all([obs_id is None, inst is None]):
                use_combined = True
            elif all([obs_id is not None, inst is not None]):
                use_combined = False
            else:
                raise ValueError("If an ObsID is supplied, an instrument must be supplied as well, and vice versa.")

        if use_combined:
            rt = src.get_combined_ratemaps(
                lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )
            # Grabs the mask which will remove interloper sources
            int_mask = src.get_interloper_mask(telescope=telescope)
            # comb = True
        else:
            rt = src.get_ratemaps(
                obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )
            # Grabs the mask which will remove interloper sources
            int_mask = src.get_interloper_mask(telescope=telescope, obs_id=obs_id)
            # comb = False

    except NoProductAvailableError as err:
        raise NoProductAvailableError(
            "The RateMap required to measure the density profile has not "
            "been generated yet, possibly because you haven't generated "
            "PSF corrected image yet."
        ) from err

    if use_peak:
        centre = src.peak
    else:
        centre = src.ra_dec

    rad = src.convert_radius(outer_radius, "kpc")

    try:
        sb_prof = src.get_1d_brightness_profile(
            rad,
            rt.obs_id,
            rt.instrument,
            centre,
            lo_en=lo_en,
            hi_en=hi_en,
            pix_step=pix_step,
            min_snr=min_snr,
            psf_corr=psf_corr,
            psf_model=psf_model,
            psf_bins=psf_bins,
            psf_algo=psf_algo,
            psf_iter=psf_iter,
            telescope=telescope,
        )
    except NoProductAvailableError:
        try:
            sb_prof, success = radial_brightness(
                rt,
                centre,
                rad,
                src.background_radius_factors[0],
                src.background_radius_factors[1],
                int_mask,
                src.redshift,
                pix_step,
                kpc,
                src.cosmo,
                min_snr,
            )
        except ValueError:
            sb_prof = None
            success = False
            # No longer just background region failure that can set this off
            # warn("Background region for brightness profile is all zeros for {}".format(src.name))

        if sb_prof is not None and not success:
            warn(f"Minimum SNR rebinning failed for {src.name}", stacklevel=2)

    if isinstance(sb_prof, list):
        sb_prof = sb_prof[0]

    return sb_prof


def inv_abel_fitted_model(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    model: str | list[str] | BaseModel1D | list[BaseModel1D] | list[BaseModel1D | str],
    fit_method: str = "mcmc",
    outer_radius: str | Quantity = "r500",
    num_dens: bool = True,
    use_peak: bool = True,
    pix_step: int = 1,
    min_snr: int | float = 0.0,
    abund_table: str = "angr",
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2.0, "keV"),
    psf_corr: bool = True,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
    num_walkers: int = 20,
    num_steps: int = 20000,
    num_samples: int = 10000,
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: int | float | None = None,
    over_sample: float | None = None,
    obs_id: dict[str, str | list] | None = None,
    inst: dict[str, str | list] | None = None,
    conv_temp: Quantity | dict[str, Quantity] | None = None,
    conv_outer_radius: Quantity | str = "r500",
    conv_inner_radius: Quantity = Quantity(0, "arcsec"),
    inv_abel_method: str | None = None,
    num_cores: int = NUM_CORES,
    show_warn: bool = True,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
    timeout: Quantity = Quantity(300, "s"),
) -> dict[str, list[GasDensity3D | None]]:
    """
    A count-rate-map-based galaxy cluster gas density calculation method where a surface brightness profile
    is fit with a model and an inverse abel transform is used to infer the 3D count-rate/volume
    profile. Then a conversion factor calculated from simulated spectra is used to infer the number
    density profile.

    Depending on the chosen surface brightness model, the inverse abel transform may be performed
    using an analytical solution, or numerical methods.

    :param GalaxyCluster/ClusterSample sources: A GalaxyCluster or ClusterSample object to measure
        density profiles for.
    :param str/List[str]/BaseModel1D/List[BaseModel1D] model: The model(s) to be fit to the cluster
        surface profile(s). You may pass the string name of a model (for single or multiple
        clusters), a single instance of an XGA model class (for single or multiple clusters), a list
        of string names (one entry for each cluster being analysed), or a list of XGA model
        instances (one entry for each cluster being analysed).
    :param str fit_method: The method for the profile object to use to fit the model, default is
        mcmc.
    :param str/Quantity outer_radius: The radius to which the surface brightness profile should be generated. It can
        be a named radius (e.g. 'r500', 'r200') or a quantity containing a value (or values, if a sample of clusters
        has been passed).
    :param bool num_dens: If True then a number density profile will be generated, otherwise a mass
        density profile will be generated.
    :param bool use_peak: If True the measured peak will be used as the central coordinate of the
        profile.
    :param int pix_step: The width (in pixels) of each annular bin for the profiles, default is 1.
    :param int/float min_snr: The minimum allowed signal-to-noise for the surface brightness
        profiles. Default is 0, which disables automatic re-binning.
    :param str abund_table: Which abundance table should be used for the XSPEC fit, FakeIt run, and
        for the electron/hydrogen number density ratio.
    :param Quantity lo_en: The lower energy limit of the combined ratemap used to calculate density.
    :param Quantity hi_en: The upper energy limit of the combined ratemap used to calculate density.
    :param bool psf_corr: Default True, whether PSF corrected ratemaps will be used to make the
        surface brightness profile, and thus the density (if False density results could be
        incorrect).
    :param str psf_model: If PSF corrected, the PSF model used.
    :param int psf_bins: If PSF corrected, the number of bins per side.
    :param str psf_algo: If PSF corrected, the algorithm used.
    :param int psf_iter: If PSF corrected, the number of algorithm iterations.
    :param int num_walkers: If using mcmc fitting, the number of walkers to use. Default is 20.
    :param int num_steps: If using mcmc fitting, the number of steps each walker should take.
        Default is 20000.
    :param int num_samples: The number of samples drawn from the posterior distributions of model
        parameters after the fitting process is complete.
    :param bool group_spec: Whether the spectra that were used for fakeit were grouped.
    :param int min_counts: The minimum counts per channel, if the spectra that were used for
        fakeit were grouped by minimum counts.
    :param int/float min_sn: The minimum signal-to-noise per channel, if the spectra that were used for
        fakeit were grouped by minimum signal-to-noise.
    :param float over_sample: The level of oversampling applied on the spectra that were used for
        fakeit.
    :param Dict[str, str]/Dict[str, list] obs_id: A specific ObsID(s) to measure the density from.
        This should be a dictionary of strings if a single source is being analysed, or a dictionary
        of lists of ObsIDs the same length as the number of sources otherwise. The dictionary should
        have keys for every telescope associated to the Source/Sample. If a source in a sample
        doesn't have data associated to one of the telescopes, use an empty string for its place in
        the list. The default is None, in which case the combined data will be used to measure the
        density profile.
    :param Dict[str, str]/Dict[str, list] inst: A specific instruments(s) to measure the density
        from. This should be a dictionary of strings if a single source is being analysed, or if the
        same instrument should be used for every source in the sample, or a dictionary of lists of
        instruments the same length as the number of sources otherwise. The dictionary should have
        keys for every telescope associated to the Source/Sample. The default is None, in which case
        the combined data will be used to measure the density profile.
    :param Quantity/Dict[str, Quantity] conv_temp: If set this will override XGA measured
        temperatures within the conv_outer_radius, and the fakeit run to calculate the normalisation
        conversion factor will use these temperatures. This can be set as a quantity, or a
        dictionary of quantities with telescope keys to specify telescope specific temperatures.
        The quantity should have an entry for each cluster being analysed. Default is None.
    :param str/Quantity conv_outer_radius: The outer radius within which to generate spectra and
        measure temperatures for the conversion factor calculation, default is 'r500'. An astropy
        quantity may also be passed, with either a single value or an entry for each cluster being
        analysed.
    :param str/Quantity conv_inner_radius: The inner radius of spectra from which to measure temperatures for the
        conversion factor calculation. Default is 0 arcseconds, producing a core-included circular spectrum. Supports
        either a single value or an entry for each cluster being analysed.
    :param str inv_abel_method: The method which should be used for the inverse abel transform of
        model which is fitted to the surface brightness profile. This overrides the default method
        for the model, which is either 'analytical' for models with an analytical solution to the
        inverse abel transform, or 'direct' for models which don't have an analytical solution.
        Default is None.
    :param int num_cores: The number of cores that the evselect call and XSPEC functions are allowed
        to use.
    :param bool show_warn: Controls whether fit warnings are displayed. Default is False.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :param str/List[str] telescope: Telescope(s) to produce density profiles from. Default is None, in which
        case density profiles will be produced from all telescopes associated with a source.
    :param Quantity timeout: Timeout argument for xspec functions.
    :return: A dictionary of 3D gas density profile lists measured by this function - the keys are telescope
        names. The values are lists with one entry per source, even if the source in question doesn't have
        that telescope associated or the profile construction process failed.
    :rtype: Dict[str, List[Union[GasDensity3D, None]]]
    """
    # Run the setup function, and calculates the factors that translate 3D countrate to density
    # Also checks parameters and runs any spectra/fits that need running
    # Using a new variable name for the returned iterable of sources to make Mypy happy, as it doesn't like
    #  variables of one type to be reassigned with another
    src_list, conv_factors, parsed_obs_id, parsed_inst, telescope = _dens_setup(
        sources,
        abund_table,
        lo_en,
        hi_en,
        group_spec,
        min_counts,
        min_sn,
        over_sample,
        obs_id,
        inst,
        conv_temp,
        conv_outer_radius,
        conv_inner_radius,
        num_cores,
        stacked_spectra,
        telescope,
        timeout,
    )

    # Calls the handy spectrum region setup function to make a predictable set of outer radius
    # values
    out_rads = region_setup(src_list, outer_radius, Quantity(0, "arcsec"), False, "", num_cores=num_cores)[-1]

    # Need to sort out the type of model input that the user chose, and make sure its ready to be
    #  passed into the fit method of the surface brightness profile(s)
    # First we check the number of arguments passed for the model
    model = model_check(src_list, model)

    # Have to check the psf correction flag, as we cannot necessarily PSF correct images for
    #  all telescopes yet. We also check this in the loop as we have to temporarily change
    #  the PSF correction boolean flag, but warn here to save it repeatedly popping up for
    #  multiple sources
    if any([t in ["erosita", "erass", "chandra"] for t in telescope]) and psf_corr:
        warn(
            "PSF correction is not yet implemented for the eROSITA and Chandra telescopes, and surface "
            "brightness profiles will not be corrected.",
            stacklevel=2,
        )
    elif any([t in ["xmm"] for t in telescope]) and psf_corr:
        # We make sure that PSF corrected ratemaps are available, if they have been
        #  requested (and we can generate) - and also available with the specified configuration
        rl_psf(src_list, psf_iter, psf_model, lo_en, hi_en, psf_bins, num_cores)

    # Setting up dict to store profiles in
    final_dens_profs: dict[str, list[GasDensity3D | None]] = {cur_tel: [None] * len(src_list) for cur_tel in telescope}

    with tqdm(
        desc="Fitting data, inverse Abel transforming, and measuring densities", total=len(src_list), position=0
    ) as dens_prog:
        # We need the ratio of electrons to protons, and fetch that for the current abundance table
        e_to_p_ratio = NHC[abund_table]
        for src_ind, src in enumerate(src_list):
            for tel in telescope:
                if tel in ["erosita", "erass"] and psf_corr:
                    use_psf_corr = False
                else:
                    use_psf_corr = psf_corr
                sb_prof = _run_sb(
                    src,
                    tel,
                    out_rads[src_ind],
                    use_peak,
                    lo_en,
                    hi_en,
                    use_psf_corr,
                    psf_model,
                    psf_bins,
                    psf_algo,
                    psf_iter,
                    pix_step,
                    min_snr,
                    parsed_obs_id[tel][src_ind],
                    parsed_inst[tel][src_ind],
                )

                if sb_prof is None:
                    final_dens_profs[tel][src_ind] = None
                    continue
                else:
                    src.update_products(sb_prof)

                # Fit the user chosen model to sb_prof
                cur_model = model[src_ind]
                sb_prof.fit(
                    cur_model, fit_method, num_samples, num_steps, num_walkers, show_warn=show_warn, progress_bar=False
                )

                if isinstance(cur_model, str):
                    model_r = sb_prof.get_model_fit(cur_model, fit_method)
                else:
                    model_r = sb_prof.get_model_fit(cur_model.name, fit_method)

                if model_r.success:
                    dens_rads = sb_prof.radii.copy()
                    dens_rads_errs = sb_prof.radii_err.copy()
                    dens_deg_rads = sb_prof.deg_radii.copy()
                    # Run the inverse abel transform for the model, to retrieve distributions for
                    # the value of the transformed model at each r point. If the user hasn't set a
                    # method then we use the default method for the current model, otherwise we pass
                    # the user's choice
                    if inv_abel_method is None:
                        transformed = model_r.inverse_abel(dens_rads, use_par_dist=True)
                    else:
                        transformed = model_r.inverse_abel(dens_rads, use_par_dist=True, method=inv_abel_method)

                    # Now need to make sure the units of the transformed model are what we need
                    if sb_prof.values_unit.is_equivalent("ct/(s*arcmin**2)"):
                        # If the SB profile is in count/s/arcmin^2 then the abel transform will have
                        #  units of ct/s/(arcmin^2 kpc), so I create a quantity which will convert
                        #  the arcmin^2 to kpc^2
                        conv = (
                            Quantity(
                                ang_to_rad(Quantity(1, "arcmin"), src.redshift, src.cosmo).to("kpc").value, "kpc/arcmin"
                            )
                            ** 2
                        )
                        transformed /= conv
                    elif sb_prof.values_unit.is_equivalent("ct/(s*kpc**2)"):
                        pass
                    else:
                        raise NotImplementedError(
                            "Haven't yet added support for surface "
                            "brightness profiles in other units, don't "
                            "really know how you even got here."
                        )

                    # We convert the volume element to cm^3 now, this is the unit we expect for the
                    # density conversion
                    transformed = transformed.to("ct/(s*cm^3)")

                    # We multiply by the conversion factor that is unique to the cluster and
                    # calculated earlier to take the transformed profile to a gas number density
                    # (n_gas as seen in Eckert et al. 2016, eq. 2).
                    num_dens_dist = np.sqrt(transformed * conv_factors[tel][src_ind]) * (1 + e_to_p_ratio)

                    med_num_dens = np.nanpercentile(num_dens_dist, 50, axis=1)
                    num_dens_err = np.nanstd(num_dens_dist, axis=1)

                    # Setting up the instrument and ObsID to pass into the density profile
                    # definition
                    cur_obs_val = parsed_obs_id[tel][src_ind]
                    cur_inst_val = parsed_inst[tel][src_ind]
                    if cur_obs_val is None or cur_inst_val is None:
                        cur_inst = "combined"
                        cur_obs = "combined"
                    else:
                        cur_inst = cur_inst_val
                        cur_obs = cur_obs_val

                    try:
                        # I now allow the user to decide if they want to generate number or mass
                        # density profiles using this function, and here is where that distinction
                        # is made
                        if num_dens:
                            dens_prof = GasDensity3D(
                                dens_rads.to("kpc"),
                                med_num_dens,
                                sb_prof.centre,
                                src.name,
                                cur_obs,
                                cur_inst,
                                model_r.name,
                                sb_prof,
                                dens_rads_errs,
                                num_dens_err,
                                deg_radii=dens_deg_rads,
                                auto_save=True,
                                telescope=tel,
                            )
                        else:
                            # TODO Check the origin of the mean molecular weight, see if there are
                            #  different values for different abundance tables
                            # The mean molecular weight multiplied by the proton mass
                            conv_mass = MEAN_MOL_WEIGHT * m_p
                            dens_prof = GasDensity3D(
                                dens_rads.to("kpc"),
                                (med_num_dens * conv_mass).to("Msun/Mpc^3"),
                                sb_prof.centre,
                                src.name,
                                cur_obs,
                                cur_inst,
                                model_r.name,
                                sb_prof,
                                dens_rads_errs,
                                (num_dens_err * conv_mass).to("Msun/Mpc^3"),
                                deg_radii=dens_deg_rads,
                                auto_save=True,
                                telescope=tel,
                            )

                        src.update_products(dens_prof)
                        final_dens_profs[tel][src_ind] = dens_prof

                    # If, for some reason, there are some inf/NaN values in any of the quantities
                    #  passed to the GasDensity3D declaration, this is where an error will be thrown
                    except ValueError:
                        final_dens_profs[tel][src_ind] = None
                        warn(
                            f"One or more of the quantities passed to the init of {src.name}'s density "
                            "profile has a NaN or Inf value in it.",
                            stacklevel=2,
                        )
                else:
                    final_dens_profs[tel][src_ind] = None

            dens_prog.update(1)

    return final_dens_profs


def inv_abel_data(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    outer_radius: str | Quantity,
    inv_abel_method: str,
    num_dens: bool = True,
    use_peak: bool = True,
    pix_step: int = 1,
    min_snr: int | float = 0.0,
    abund_table: str = "angr",
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2.0, "keV"),
    psf_corr: bool = True,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
    num_samples: int = 10000,
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: int | float | None = None,
    over_sample: float | None = None,
    obs_id: dict[str, str | list] | None = None,
    inst: dict[str, str | list] | None = None,
    conv_temp: Quantity | None = None,
    conv_outer_radius: Quantity = "r500",
    conv_inner_radius: Quantity = Quantity(0, "arcsec"),
    num_cores: int = NUM_CORES,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
    timeout: Quantity = Quantity(300, "s"),
) -> dict[str, list[GasDensity3D | None]]:
    """
    A count-rate-map-based galaxy cluster gas density calculation method where a surface brightness profile inverse
    abel transformed, thus inferring the 3D count-rate/volume profile. Then a conversion factor calculated from
    simulated spectra is used to infer the number density profile.

    There are a number of choices of method for inverse abel transforming, provided by the Python package PyAbel:

    * direct - This attempts a direct integration of the inverse-Abel integral (see
      https://ned.ipac.caltech.edu/level5/March02/Sarazin/Sarazin5_5_4.html). No assumptions are made other than
      cylindrical symmetry, and fine sampling is required. This is the only method that supports non-uniform
      radius sampling, and if the surface brightness profile is detected to have non-uniform radius sampling (if
      generated for a minimum signal-to-noise for instance) then this is the method that will be used.

    * basex - This method (basis set expansion) uses functions with a known analytic inverse-abel
      transform (gaussian-like in this case).

    * hansen_law_ho0 - A fast transform method (the PyAbel authors describe it 'a hidden gem of the field', using
      a coordinate transformation to model the Abel transform as a set of linear differential equation. This
      particular choice uses hold_order=0, which assumes a constant intensity across a pixel (between grid points)
      for the driving function (the image gradient for the inverse transform).

    * hansen_law_ho1 - A fast transform method (the PyAbel authors describe it 'a hidden gem of the field', using
      a coordinate transformation to model the Abel transform as a set of linear differential equation. This
      particular choice uses hold_order=1, which assumes a linear intensity variation between grid points, which may
      yield a more accurate transform for some functions

    * onion_peeling - In the onion-peeling method the projection is approximated by rings of constant property,
      see the PyAbel documentation for the mathematical explanation.

    * two_point - The Abel integral is broken into intervals between the radius points, with the function
      assumed to be constant within the points.

    * three_point - This method exploits the observation that the value of the Abel inverted data at any radial
      position r is primarily determined from changes in the projection data in the neighborhood of r. The
      projection data (raw data) is expanded as a quadratic function of in the neighborhood of each data point,
      which allows an analytical deprojection.

    * daun - Similar to onion peeling, but uses 'Tikhonov regularization'.

    The PyAbel documentation provides a useful discussion of when and when not to use different methods
    (https://pyabel.readthedocs.io/en/latest/transform_methods.html), and the authors also wrote a paper comparing
    the various methods (https://arxiv.org/abs/1902.09007).

    :param GalaxyCluster/ClusterSample sources: A GalaxyCluster or ClusterSample object to measure density
        profiles for.
    :param str/Quantity outer_radius: The radius to which the surface brightness profile should be generated. It can
        be a named radius (e.g. 'r500', 'r200') or a quantity containing a value (or values, if a sample of clusters
        has been passed).
    :param str inv_abel_method: The method/algorithm which should be used for the inverse abel transform of the
        surface brightness profile data. We advise reading the information in the docstring before making a choice, as
        well as experimenting a little.
    :param bool num_dens: If True then a number density profile will be generated, otherwise a mass density profile
        will be generated.
    :param bool use_peak: If true the measured peak will be used as the central coordinate of the profile.
    :param int pix_step: The width (in pixels) of each annular bin for the profiles, default is 1.
    :param int/float min_snr: The minimum allowed signal-to-noise for the surface brightness
        profiles. Default is 0, which disables automatic re-binning.
    :param str abund_table: Which abundance table should be used for the XSPEC fit, FakeIt run, and for the
        electron/hydrogen number density ratio.
    :param Quantity lo_en: The lower energy limit of the combined ratemap used to calculate density.
    :param Quantity hi_en: The upper energy limit of the combined ratemap used to calculate density.
    :param bool psf_corr: Default True, whether PSF corrected ratemaps will be used to make the
        surface brightness profile, and thus the density (if False density results could be incorrect).
    :param str psf_model: If PSF corrected, the PSF model used.
    :param int psf_bins: If PSF corrected, the number of bins per side.
    :param str psf_algo: If PSF corrected, the algorithm used.
    :param int psf_iter: If PSF corrected, the number of algorithm iterations.
    :param int num_samples: The number of samples drawn from the posterior distributions of model parameters
        after the fitting process is complete.
    :param bool group_spec: Whether the spectra that were used for fakeit were grouped.
    :param int min_counts: The minimum counts per channel, if the spectra that were used for fakeit
        were grouped by minimum counts.
    :param int/float min_sn: The minimum signal-to-noise per channel, if the spectra that were used for fakeit
        were grouped by minimum signal-to-noise.
    :param float over_sample: The level of oversampling applied on the spectra that were used for fakeit.
    :param Dict[str, str]/Dict[str, list] obs_id: A specific ObsID(s) to measure the density from.
        This should be a dictionary of strings if a single source is being analysed, or a dictionary
        of lists of ObsIDs the same length as the number of sources otherwise. The dictionary should
        have keys for every telescope associated to the Source/Sample. If a source in a sample
        doesn't have data associated to one of the telescopes, use an empty string for its place in
        the list. The default is None, in which case the combined data will be used to measure the
        density profile.
    :param Dict[str, str]/Dict[str, list] inst: A specific instruments(s) to measure the density
        from. This should be a dictionary of strings if a single source is being analysed, or if the
        same instrument should be used for every source in the sample, or a dictionary of lists of
        instruments the same length as the number of sources otherwise. The dictionary should have
        keys for every telescope associated to the Source/Sample. The default is None, in which case
        the combined data will be used to measure the density profile.
    :param Quantity/Dict[str, Quantity] conv_temp: If set this will override XGA measured
        temperatures within the conv_outer_radius, and the fakeit run to calculate the normalisation
        conversion factor will use these temperatures. This can be set as a quantity, or a
        dictionary of quantities with telescope keys to specify telescope specific temperatures.
        The quantity should have an entry for each cluster being analysed. Default is None.
    :param str/Quantity conv_outer_radius: The outer radius within which to generate spectra and measure temperatures
        for the conversion factor calculation, default is 'r500'. An astropy quantity may also be passed, with either
        a single value or an entry for each cluster being analysed.
    :param str/Quantity conv_inner_radius: The inner radius of spectra from which to measure temperatures for the
        conversion factor calculation. Default is 0 arcseconds, producing a core-included circular spectrum. Supports
        either a single value or an entry for each cluster being analysed.
    :param int num_cores: The number of cores that the evselect call and XSPEC functions are allowed to use.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :param str/List[str] telescope: Telescope(s) to produce density profiles from. Default is None, in which
        case density profiles will be produced from all telescopes associated with a source.
    :param Quantity timeout: Timeout argument for XSPEC functions.
    :return: A dictionary of 3D gas density profile lists measured by this function - the keys are telescope
        names. The values are lists with one entry per source, even if the source in question doesn't have
        that telescope associated or the profile construction process failed.
    :rtype: Dict[str, List[Union[GasDensity3D, None]]]
    """
    # If a source (rather than a sample) is input, we put it in a list - that way we can iterate over them the same
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    # Run the setup function, calculates the factors that translate 3D count-rate to density
    #  Also checks parameters and runs any spectra/fits that need running
    src_list, conv_factors, parsed_obs_id, parsed_inst, telescope = _dens_setup(
        src_list,
        abund_table,
        lo_en,
        hi_en,
        group_spec,
        min_counts,
        min_sn,
        over_sample,
        obs_id,
        inst,
        conv_temp,
        conv_outer_radius,
        conv_inner_radius,
        num_cores,
        stacked_spectra,
        telescope,
        timeout,
    )

    # Calls the handy spectrum region setup function to make a predictable set of outer radius values
    out_rads = region_setup(src_list, outer_radius, Quantity(0, "arcsec"), False, "", num_cores=num_cores)[-1]

    # Before we properly get started, we just check that the user has passed an 'allowed' inverse-Abel transform
    if inv_abel_method not in ALLOWED_INV_ABEL:
        all_str = ", ".join(ALLOWED_INV_ABEL)
        raise ValueError(
            f"{inv_abel_method} is not a supported inverse-Abel transform method, please choose from; {all_str}"
        )

    # Have to check the psf correction flag, as we cannot necessarily PSF correct images for
    #  all telescopes yet. We also check this in the loop as we have to temporarily change
    #  the PSF correction boolean flag, but warn here to save it repeatedly popping up for
    #  multiple sources
    if any([t in ["erosita", "erass"] for t in telescope]) and psf_corr:
        warn(
            "PSF correction is not yet implemented for the eROSITA telescope, and surface "
            "brightness profiles will not be corrected.",
            stacklevel=2,
        )

    # Setting up dict to store profiles in
    final_dens_profs: dict[str, list[GasDensity3D | None]] = {cur_tel: [None] * len(src_list) for cur_tel in telescope}

    with tqdm(
        desc="Inverse Abel transforming data and measuring densities", total=len(src_list), position=0
    ) as dens_prog:
        # Need the ratio of electrons to protons for the selected abundance table
        e_to_p_ratio = NHC[abund_table]
        for src_ind, src in enumerate(src_list):
            for tel in telescope:
                # Have to check the psf correction flag, as we cannot necessarily PSF correct images for
                #  all telescopes yet
                if tel in ["erosita", "erass"] and psf_corr:
                    use_psf_corr = False
                else:
                    use_psf_corr = psf_corr

                # Run an internal function which sets up the surface brightness profile we'll use to infer density
                sb_prof = _run_sb(
                    src,
                    tel,
                    out_rads[src_ind],
                    use_peak,
                    lo_en,
                    hi_en,
                    use_psf_corr,
                    psf_model,
                    psf_bins,
                    psf_algo,
                    psf_iter,
                    pix_step,
                    min_snr,
                    parsed_obs_id[tel][src_ind],
                    parsed_inst[tel][src_ind],
                )

                # The above function can fail to produce an SB profile, in which case the return is None. We check
                # for that and don't continue to the rest of this function (for this source anyway)
                if sb_prof is None:
                    final_dens_profs[tel][src_ind] = None
                    continue
                else:
                    # If it is a good SB profile, we make sure to add it to the source's storage structure
                    src.update_products(sb_prof)

                # Sets up the resolution of the radial spatial sampling for the inverse-abel transform methods
                force_change = False
                if len(set(np.diff(sb_prof.radii.value).round(5))) != 1:
                    warn(
                        "Most numerical methods for the abel transform require uniformly sampled radius "
                        "values, setting the method to 'direct'",
                        stacklevel=2,
                    )
                    inv_abel_method = "direct"
                    force_change = True
                else:
                    dr = (sb_prof.radii[1] - sb_prof.radii[0]).value

                realisations = sb_prof.generate_data_realisations(num_samples)
                transform_res = np.zeros(realisations.shape)

                for t_ind in range(0, realisations.shape[0]):
                    if inv_abel_method == "direct" and force_change:
                        # This is necessary (see issue #1164) for the direct method because the last value
                        #  is by definition zero - one of the PyAbel authors suggested padding out the data.
                        to_trans = np.concatenate([realisations[t_ind, :], np.array([0.0])])
                        temp_dr = (sb_prof.radii[-1] - sb_prof.radii[-2]).value
                        mod_rad = np.concatenate([sb_prof.radii.value, np.array([sb_prof.radii.value[-1] + temp_dr])])
                        transform_res[t_ind, :] = direct_transform(
                            to_trans, r=mod_rad, backend="python", verbose=False
                        )[:-1]
                    elif inv_abel_method == "direct" and not force_change:
                        # This is necessary (see issue #1164) for the direct method because the last value
                        #  is by definition zero - one of the PyAbel authors suggested padding out the data.
                        to_trans = np.concatenate([realisations[t_ind, :], np.array([0.0])])
                        transform_res[t_ind, :] = direct_transform(to_trans, dr=dr, verbose=False, backend="python")[
                            :-1
                        ]
                    elif inv_abel_method == "basex":
                        transform_res[t_ind, :] = basex_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "hansen_law_ho0":
                        transform_res[t_ind, :] = hansenlaw_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "hansen_law_ho1":
                        transform_res[t_ind, :] = hansenlaw_transform(
                            realisations[t_ind, :], dr=dr, hold_order=1, verbose=False
                        )
                    elif inv_abel_method == "onion_bordas":
                        transform_res[t_ind, :] = onion_bordas_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "onion_peeling":
                        transform_res[t_ind, :] = onion_peeling_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "two_point":
                        transform_res[t_ind, :] = two_point_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "three_point":
                        transform_res[t_ind, :] = three_point_transform(realisations[t_ind, :], dr=dr, verbose=False)
                    elif inv_abel_method == "daun":
                        transform_res[t_ind, :] = daun_transform(realisations[t_ind, :], dr=dr, verbose=False)

                # The result is NO LONGER an astropy quantity, so we need to set that up again - we also transpose to
                #  orient it properly
                transformed = Quantity(transform_res, sb_prof.values_unit / sb_prof.radii_unit).T

                # Grab the radii that we need for the density profile we're about to set up
                dens_rads = sb_prof.radii.copy()
                dens_rads_errs = sb_prof.radii_err.copy()
                dens_deg_rads = sb_prof.deg_radii.copy()

                # Now need to make sure the units of the transformed model are what we need
                if sb_prof.values_unit.is_equivalent("ct/(s*arcmin**2)"):
                    # If the SB profile is in count/s/arcmin^2 then the abel transform will have
                    #  units of ct/s/(arcmin^2 kpc), so I create a quantity which will convert the arcmin^2 to kpc^2
                    conv = (
                        Quantity(
                            ang_to_rad(Quantity(1, "arcmin"), src.redshift, src.cosmo).to("kpc").value, "kpc/arcmin"
                        )
                        ** 2
                    )
                    transformed /= conv
                elif sb_prof.values_unit.is_equivalent("ct/(s*kpc**2)"):
                    pass
                else:
                    raise NotImplementedError(
                        "Haven't yet added support for surface brightness profiles in "
                        "other units, don't really know how you even got here."
                    )

                # We convert the volume element to cm^3 now; this is the unit we expect for the density conversion
                transformed = transformed.to("ct/(s*cm^3)")

                # We multiply by the conversion factor that is unique to the cluster and calculated earlier to take
                #  the transformed profile to a gas number density (n_gas as seen in Eckert et al. 2016, eq. 2).
                num_dens_dist = np.sqrt(transformed * conv_factors[tel][src_ind]) * (1 + e_to_p_ratio)

                med_num_dens = np.nanpercentile(num_dens_dist, 50, axis=1)
                num_dens_err = np.nanstd(num_dens_dist, axis=1)

                # Setting up the instrument and ObsID to pass into the density profile definition
                cur_obs_val = parsed_obs_id[tel][src_ind]
                cur_inst_val = parsed_inst[tel][src_ind]
                if cur_obs_val is None or cur_inst_val is None:
                    cur_inst = "combined"
                    cur_obs = "combined"
                else:
                    cur_inst = cur_inst_val
                    cur_obs = cur_obs_val

                try:
                    # I now allow the user to decide if they want to generate number or mass density profiles using
                    #  this function, and here is where that distinction is made
                    if num_dens:
                        dens_prof = GasDensity3D(
                            dens_rads.to("kpc"),
                            med_num_dens,
                            sb_prof.centre,
                            src.name,
                            cur_obs,
                            cur_inst,
                            inv_abel_method,
                            sb_prof,
                            dens_rads_errs,
                            num_dens_err,
                            deg_radii=dens_deg_rads,
                            auto_save=True,
                            telescope=tel,
                        )
                    else:
                        # The mean molecular weight multiplied by the proton mass
                        conv_mass = MEAN_MOL_WEIGHT * m_p
                        dens_prof = GasDensity3D(
                            dens_rads.to("kpc"),
                            (med_num_dens * conv_mass).to("Msun/Mpc^3"),
                            sb_prof.centre,
                            src.name,
                            cur_obs,
                            cur_inst,
                            inv_abel_method,
                            sb_prof,
                            dens_rads_errs,
                            (num_dens_err * conv_mass).to("Msun/Mpc^3"),
                            deg_radii=dens_deg_rads,
                            auto_save=True,
                            telescope=tel,
                        )

                    src.update_products(dens_prof)
                    final_dens_profs[tel][src_ind] = dens_prof

                    # If, for some reason, there are some inf/NaN values in any of the quantities
                    #  passed to the GasDensity3D declaration, this is where an error will be thrown
                except ValueError:
                    final_dens_profs[tel][src_ind] = None
                    warn(
                        f"One or more of the quantities passed to the init of {src.name}'s density profile "
                        "has a NaN or Inf value in it.",
                        stacklevel=2,
                    )

            dens_prog.update(1)

    return final_dens_profs


def ann_spectra_apec_norm(
    sources: GalaxyCluster | ClusterSample,
    outer_radii: Quantity | list[Quantity],
    num_dens: bool = True,
    annulus_method: str = "min_snr",
    min_snr: float = 30,
    min_cnt: int | Quantity = Quantity(1000, "ct"),
    min_width: Quantity = Quantity(20, "arcsec"),
    use_combined: bool = True,
    use_worst: bool = False,
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2, "keV"),
    psf_corr: bool = False,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
    allow_negative: bool = False,
    exp_corr: bool = True,
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: int | float | None = None,
    over_sample: float | None = None,
    one_rmf: bool = True,
    freeze_met: bool = True,
    abund_table: str = "angr",
    temp_lo_en: Quantity = Quantity(0.3, "keV"),
    temp_hi_en: Quantity = Quantity(7.9, "keV"),
    use_cross_arf: bool = False,
    first_fit_start_pars: bool = True,
    detmap_bin: int = 200,
    max_sep: Quantity | int | list[Quantity | int | None] | np.ndarray | None = Quantity(60, "arcsec"),
    cross_arf_pairs: list | np.ndarray | None = None,
    num_data_real: int = 10000,
    sigma: int = 1,
    num_cores: int = NUM_CORES,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
) -> dict[str, list[GasDensity3D | None]]:
    """
    A method of measuring density profiles using XSPEC fits of a set of Annular Spectra. First
    checks whether the required annular spectra already exist and have been fit using XSPEC, if not
    then they are generated and fitted, and APEC normalisation profiles will be produced (with
    projected temperature profiles also being made as a useful extra). Then the apec normalisation
    profile will be used, with knowledge of the source's redshift and chosen analysis cosmology, to
    produce a density profile from the APEC normalisation.

    :param GalaxyCluster/ClusterSample sources: An individual or sample of sources to calculate 3D
        gas density profiles for.
    :param str/Quantity outer_radii: The name or value of the outer radius to use for the generation
        of the spectrum (for instance 'r200' would be acceptable for a GalaxyCluster, or
        Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in region files), then any
        inner radius will be ignored. If you are generating for multiple sources, then you can also
        pass a Quantity with one entry per source.
    :param bool num_dens: If True then a number density profile will be generated, otherwise a mass
        density profile will be generated.
    :param str annulus_method: The method by which the annuli are designated, this can be 'min_snr'
        (which will use the min_snr_proj_temp_prof function), or 'min_cnt' (which will use the
        min_cnt_proj_temp_prof function).
    :param int/float min_snr: The minimum signal-to-noise which is allowable in a given annulus, used if
        annulus_method is set to 'min_snr'.
    :param int/Quantity min_cnt: The minimum background subtracted counts which are allowable in a
        given annulus, used if annulus_method is set to 'min_cnt'.
    :param Quantity min_width: The minimum allowable width of an annulus. The default is set to 20
        arcseconds to try and avoid PSF effects.
    :param bool use_combined: If True (and annulus_method is set to 'min_snr') then the combined
        RateMap will be used for signal-to-noise annulus calculations, this is overridden by
        use_worst. If True (and annulus_method is set to 'min_cnt') then combined RateMaps will be
        used for annulus count calculations, if False then the median observation (in terms of
        counts) will be used.
    :param bool use_worst: If True then the worst observation of the cluster (ranked by global
        signal-to-noise) will be used for signal-to-noise annulus calculations. Used if
        annulus_method is set to 'min_snr'.
    :param Quantity lo_en: The lower energy bound of the RateMap to use for the signal-to-noise or
        background subtracted count calculations.
    :param Quantity hi_en: The upper energy bound of the RateMap to use for the signal-to-noise or
        background subtracted count calculations.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected RateMap or not.
    :param str psf_model: If the RateMap you want to use is PSF corrected, this is the PSF model
        used.
    :param int psf_bins: If the RateMap you want to use is PSF corrected, this is the number of PSFs
        per side in the PSF grid.
    :param str psf_algo: If the RateMap you want to use is PSF corrected, this is the algorithm
        used.
    :param int psf_iter: If the RateMap you want to use is PSF corrected, this is the number of
        iterations.
    :param bool allow_negative: Should pixels in the background subtracted count map be allowed to
        go below zero, which results in a lower signal-to-noise (and can result in a negative
        signal-to-noise).
    :param bool exp_corr: Should signal-to-noises be measured with exposure time correction, default
            is True. I recommend that this be true for combined observations, as exposure time could
            change quite dramatically across the combined product.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts
        per channel. To disable minimum counts, set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal-to-noise in
        each channel. To disable minimum signal-to-noise, set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable.
        e.g. if over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that
        energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a
        particular ObsID-instrument combination - this is much faster in some circumstances, however
        the RMF does depend slightly on position on the detector.
    :param bool freeze_met: Whether the metallicity parameter in the fits to annuli in XSPEC should
        be frozen.
    :param str abund_table: The abundance table to use both for the conversion from n_exn_p to n_e^2
        during density calculation, and the XSPEC fit.
    :param Quantity temp_lo_en: The lower energy limit for the XSPEC fits to annular spectra.
    :param Quantity temp_hi_en: The upper energy limit for the XSPEC fits to annular spectra.
    :param bool use_cross_arf: Should the annular spectrum fit be run using cross-arfs to attempt to account for
        cross-contamination of different annuli.
    :param bool first_fit_start_pars: Should a 'standard' fit (without cross-arfs) be run first in order to get
        first fit starting values for the model parameters. Default is True - if any of the starting annular fits fail
        then the default starting values will be used for those annuli.
    :param int detmap_bin: The spatial binning applied to event lists to create the detector maps used in the
        calculations of cross-arf effective areas. The default is 200, smaller values will increase the resolution
        but will cause dramatically slower calculations.
    :param Quantity/int/List[Union[Quantity, int, None]]/np.ndarray max_sep: The maximum separation between annuli
        for which a cross-ARF will be generated. Can be passed as an astropy Quantity (angular or physical distance
        between annulus midpoints), an integer (difference in annulus indices, e.g. 1 for adjacent annuli only), or
        None (all off-diagonal pairs). For samples, a list/array with one entry per source may be passed. Default is
        Quantity(60, 'arcsec').
    :param list/np.ndarray cross_arf_pairs: Explicit pairs of annulus indices for which cross-ARFs should be
        generated. For a single source, an (N, 2) array/list of [source_ann_id, cross_ann_id] pairs (or a list of
        such arrays/lists, one per source for a sample). Overrides max_sep if supplied. Default is None.
    :param int num_data_real: The number of random realisations to generate when propagating profile
        uncertainties.
    :param int sigma: What sigma uncertainties should newly created profiles have, the default is 2σ.
    :param int num_cores: The number of cores to use (if running locally), default is set to 90% of
        available.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be
        used for this XSPEC spectral fit. If a stacking procedure for a particular telescope is not
        supported, this function will instead use individual spectra for an ObsID. The default is
        False.
    :param str/List[str] telescope: Telescope(s) to produce density profiles from. Default is None, in which
        case density profiles will be produced from all telescopes associated with a source.
    :return: A list of the 3D gas density profiles measured by this function, though if the
        measurement was not successful, an entry of None will be added to the list.
    :rtype: List[GasDensity3D]
    """
    if annulus_method not in ALLOWED_ANN_METHODS:
        a_meth = ", ".join(ALLOWED_ANN_METHODS)
        raise ValueError(
            f"That is not a valid method for deciding where to place annuli, please use one of these; {a_meth}"
        )

    if annulus_method == "min_snr":
        # This returns the boundary radii for the annuli
        ann_rads = min_snr_proj_temp_prof(
            sources,
            outer_radii,
            min_snr,
            min_width,
            use_combined,
            use_worst,
            lo_en,
            hi_en,
            psf_corr,
            psf_model,
            psf_bins,
            psf_algo,
            psf_iter,
            allow_negative,
            exp_corr,
            group_spec,
            min_counts,
            min_sn,
            over_sample,
            one_rmf,
            freeze_met,
            abund_table,
            temp_lo_en,
            temp_hi_en,
            use_cross_arf=use_cross_arf,
            first_fit_start_pars=first_fit_start_pars,
            detmap_bin=detmap_bin,
            max_sep=max_sep,
            cross_arf_pairs=cross_arf_pairs,
            num_cores=num_cores,
            stacked_spectra=stacked_spectra,
            telescope=telescope,
        )
    elif annulus_method == "min_cnt":
        # This returns the boundary radii for the annuli, based on a minimum number of counts per
        # annulus
        ann_rads = min_cnt_proj_temp_prof(
            sources,
            outer_radii,
            min_cnt,
            min_width,
            use_combined,
            lo_en,
            hi_en,
            psf_corr,
            psf_model,
            psf_bins,
            psf_algo,
            psf_iter,
            group_spec,
            min_counts,
            min_sn,
            over_sample,
            one_rmf,
            freeze_met,
            abund_table,
            temp_lo_en,
            temp_hi_en,
            use_cross_arf=use_cross_arf,
            first_fit_start_pars=first_fit_start_pars,
            detmap_bin=detmap_bin,
            max_sep=max_sep,
            cross_arf_pairs=cross_arf_pairs,
            num_cores=num_cores,
            stacked_spectra=stacked_spectra,
            telescope=telescope,
        )
    elif annulus_method == "growth":
        raise NotImplementedError("This method isn't implemented yet")

    # Collecting all the associated telescopes here for later use
    telescope = list(ann_rads.keys())

    # So we can iterate through sources without worrying if there's more than one cluster
    # Separate variable name to make Mypy happy, as it doesn't like GalaxyCluster | ClusterSample variables
    #  being reassigned with a list
    src_list = [sources] if not isinstance(sources, ClusterSample) else sources

    # Don't need to check abundance table input because that happens in min_snr_proj_temp_prof and
    # the gas_density_profile method of APECNormalisation1D
    spec_fit_conf = {
        "lo_en": temp_lo_en,
        "hi_en": temp_hi_en,
        "freeze_met": freeze_met,
        "abund_table": abund_table,
        "use_cross_arf": use_cross_arf,
        "first_fit_start_pars": first_fit_start_pars,
        "detmap_bin": detmap_bin,
    }
    final_dens_profs: dict[str, list[GasDensity3D | None]] = {tel: [None] * len(src_list) for tel in telescope}
    with tqdm(desc="Generating density profiles from annular spectra", total=len(src_list)) as dens_prog:
        for src_ind, src in enumerate(src_list):
            for tel in telescope:
                cur_rads = ann_rads[tel][src_ind]

                try:
                    # The normalisation profile(s) from the fit that produced the projected
                    # temperature profile.
                    apec_norm_prof = src.get_apec_norm_profiles(
                        cur_rads,
                        group_spec,
                        min_counts,
                        min_sn,
                        over_sample,
                        spec_fit_conf=spec_fit_conf,
                        telescope=tel,
                    )
                    # obs_id = "combined"
                    # inst = "combined"
                    # Seeing as we're here, I might as well make a density profile from the apec
                    # normalisation profile
                    dens_prof = apec_norm_prof.gas_density_profile(
                        src.redshift, src.cosmo, abund_table, num_data_real, sigma, num_dens
                    )

                    # Then I store it in the source
                    src.update_products(dens_prof)
                    final_dens_profs[tel][src_ind] = dens_prof

                # It is possible that no normalisation profile exists because the spectral fitting
                # failed, we account for that here
                except NoProductAvailableError:
                    warn(
                        f"The relevant APEC normalisation profile for {src.name} cannot be located, and a density "
                        "profile cannot be calculated.",
                        stacklevel=2,
                    )
                    final_dens_profs[tel][src_ind] = None

                # It's also possible that the gas_density_profile method of our normalisation
                # profile is going to throw a ValueError because some values are infinite or NaNs
                # - we have to catch that too
                except ValueError:
                    warn(
                        f"The calculated density profile for {src.name} contains NaN values, and is considered "
                        "invalid.",
                        stacklevel=2,
                    )
                    final_dens_profs[tel][src_ind] = None

            dens_prog.update(1)

    return final_dens_profs
