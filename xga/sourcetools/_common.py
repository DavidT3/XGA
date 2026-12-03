#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/11/26, 2:06 PM. Copyright (c) The Contributors.

from collections.abc import Sequence
from warnings import warn

import numpy as np
from astropy.units import Quantity

from .. import NUM_CORES
from ..exceptions import ModelNotAssociatedError, NotAssociatedError
from ..generate.sas._common import region_setup
from ..imagetools.psf import rl_psf
from ..models import BaseModel1D
from ..products.profile import GasDensity3D
from ..samples import BaseSample, ClusterSample
from ..sources import BaseSource, GalaxyCluster
from ..xspec import single_temp_apec
from .misc import model_check


def _get_all_telescopes(sources: BaseSource | BaseSample | Sequence[BaseSource]) -> list[str]:
    """
    Returns a list of all the telescopes associated with at least one source. For most functions within
    xga.sourcetools, the initial sources argument may be a list, so the 'telescopes' attribute can't be
    used.

    :param BaseSource/BaseSample/List[BaseSource] sources: The sources to extract telescope information from.
    :return: A list of telescope names that are associated with at least one of the sources
        that were passed in.
    :rtype: List[str]
    """
    if isinstance(sources, (BaseSource, BaseSample)):
        all_telescopes = sources.telescopes
    else:
        # This collects all telescopes associated with each source, so there will be duplicates
        all_telescopes_inc_dups = []
        for src in sources:
            all_telescopes_inc_dups.extend(src.telescopes)
        # Now removing the duplicates
        all_telescopes = list(set(all_telescopes_inc_dups))

    return all_telescopes


def _setup_global(
    sources: GalaxyCluster | list[GalaxyCluster] | ClusterSample,
    outer_radius: str | Quantity,
    global_radius: str | Quantity,
    abund_table: str,
    group_spec: bool,
    min_counts: int,
    min_sn: int | float | None,
    over_sample: int | float | None,
    num_cores: int,
    psf_bins: int,
    stacked_spectra: bool,
    telescope: str | list[str],
    global_temp_success_check: bool = False,
) -> tuple[list[GalaxyCluster] | ClusterSample, Quantity | list[Quantity], dict]:
    """
    Internal function to see if a source/sources have a measured global temperature, single_temp_apec
    is run before the check is done. It also runs the region_setup() method to fetch the outer radii
    of the annular bins of profiles. This method is used in _setup_inv_abel_dens_onion_temp, which
    is then used in entropy and mass profile functions.

    :param BaseSource/List[BaseSource]/BaseSample sources: The sources to check for a global
        temperature measurement.
    :param str/Quantity outer_radius: The radius out to which you wish to measure gas density and
        temperature profiles. This can either be a string radius name (like 'r500') or an astropy
        quantity. That quantity should have as many entries as there are sources.
    :param str/Quantity global_radius: This is a radius for a 'global' temperature measurement,
        which is both used as an initial check of data quality, and feeds into the conversion factor
        required for density measurements. This may also be passed as either a named radius or a
        quantity.
    :param str abund_table: The abundance table to use for fitting, and the conversion factor
        required during density calculations.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts
        per channel. To disable minimum counts set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal-to-noise in
        each channel. To disable minimum signal-to-noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable.
        e.g. if over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at
        that energy.
    :param int num_cores: The number of cores on your local machine which this function is allowed,
        default is 90% of the cores in your system.
    :param int psf_bins: The number of bins per side when generating a grid of PSFs for image
        correction prior to surface brightness profile (and thus density) measurements.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be
        used for this XSPEC spectral fit. If a stacking procedure for a particular telescope is not
        supported, this function will instead use individual spectra for an ObsID. The default is
        False.
    :param str/List[str] telescope: The telescope(s) for which we are setting up spectral fits.
    :param bool global_temp_success_check: If True this function ensures that global spectra are generated
        and fit with a single temperature apec model, and then determines if those fits were successful
        by attempting to retrieve global temperature values. A dictionary (telescopes as keys) of lists of
        True/False values (True representing that a global temperature could be retrieved) is constructed and
        returned, as a way for XGA functions to assess data quality. Default is False, in which case all values
        in the returned dictionary of lists will be True.
    :return: A tuple. The first elements are the sources. The second are the Quantity objects
        describing the outer_radii of the regions used for annular bins. The third is a dictionary
        with telescope keys, containing a list of True and False values, depending on if the source
        has a global temperature or not (all entries will be set to True if global_temp_success_check=False).
    :rtype: Tuple[Union[BaseSource, List[BaseSource], BaseSample], Union[Quantity, List[Quantity]], dict]
    """
    out_rads = region_setup(sources, outer_radius, Quantity(0, "arcsec"), False, "", num_cores=num_cores)[-1]
    global_out_rads = region_setup(sources, global_radius, Quantity(0, "arcsec"), False, "", num_cores=num_cores)[-1]

    # If the user didn't specify a particular telescope, or telescopes, from which we are to
    #  produce temperature profiles, we fetch all associated with at least one source
    if telescope is None:
        src_telescopes = _get_all_telescopes(sources)
    elif isinstance(telescope, str):
        src_telescopes = [telescope]
    else:
        src_telescopes = telescope

    # If a single source has been passed we will put it in a list - that way we can iterate over the list
    #  in the same way we iterate over samples
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    # If XMM is associated with at least one source, we'll run PSF correction
    if "xmm" in src_telescopes:
        # We also want to make sure that everything has a PSF corrected image, using all the default settings
        rl_psf(src_list, bins=psf_bins, num_cores=num_cores)

    # If the global_temp_success_check argument is True, we need to generate and fit the global spectra, as we will
    #  need to determine whether there are successful global temperature measurements available.
    if global_temp_success_check:
        single_temp_apec(
            src_list,
            global_radius,
            abund_table=abund_table,
            group_spec=group_spec,
            min_counts=min_counts,
            min_sn=min_sn,
            over_sample=over_sample,
            num_cores=num_cores,
            stacked_spectra=stacked_spectra,
            telescope=telescope,
        )

    # We want to return a dictionary of telescope keys and values that are a list of len(sources) where
    # each element in the list is a boolean indicated whether a glob temp has been measured
    # ie. has_glob_temp = {'xmm' : [True, True, False], 'erosita' : [True, True, True]}
    has_glob_temp: dict[str, list[bool]] = {key: [] for key in src_telescopes}
    for src_ind, src in enumerate(src_list):
        # We cycle over the telescopes in the Sample and not the Source, so that every list in
        # has_glob_temp is the same length
        for tel in src_telescopes:
            # In the case that no success check on global temperature measurements was requested, we
            #  will return True for every source that has the current telescope associated.
            if not global_temp_success_check:
                if tel in src.telescopes:
                    has_glob_temp[tel].append(True)
                else:
                    has_glob_temp[tel].append(False)
            # Otherwise, we check whether the fits were successful
            else:
                try:
                    if tel in ["erosita", "erass"] and len(src.obs_ids[tel]) > 1:
                        # A temporary temperature variable
                        src.get_temperature(
                            global_out_rads[src_ind],
                            tel,
                            "constant*tbabs*apec",
                            group_spec=group_spec,
                            min_counts=min_counts,
                            min_sn=min_sn,
                            over_sample=over_sample,
                            stacked_spectra=stacked_spectra,
                        )
                    else:
                        src.get_temperature(
                            global_out_rads[src_ind],
                            tel,
                            "constant*tbabs*apec",
                            group_spec=group_spec,
                            min_counts=min_counts,
                            min_sn=min_sn,
                            over_sample=over_sample,
                        )
                    has_glob_temp[tel].append(True)
                except ModelNotAssociatedError:
                    warn(
                        f"The global temperature fit for {src.name} has failed, which means a temperature "
                        f"profile from annular spectra is unlikely to be possible, and we will not attempt it.",
                        stacklevel=2,
                    )
                    has_glob_temp[tel].append(False)
                # If the telescope is not associated with this source, a NotAssociatedError will be raised
                except NotAssociatedError:
                    has_glob_temp[tel].append(False)

    return src_list, out_rads, has_glob_temp


def _setup_inv_abel_dens_onion_temp(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    outer_radius: str | Quantity,
    sb_model: str | list[str] | BaseModel1D | list[BaseModel1D],
    dens_model: str | list[str] | BaseModel1D | list[BaseModel1D],
    temp_model: str | list[str] | BaseModel1D | list[BaseModel1D],
    global_radius: Quantity,
    fit_method: str = "mcmc",
    num_walkers: int = 20,
    num_steps: int = 20000,
    sb_pix_step: int = 1,
    sb_min_snr: int | float = 0.0,
    inv_abel_method: str | None = None,
    temp_annulus_method: str = "min_snr",
    temp_min_snr: int | float = 30,
    temp_min_cnt: int | Quantity = Quantity(1000, "ct"),
    temp_min_width: Quantity = Quantity(20, "arcsec"),
    temp_use_combined: bool = True,
    temp_use_worst: bool = False,
    freeze_met: bool = True,
    abund_table: str = "angr",
    temp_lo_en: Quantity = Quantity(0.3, "keV"),
    temp_hi_en: Quantity = Quantity(7.9, "keV"),
    use_cross_arf: bool = False,
    first_fit_start_pars: bool = True,
    detmap_bin: int = 200,
    max_sep: Quantity | int | list[Quantity | int | None] | np.ndarray | None = Quantity(60, "arcsec"),
    cross_arf_pairs: list | np.ndarray | None = None,
    group_spec: bool = True,
    spec_min_counts: int = 5,
    spec_min_sn: int | float | None = None,
    over_sample: float | None = None,
    one_rmf: bool = True,
    num_cores: int = NUM_CORES,
    show_warn: bool = True,
    psf_bins: int = 4,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
    global_temp_success_check: bool = False,
) -> tuple[list[GalaxyCluster] | ClusterSample, dict, dict, dict, dict, list[str]]:
    """
    Internal function to run the common setup functions that are needed for mass, entropy, and pressure profile
    measurements.

    :param GalaxyCluster/ClusterSample sources: The galaxy cluster, or sample of galaxy clusters,
        that are having their hydrostatic masses/entropy measured.
    :param str/Quantity outer_radius: The radius out to which you wish to measure gas density and temperature
        profiles. This can either be a string radius name (like 'r500') or an astropy quantity. That quantity should
        have as many entries as there are sources.
    :param str/List[str]/BaseModel1D/List[BaseModel1D] sb_model: The model(s) to be fit to the cluster surface
        profile(s). You may pass the string name of a model (for single or multiple clusters), a single instance
        of an XGA model class (for single or multiple clusters), a list of string names (one entry for each cluster
        being analysed), or a list of XGA model instances (one entry for each cluster being analysed).
    :param str/List[str]/BaseModel1D/List[BaseModel1D] dens_model: The model(s) to be fit to the cluster density
        profile(s). You may pass the string name of a model (for single or multiple clusters), a single instance
        of an XGA model class (for single or multiple clusters), a list of string names (one entry for each cluster
        being analysed), or a list of XGA model instances (one entry for each cluster being analysed).
    :param str/List[str]/BaseModel1D/List[BaseModel1D] temp_model: The model(s) to be fit to the cluster temperature
        profile(s). You may pass the string name of a model (for single or multiple clusters), a single instance
        of an XGA model class (for single or multiple clusters), a list of string names (one entry for each cluster
        being analysed), or a list of XGA model instances (one entry for each cluster being analysed).
    :param str/Quantity global_radius: This is a radius for a 'global' temperature measurement, which is both used as
        an initial check of data quality, and feeds into the conversion factor required for density measurements. This
        may also be passed as either a named radius or a quantity.
    :param str fit_method: The method to use for fitting profiles within this function, default is 'mcmc'.
    :param int num_walkers: If fit_method is 'mcmc' this is the number of walkers to initialise for
        the ensemble sampler.
    :param int num_steps: If fit_method is 'mcmc' this is the number steps for each walker to take.
    :param int sb_pix_step: The width (in pixels) of each annular bin for the surface brightness profiles, default is 1.
    :param int/float sb_min_snr: The minimum allowed signal to noise for the surface brightness profiles. Default
        is 0, which disables automatic re-binning.
    :param str inv_abel_method: The method which should be used for the inverse abel transform of the model which
        is fitted to the surface brightness profile. This overrides the default method for the model, which is either
        'analytical' for models with an analytical solution to the inverse abel transform, or 'direct' for
        models which don't have an analytical solution. Default is None.
    :param str temp_annulus_method: The method by which the temperature profile annuli are designated, this can
        be 'min_snr' (which will use the min_snr_proj_temp_prof function), or 'min_cnt' (which will use the
        min_cnt_proj_temp_prof function).
    :param int/float temp_min_snr: The minimum signal-to-noise for a temperature measurement annulus, default is 30.
    :param int/Quantity temp_min_cnt: The minimum background subtracted counts which are allowable in a given
        temperature annulus, used if temp_annulus_method is set to 'min_cnt'.
    :param Quantity temp_min_width: The minimum allowable width of a temperature annulus. The default is set to
        20 arcseconds to try and avoid PSF effects.
    :param bool temp_use_combined: If True (and temp_annulus_method is set to 'min_snr') then the combined
        RateMap will be used for signal-to-noise annulus calculations, this is overridden by temp_use_worst. If
        True (and temp_annulus_method is set to 'min_cnt') then combined RateMaps will be used for temperature
        annulus count calculations, if False then the median observation (in terms of counts) will be used.
    :param bool temp_use_worst: If True then the worst observation of the cluster (ranked by global signal-to-noise)
        will be used for signal-to-noise temperature annulus calculations. Used if temp_annulus_method is set
        to 'min_snr'.
    :param bool freeze_met: Whether the metallicity parameter in the fits to annuli in XSPEC should be frozen.
    :param str abund_table: The abundance table to use for fitting, and the conversion factor required during density
        calculations.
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
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int spec_min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param int/float spec_min_sn: If generating a grouped spectrum, this is the minimum signal-to-noise in each channel.
        To disable minimum signal-to-noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
        ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
        slightly on position on the detector.
    :param int num_cores: The number of cores on your local machine which this function is allowed, default is
        90% of the cores in your system.
    :param bool show_warn: Should profile fit warnings be shown, or only stored in the profile models.
    :param int psf_bins: The number of bins per side when generating a grid of PSFs for image correction prior
        to surface brightness profile (and thus density) measurements.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be
        used for this XSPEC spectral fit. If a stacking procedure for a particular telescope is not
        supported, this function will instead use individual spectra for an ObsID. The default is False.
    :param str/List[str] telescope: Telescope(s) that the user wants to use to produce a profile. Default is
        None, in which case profiles will be produced from all telescopes associated with a source.
    :param bool global_temp_success_check: If True, global spectra in an aperture of radius 'global_radius' are
        generated and fit, and the success (or failure) of the fits are used to decide whether to attempt
        to measure the profiles this function is setting up for - the logic being that if there are no successful
        global fits then the data may be poor quality. Default is False.
    :return: A tuple. The first elements are the sources. The second is a dens_prof_dict with source
        strings as keys, and values of dictionaries with telescope keys and values of the density
        profile objects (i.e. {src_string: {tel : dens_prof}}). The third is a temp_prof_dict with source
        strings as keys, and values of dictionaries with telescope keys and values of the temperature
        profile objects (i.e. {src_string: {tel : temp_prof}}). The fourth is a dens_model_dict, with
        source strings as keys and density models as values. The fifth is a temp_model_dict, with
        source strings as keys and temperature models as values. The sixth is the list of telescopes we're working on.
    :rtype: Tuple[Union[BaseSource, List[BaseSource], BaseSample], dict, dict, dict, dict, List[str]]
    """
    # If the user didn't specify a particular telescope, or telescopes, from which we are to
    #  produce temperature profiles, we fetch all associated with at least one source
    if telescope is None:
        src_telescopes = _get_all_telescopes(sources)
    elif isinstance(telescope, str):
        src_telescopes = [telescope]
    else:
        src_telescopes = telescope

    # Using a new variable name for the returned iterable of sources to make Mypy happy, as it doesn't like
    #  variables of one type to be reassigned with another
    src_list, outer_rads, has_glob_temp = _setup_global(
        sources,
        outer_radius,
        global_radius,
        abund_table,
        group_spec,
        spec_min_counts,
        spec_min_sn,
        over_sample,
        num_cores,
        psf_bins,
        stacked_spectra,
        src_telescopes,
        global_temp_success_check,
    )

    rads_dict = {str(src_list[r_ind]): r for r_ind, r in enumerate(outer_rads)}

    # This checks and sets up a predictable structure for the models needed for this measurement.
    # Using new variable names to make Mypy happy, as it doesn't like variables of one type being reassigned with
    #  another (list[BaseModel1D | str])
    checked_sb_model = model_check(src_list, sb_model)
    checked_dens_model = model_check(src_list, dens_model)
    checked_temp_model = model_check(src_list, temp_model)

    # I also set up dictionaries, so that models for specific clusters (as you can pass individual model instances
    #  for different clusters) are assigned to the right source when we start cutting down the sources based on
    #  whether a measurement has been successful
    sb_model_dict = {str(src_list[m_ind]): m for m_ind, m in enumerate(checked_sb_model)}
    dens_model_dict = {str(src_list[m_ind]): m for m_ind, m in enumerate(checked_dens_model)}
    temp_model_dict = {str(src_list[m_ind]): m for m_ind, m in enumerate(checked_temp_model)}

    # Here we take only the sources that have a successful global temperature measurement for at
    # least one of the associated telescopes
    cut_sources = []
    for src_ind, src in enumerate(src_list):
        # The format of has_glob_temp is a dictionary with telescope keys, and then an array of booleans
        # ie. has_glob_temp = {'xmm' : [True, True, False], 'erosita' : [True, True, True]}
        # So we need to cycle through each key and collect the correct indicies to the corresponding source
        # has_temp is storing the boolean for every telescope
        has_temp = []
        for key in has_glob_temp:
            has_temp.append(has_glob_temp[key][src_ind])

        # If a source has a global temperature from at least one telescope, we'll continue analysing
        # If the sum is 0 that means every element in has_temp was False, and we discard this source
        if sum(has_temp) > 0:
            cut_sources.append(src)

    # Collecting the abridged radii needed now we have cut the sources
    cut_rads = Quantity([rads_dict[str(src)] for src in cut_sources])
    if len(cut_sources) == 0:
        raise ValueError("No sources have a successful global temperature measurement.")

    # I know this looks nasty, but I had to do this to avoid a circular import error
    from ..sourcetools.temperature import onion_deproj_temp_prof

    # Attempt to measure their 3D temperature profiles
    temp_profs = onion_deproj_temp_prof(
        cut_sources,
        cut_rads,
        temp_annulus_method,
        temp_min_snr,
        temp_min_cnt,
        temp_min_width,
        temp_use_combined,
        temp_use_worst,
        min_counts=spec_min_counts,
        min_sn=spec_min_sn,
        over_sample=over_sample,
        one_rmf=one_rmf,
        freeze_met=freeze_met,
        abund_table=abund_table,
        temp_lo_en=temp_lo_en,
        temp_hi_en=temp_hi_en,
        use_cross_arf=use_cross_arf,
        first_fit_start_pars=first_fit_start_pars,
        detmap_bin=detmap_bin,
        max_sep=max_sep,
        cross_arf_pairs=cross_arf_pairs,
        num_cores=num_cores,
        stacked_spectra=stacked_spectra,
        telescope=src_telescopes,
    )

    # We are reorganising this temp_profs output so it is easier to cycle through in later functions
    # temp_prof_dict will have sources as keys, then a dictionary value, this dictionary has
    # telescope keys with values that are the profile object, ie. {src1: {'xmm' : Profile}}
    temp_prof_dict = {}
    for p_ind, _p in enumerate(cut_sources):
        # this is the nested dict that will have telescope keys and profile object values
        src_dict = {}
        for tel in temp_profs:
            # temp_profs is of the form {'xmm': [Profile, Profile, etc.]}
            src_dict[tel] = temp_profs[tel][p_ind]
        temp_prof_dict[str(cut_sources[p_ind])] = src_dict

    # Now we take only the sources that have successful 3D temperature profiles.
    # We do the temperature profile stuff first because its more difficult, and why should we waste
    # time on a density profile if the temperature profile cannot even be measured.
    # We keep sources that have at least one successfully measured profile from any of the associated telescopes.
    cut_cut_sources = []
    for p_ind, _p in enumerate(cut_sources):
        # the string of the source objects is the key in temp_prof_dict
        src_key = str(cut_sources[p_ind])
        # storing the profile objects for every telescope in this list
        has_prof = []
        for tel in temp_prof_dict[src_key]:
            prof = temp_prof_dict[src_key][tel]
            has_prof.append(prof)
        # keeping a source if at least one profile has been measured for any of the telescopes
        if has_prof.count(None) != len(temp_prof_dict[src_key]):
            cut_cut_sources.append(cut_sources[p_ind])

    cut_cut_rads = Quantity([rads_dict[str(src)] for src in cut_cut_sources])

    # And checking again if this stage of the measurement worked out
    if len(cut_cut_sources) == 0:
        raise ValueError("No sources have a successful temperature profile measurement.")

    # We also need to setup the sb model list for our cut sample
    sb_models_cut = [sb_model_dict[str(src)] for src in cut_cut_sources]
    # I know this looks nasty, but I had to do this to avoid a circular import error
    from ..sourcetools.density import inv_abel_fitted_model

    dens_profs = inv_abel_fitted_model(
        cut_cut_sources,
        sb_models_cut,
        fit_method,
        cut_cut_rads,
        pix_step=sb_pix_step,
        min_snr=sb_min_snr,
        abund_table=abund_table,
        psf_bins=psf_bins,
        num_walkers=num_walkers,
        num_steps=num_steps,
        group_spec=group_spec,
        min_counts=spec_min_counts,
        min_sn=spec_min_sn,
        over_sample=over_sample,
        conv_outer_radius=global_radius,
        inv_abel_method=inv_abel_method,
        num_cores=num_cores,
        show_warn=show_warn,
        stacked_spectra=stacked_spectra,
        telescope=src_telescopes,
    )

    # Once again reformatting this output to lookup density profiles based on source
    # so dens_prof_dict will be of the form: {src_key : {'xmm': prof, 'erosita': prof} etc.}
    dens_prof_dict = {}
    for p_ind, _p in enumerate(cut_cut_sources):
        # this is the nested dict that will have telescope keys and profile object values
        # Separate variable name from src_dict above to make Mypy happy, as it doesn't like
        #  dict[str, GasTemperature3D | None] variables being reassigned as dict[str, GasDensity3D | None]
        dens_src_dict: dict[str, GasDensity3D | None] = {}
        for tel in dens_profs:
            # dens_profs is of the form {'xmm': [Profile, Profile, etc.]}
            dens_src_dict[tel] = dens_profs[tel][p_ind]
        dens_prof_dict[str(cut_cut_sources[p_ind])] = dens_src_dict

    return src_list, dens_prof_dict, temp_prof_dict, dens_model_dict, temp_model_dict, src_telescopes
