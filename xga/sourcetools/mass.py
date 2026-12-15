#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/13/26, 8:56 AM. Copyright (c) The Contributors.
"""Functions for measuring hydrostatic mass profiles and overdensity masses of galaxy clusters."""

from warnings import warn

import numpy as np
from astropy.units import Quantity
from tqdm import tqdm

from .. import NUM_CORES
from ..exceptions import XGAFitError
from ..models import BaseModel1D
from ..products.profile import HydrostaticMass
from ..samples import ClusterSample
from ..sources import GalaxyCluster
from ._common import _setup_inv_abel_dens_onion_temp


def inv_abel_dens_onion_temp(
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
) -> dict[str, list[HydrostaticMass | None]] | list[HydrostaticMass | None]:
    """
    A convenience function that should allow the user to easily measure hydrostatic masses of a sample of galaxy
    clusters, elegantly dealing with any sources that have inadequate data or aren't fit properly. For the sake
    of convenience, I have taken away a lot of choices that can be passed into the density and temperature
    measurement routines, and if you would like more control then please manually define a hydrostatic mass profile
    object.

    This function uses the inv_abel_fitted_model density measurement function, and the onion_deproj_temp_prof
    temperature measurement function (with the minimum signal to noise criteria for deciding on the annular
    spectra sizes).

    :param GalaxyCluster/ClusterSample sources: The galaxy cluster, or sample of galaxy clusters, that you wish to
        measure hydrostatic masses for.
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
    :param int/float spec_min_sn: If generating a grouped spectrum, this is the minimum signal to noise in each channel.
        To disable minimum signal to noise set this parameter to None.
    :param bool over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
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
    :param str/List[str] telescope: Telescope(s) to produce hydrostatic mass profiles from. Default is None, in
        which case hydrostatic mass profiles will be produced from all telescopes associated with a source.
    :param bool global_temp_success_check: If True then this function will only attempt to measure a mass profile
        from a particular telescope if a single temperature apec fit to a global spectrum within an aperture of
        radius 'global_radius' produced a successfully measured temperature - in many cases the failure of a
        global temperature fit indicates that annular spectral fits will also fail. HOWEVER, if you have very
        high signal-to-noise spectra then global fits can also fail because there are too many resolvable temperature
        components to get a good fit from a single temperature apec model, so be cautious. Default is False.
    :return: A dictionary of hydrostatic mass profile lists measured by this function - the keys are telescope
        names. The values are lists with one entry per source, even if the source in question doesn't have
        that telescope associated or the profile construction process failed.
    :rtype: Dict[str, List[Union[HydrostaticMass, None]]]/List[Union[HydrostaticMass, None]]
    """
    # Call this common function which checks for whether temperature profiles/density profiles exist, if not creates
    #  them, and tries to fit the requested models to them - implemented like this because it is an identical process
    #  to that required by the specific entropy function of similar name
    setup_res = _setup_inv_abel_dens_onion_temp(
        sources,
        outer_radius,
        sb_model,
        dens_model,
        temp_model,
        global_radius,
        fit_method,
        num_walkers,
        num_steps,
        sb_pix_step,
        sb_min_snr,
        inv_abel_method,
        temp_annulus_method,
        temp_min_snr,
        temp_min_cnt,
        temp_min_width,
        temp_use_combined,
        temp_use_worst,
        freeze_met,
        abund_table,
        temp_lo_en,
        temp_hi_en,
        use_cross_arf,
        first_fit_start_pars,
        detmap_bin,
        max_sep,
        cross_arf_pairs,
        group_spec,
        spec_min_counts,
        spec_min_sn,
        over_sample,
        one_rmf,
        num_cores,
        show_warn,
        psf_bins,
        stacked_spectra,
        telescope,
        global_temp_success_check,
    )
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type being reassigned
    #  with another
    src_list, dens_prof_dict, temp_prof_dict, dens_model_dict, temp_model_dict, telescope = setup_res

    # So I can a dict of profiles with telescope keys, a tad more elegant than fetching them
    #  from the sources sometimes
    final_mass_profs: dict[str, list[HydrostaticMass | None]] = {tel: [None] * len(src_list) for tel in telescope}

    # Better to use a with statement for tqdm, so its shut down if something fails inside
    prog_desc = "Generating {} hydrostatic mass profile"
    with tqdm(desc=prog_desc.format("None"), total=len(src_list)) as onwards:
        for src_ind, src in enumerate(src_list):
            onwards.set_description(prog_desc.format(src.name))
            for tel in telescope:
                if tel not in src.telescopes:
                    continue

                # If every stage of this analysis has worked then we setup the hydro mass profile
                if (
                    (str(src) in dens_prof_dict)
                    and (dens_prof_dict[str(src)][tel] is not None)
                    and (str(src) in temp_prof_dict)
                    and (temp_prof_dict[str(src)][tel] is not None)
                ):
                    # This fetches out the correct density and temperature profiles
                    d_prof = dens_prof_dict[str(src)][tel]
                    t_prof = temp_prof_dict[str(src)][tel]

                    # And the appropriate temperature and density models
                    d_model = dens_model_dict[str(src)]
                    t_model = temp_model_dict[str(src)]

                    # Set up the hydrogen mass profile using the temperature radii as they will tend to be spaced a lot
                    #  wider than the density radii.
                    try:
                        rads = t_prof.radii.copy()[1:]
                        rad_errs = t_prof.radii_err.copy()[1:]
                        deg_rads = src.convert_radius(rads, "deg")
                        hy_mass = HydrostaticMass(
                            t_prof,
                            d_prof,
                            t_model,
                            d_model,
                            rads,
                            rad_errs,
                            deg_rads,
                            fit_method,
                            num_walkers,
                            num_steps,
                            show_warn=show_warn,
                            progress=False,
                            telescope=tel,
                            auto_save=True,
                        )
                        # Add the profile to the source storage structure
                        src.update_products(hy_mass)
                        # Also put it into a list for returning
                        final_mass_profs[tel][src_ind] = hy_mass
                    except XGAFitError:
                        warn(
                            f"A fit failure occurred in the {tel} hydrostatic mass profile definition for {src.name}.",
                            stacklevel=2,
                        )
                        final_mass_profs[tel][src_ind] = None
                    except ValueError:
                        warn(
                            f"A mass of less than zero was measured by the {tel} hydrostatic mass profile "
                            f"for {src.name}; this is not physical and the profile is not "
                            "valid.",
                            stacklevel=2,
                        )
                        final_mass_profs[tel][src_ind] = None

                # If the density generation failed we give a warning here
                elif str(src) in dens_prof_dict:
                    warn(f"The {tel} density profile for {src.name} could not be generated", stacklevel=2)
                    # No density means no mass, so we append None to the list
                    final_mass_profs[tel][src_ind] = None

                elif str(src) in temp_prof_dict:
                    warn(f"The {tel} temperature profile for {src.name} could not be generated", stacklevel=2)
                    # No temp means no mass, so we append None to the list
                    final_mass_profs[tel][src_ind] = None
                else:
                    # And again this is a failure state, so we append a None to the list
                    final_mass_profs[tel][src_ind] = None

                onwards.update(1)
            onwards.set_description("Complete")

    # In case only one source is being analysed
    if len(final_mass_profs) == 1:
        # this will select the inner nested dictionary
        return next(iter(final_mass_profs.values()))

    return final_mass_profs
