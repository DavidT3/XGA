#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/16/26, 12:58 PM. Copyright (c) The Contributors.
"""End-to-end pipeline for measuring galaxy cluster X-ray luminosities, temperatures, and overdensity radii."""

from warnings import warn

import numpy as np
import pandas as pd
from astropy.cosmology import Cosmology
from astropy.units import Quantity, Unit, UnitConversionError

from xga import DEFAULT_COSMO, NUM_CORES
from xga.exceptions import ModelNotAssociatedError, ProductGenerationError, XGADeveloperError
from xga.generate.ciao import specextract_spectrum
from xga.generate.esass import srctool_spectrum
from xga.generate.sas import evselect_spectrum
from xga.products import ScalingRelation
from xga.relations.clusters.RT import arnaud_r500
from xga.relations.clusters.TL import xcs_sdss_r500_52_TL
from xga.samples import ClusterSample
from xga.xspec import single_temp_apec

# This just sets the data columns that MUST be present in the sample data passed by the user
LT_REQUIRED_COLS = ["ra", "dec", "name", "redshift"]


def luminosity_temperature_pipeline(
    sample_data: pd.DataFrame,
    start_aperture: Quantity,
    use_peak: bool = False,
    peak_find_method: str = "hierarchical",
    convergence_frac: float = 0.1,
    min_iter: int = 3,
    max_iter: int = 10,
    rad_temp_rel: ScalingRelation = arnaud_r500,
    lum_en: Quantity = Quantity([[0.5, 2.0], [0.01, 100.0]], "keV"),
    freeze_nh: bool = True,
    freeze_met: bool = True,
    freeze_temp: bool = False,
    start_temp: Quantity = Quantity(3.0, "keV"),
    temp_lum_rel: ScalingRelation = xcs_sdss_r500_52_TL,
    lo_en: Quantity = Quantity(0.3, "keV"),
    hi_en: Quantity = Quantity(7.9, "keV"),
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: float | None = None,
    over_sample: float | None = None,
    back_inn_rad_factor: float = 1.05,
    back_out_rad_factor: float = 1.5,
    clean_obs: bool = True,
    clean_obs_threshold: float = 0.7,
    save_samp_results_path: str | None = None,
    save_rad_history_path: str | None = None,
    cosmo: Cosmology = DEFAULT_COSMO,
    telescope: str = "xmm",
    search_distance: Quantity = None,
    stacked_spectra: bool = False,
    timeout: Quantity = Quantity(1, "hr"),
    include_core_pnt_srcs: bool | list[bool] | np.ndarray = True,
    num_cores: int = NUM_CORES,
) -> tuple[ClusterSample, pd.DataFrame, pd.DataFrame]:
    """
    This is the XGA pipeline for measuring overdensity radii, and the temperatures and luminosities within the
    radii, for a sample of clusters. No knowledge of the overdensity radii of the clusters is required
    beforehand, only the position and redshift of the objects. A name is also required for each of them.


    TARGETING A PARTICULAR OVERDENSITY RADIUS (e.g. R500)

    You may wish to measure R500, R2500, R200 (or other overdensities) values for your sample of clusters - the
    target overdensity is configured by the scaling relation passed to the 'rad_temp_rel' argument. Each
    scaling relation object included in XGA should be aware of the outer aperture that its values are measured
    within; if you are using your own scaling relation, make sure to set the 'outer_aperture' argument.

    The scaling relation also defines whether a core aperture is excluded - i.e. does this LTR pipeline use
    core-excised temperatures/luminosities to make predictions. For that, the 'core_radius_fraction' argument
    of the scaling relation must have been passed when it was created.


    The pipeline works by measuring a temperature from a spectrum generated with radius equal to the
    'start_aperture', and the using the radius temperature relation ('rad_temp_rel') to infer a value for the
    overdensity radius you are targeting. The cluster's overdensity radius is set equal to the new radius estimate,
    and we repeat the process.

    A cluster radius measurement is accepted if the 'current' estimate of the radius is considered to be converged
    with the last estimate. For instance if 'convergence_frac' is set to 0.1, convergence occurs when a change of
    less than 10% from the last radius estimate is measured. The radii cannot be assessed for convergence until
    at least 'min_iter' iterations have been passed, and the iterative process will end if the number of iterations
    reaches 'max_iter'.

    In its standard mode the pipeline will only work for clusters that we can successfully measure temperatures
    for, which requires a minimum data quality - as such you may find that some do not achieve successful radius
    measurements with this pipeline. In these cases the pipeline should not error, but the failure will be recorded
    in the results and radius history dataframes returned from the function (and optionally written to CSV files).
    The pipeline will also gracefully handle SAS spectrum generation failures, removing the offending clusters from
    the sample being analysed and warning the user of the failure.

    If YOUR DATA ARE OF A LOW QUALITY, you may wish to run the pipeline in 'frozen-temperature' mode, where the
    temperature is not allowed to vary during the spectral fits, instead staying at the initial value. Each iteration
    the luminosity from the model is read out and, with the help of a temperature-luminosity relation supplied through
    'temp_lum_rel', used to estimate the temperature that the next spectral fit will be frozen at. To activate this
    mode, set 'freeze_temp=True'.

    As with all XGA sources and samples, the XGA luminosity-temperature pipeline DOES NOT require all objects
    passed in the sample_data to have X-ray observations. Those that do not will simply be filtered out.

    This pipeline will not read in previous XSPEC fits in its current form, though previously generated spectra
    will be read in.

    :param pd.DataFrame sample_data: A dataframe of information on the galaxy clusters. The columns 'ra', 'dec',
        'name', and 'redshift' are required for this pipeline to work.
    :param Quantity start_aperture: This is the radius used to generate the first set of spectra for each
        cluster, which in turn are fit to produce the first temperature estimate.
    :param bool use_peak: If True then XGA will measure an X-ray peak coordinate and use that as the centre for
        spectrum generation and fitting, and the peak coordinate will be included in the results dataframe/csv.
        If False then the coordinate in sample_data will be used. Default is False.
    :param str peak_find_method: Which peak finding method should be used (if use_peak is True). Default is
        'hierarchical' (uses XGA's hierarchical clustering peak finder), 'simple' may also be passed in which
        case the brightest unmasked pixel within the source region will be selected.
    :param float convergence_frac: This defines how close a current radii estimate must be to the last
        radii measurement for it to count as converged. The default value is 0.1, which means the current-to-last
        estimate ratio must be between 0.9 and 1.1.
    :param int min_iter: The minimum number of iterations before a radius can converge and be accepted. The
        default is 3.
    :param int max_iter: The maximum number of iterations before the loop exits and the pipeline moves on. This
        makes sure that the loop has an exit condition and won't continue on forever. The default is 10.
    :param ScalingRelation rad_temp_rel: The scaling relation used to convert a cluster temperature measurement
        for into an estimate of an overdensity radius. The y-axis must be radii, and the x-axis must be temperature.
        The pipeline will attempt to determine the overdensity radius you are attempting to measure for by checking
        the name of the y-axis; it must contain 2500, 500, or 200 to indicate the overdensity. The default is the
        R500-Tx Arnaud et al. 2005 relation.
    :param Quantity lum_en: The energy bands in which to measure luminosity. The default is
        Quantity([[0.5, 2.0], [0.01, 100.0]], 'keV'), corresponding to the 0.5-2.0keV and bolometric bands.
    :param bool freeze_nh: Controls whether the hydrogen column density (nH) should be frozen during XSPEC fits to
        spectra, the default is True.
    :param bool freeze_met: Controls whether metallicity should be frozen during XSPEC fits to spectra, the default
        is True. Leaving metallicity free to vary tends to require more photons to achieve a good fit.
    :param bool freeze_temp: Controls whether temperature should be frozen (i.e. the pipeline would run in
        frozen-temperature mode) during XSPEC fits to spectra. Can be used in the case of low signal-to-noise data.
        The default is False.
    :param Quantity start_temp: Sets the start temperature for the XSPEC fits to spectra. When in frozen-temperature
        mode this represents the initial guess of temperature. Either a single value, or a non-scalar quantity with
        one entry per cluster can be passed. Default is 3 keV
    :param ScalingRelation temp_lum_rel: A temperature-luminosity relation. If running in frozen-temperature
        mode, this is used to convert the fit luminosity (from a spectral fit where only the normalisation is
        allowed to vary) to a temperature, which is then used as the fixed temperature for the next iteration.
    :param Quantity lo_en: The lower energy limit for the data to be fitted by XSPEC. The default is 0.3 keV.
    :param Quantity hi_en: The upper energy limit for the data to be fitted by XSPEC. The default is 7.9 keV, but
        reducing this value may help achieve a good fit for suspected lower temperature systems.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param float min_sn: If generating a grouped spectrum, this is the minimum signal-to-noise in each channel.
        To disable minimum signal-to-noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param float back_inn_rad_factor: This factor is multiplied by an analysis region radius, and gives the inner
        radius for the background region. Default is 1.05.
    :param float back_out_rad_factor: This factor is multiplied by an analysis region radius, and gives the outer
        radius for the background region. Default is 1.5.
    :param bool clean_obs: Should the observations be subjected to a minimum coverage check, i.e. whether a
        certain fraction of a certain region is covered by an ObsID. Default is True.
    :param float clean_obs_threshold: The minimum coverage fraction for an observation to be kept for analysis.
    :param str save_samp_results_path: The path to save the final results (temperatures, luminosities, radii) to.
        The default is None, in which case no file will be created. This information is also returned from this
        function.
    :param str save_rad_history_path: The path to save the radii history for all clusters. This specifies what the
        estimated radius was for each cluster at each iteration step, in kpc. The default is None, in which case no
        file will be created. This information is also returned from this function.
    :param Cosmology cosmo: The cosmology to use for sample declaration, and thus for all analysis. The default
        cosmology is a flat LambdaCDM concordance model.
    :param str telescope: The telescope whose data we should use for this run of the pipeline. We currently only
        support using one telescope at a time for this tool. Default is 'xmm'.
    :param Quantity search_distance: The radius to search for observations within, the default is None in which
        case a standard search distance for the telescope specified by 'telescope' will be used.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for the
        XSPEC spectral fits. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False, though for eROSITA survey data it is
        strongly recommended that this be set to True.
    :param Quantity timeout: This sets the amount of time an XSPEC fit can run before it is
        timed out, the default is 1 hour.
    :param bool/List[bool]/np.ndarray include_core_pnt_srcs: Controls whether bright point sources near the
        user-defined coordinates (hopefully in cluster cores) are left unmasked (the default) or are masked during
        spectrum generation. Default is True, in which case such point sources will NOT be included in masks, in
        case they are a bright cool core. Lists or arrays of boolean values may also be supplied, for more nuanced
        control.
    :param int num_cores: The number of cores that can be used for spectrum generation and fitting. The default is
        90% of the cores detected on the system.
    :return: The GalaxyCluster sample object used for this analysis, the dataframe of results for all input
        objects (even those for which the pipeline was unsuccessful), and the radius history dataframe for the
        clusters.
    :rtype: Tuple[ClusterSample, pd.DataFrame, pd.DataFrame]
    """
    # Given the nature of most eROSITA data, I am putting this here as a message to the user with some advice
    if telescope == "erass" and not stacked_spectra:
        warn(
            "It is strongly recommended that 'stacked_spectra' be set to True for eROSITA survey observations.",
            stacklevel=2,
        )

    # This is because eROSITA results are still pretty new and most scaling relations in this module (at the time
    #  of writing) are from XMM data - it is known that Tx values can be different between eROSITA and XMM (from
    #  Turner et al. eFEDS-XCS paper).
    if telescope != "xmm":
        warn(
            "Scaling relations packaged in this module are currently based off of XMM data - eROSITA & Chandra "
            "temperatures have been shown to be somewhat discrepant, so be cautious or provide your own "
            "scaling relations.",
            stacklevel=2,
        )

    # I want the sample to be passed in as a DataFrame, so I can easily extract the information I need
    if not isinstance(sample_data, pd.DataFrame):
        raise TypeError(
            "The sample_data argument must be a Pandas DataFrame, with the following columns; {}".format(
                ", ".join(LT_REQUIRED_COLS)
            )
        )

    # Also have to make sure that the required information exists in the dataframe, otherwise obviously this tool
    #  is not going to work
    if not set(LT_REQUIRED_COLS).issubset(sample_data.columns):
        raise KeyError(
            "Not all required columns ({}) are present in the sample_data DataFrame.".format(
                ", ".join(LT_REQUIRED_COLS)
            )
        )

    # Copy the input DataFrame before any potential name normalisation so we do not mutate the caller's DataFrame
    sample_data = sample_data.copy()
    if (sample_data["name"].str.contains(" ") | sample_data["name"].str.contains("_")).any():
        warn(
            "One or more cluster name has been modified. Empty spaces (' ') are removed, and underscores ('_') are "
            "replaced with hyphens ('-').",
            stacklevel=2,
        )
        sample_data["name"] = sample_data["name"].apply(lambda x: x.replace(" ", "").replace("_", "-"))

    # A key part of this process is a relation between the temperature we measure, and the overdensity radius. As
    #  scaling relations can be between basically any two parameters, and I want this relation object to be an XGA
    #  scaling relation instance, I need to check some things with the rad_temp_rel passed by the user
    if not isinstance(rad_temp_rel, ScalingRelation):
        raise TypeError("The 'rad_temp_rel' argument requires an XGA ScalingRelation instance to be passed.")
    elif not rad_temp_rel.x_unit.is_equivalent(Unit("keV")):
        raise UnitConversionError(
            "The x-unit of the relation passed for the 'rad_temp_rel' (radius-temperature "
            f"relation) argument is {rad_temp_rel.x_unit.to_string()}, and cannot be converted to "
            "keV."
        )
    elif not rad_temp_rel.y_unit.is_equivalent(Unit("kpc")):
        raise UnitConversionError(
            "The y-unit of the relation passed for the 'rad_temp_rel' (radius-temperature "
            f"relation) argument is {rad_temp_rel.y_unit.to_string()}, and cannot be converted to "
            "kpc."
        )
    elif rad_temp_rel.telescope != telescope:
        raise ValueError(
            f"The relation passed for the 'rad_temp_rel' argument was made for the {rad_temp_rel.telescope} "
            f"telescope, but this pipeline is running for the {telescope} telescope (specified by the 'telescope' "
            "argument)."
        )

    # I'm going to make sure that the user isn't allowed to request that it not iterate at all
    if min_iter < 2:
        raise ValueError("The minimum number of iterations set by 'min_iter' must be 2 or more.")

    # Also have to make sure the user hasn't something daft like make min_iter larger than max_iter
    if max_iter <= min_iter:
        raise ValueError(f"The max_iter value ({max_iter}) is less than or equal to the min_iter value ({min_iter}).")

    # Trying to determine the targeted overdensity based on the name of the 'outer_aperture'
    # The LT pipeline will not process if using a fixed aperture
    if isinstance(rad_temp_rel.outer_aperture, Quantity):
        raise TypeError(
            "The XGA luminosity-temperature-radius pipeline requires that the radius-temperature relation "
            "passed to 'rad_temp_rel' be measured within overdensity radii (e.g. R500), not a fixed "
            f"numerical aperture such as {rad_temp_rel.outer_aperture.to_string()}"
        )
    elif rad_temp_rel.outer_aperture is None:
        raise TypeError(
            "The XGA luminosity-temperature-radius pipeline requires that the radius-temperature relation "
            "passed to 'rad_temp_rel' have its 'outer_aperture' property set."
        )

    # We already checked the string format when declaring a scaling relation, so we know if we got this
    #  far it should definitely be in the format of am overdensity name
    o_dens = rad_temp_rel.outer_aperture.lower()

    # Overdensity radius argument for the declaration of the sample
    o_dens_arg = {o_dens: start_aperture}

    # We also read out the core radius fraction into a smaller variable name, for later use
    core_rad_frac = rad_temp_rel.core_radius_fraction

    # Another warning if there is a combination of core-excision and frozen-temperature mode
    if rad_temp_rel.core_excised and freeze_temp:
        warn("Core-excised temperatures will not be reported when running in frozen-temperature mode.", stacklevel=2)

    # The XGA LTR pipeline can be run in 'frozen temperature mode', which does not allow the temperature to vary
    #  during the fitting process - instead it fixes the temperature at some value and essentially fits for the
    #  normalisation, measures the luminosity, and uses that combined with a temp-lum scaling relation to calculate
    #  the temperature that the next fitting step should be fixed at
    rel_lum_bounds: Quantity | None = None
    if freeze_temp and not isinstance(temp_lum_rel, ScalingRelation):
        raise TypeError(
            "The pipeline is operating in frozen-temperature mode, which means that at each step we "
            "must estimate the next temperature with a temperature-luminosity relation; as such "
            "'temp_lum_rel' cannot be None."
        )
    elif freeze_temp:
        if not temp_lum_rel.x_unit.is_equivalent(Unit("erg/s")):
            raise UnitConversionError(
                "Frozen-temperature mode requires a temperature-luminosity relation, but the x-unit "
                f"of the relation passed for argument 'rad_temp_rel' is {temp_lum_rel.x_unit.to_string()}. It cannot "
                "be converted to erg/s."
            )
        elif not temp_lum_rel.y_unit.is_equivalent(Unit("keV")):
            raise UnitConversionError(
                "Frozen-temperature mode requires a temperature-luminosity relation, but the y-unit "
                f"of the relation passed for argument 'rad_temp_rel' is {temp_lum_rel.y_unit.to_string()}. It cannot "
                "be converted to keV."
            )
        elif temp_lum_rel.outer_aperture != o_dens:
            raise ValueError(
                "The outer aperture used to construct the relation passed as the 'temp_lum_rel' "
                f"argument ({temp_lum_rel.outer_aperture}), does not match the target overdensity "
                f"({o_dens})."
            )
        elif temp_lum_rel.core_radius_fraction != rad_temp_rel.core_radius_fraction:
            raise ValueError(
                "The core radius used to construct the relation passed as the 'temp_lum_rel' "
                f"argument ({temp_lum_rel.core_radius_fraction}), does not match that of the passed temperature-radius "
                f"relation ({rad_temp_rel.core_radius_fraction})."
            )
        elif temp_lum_rel.telescope != telescope:
            raise ValueError(
                f"The relation passed for the 'temp_lum_rel' argument was made for the {temp_lum_rel.telescope} "
                f"telescope, but this pipeline is running for the {telescope} telescope (specified by the 'telescope' "
                "argument)."
            )

        # We ensure that the energy bounds used to measure the luminosity in the temperature-luminosity relation are
        #  also being measured by our pipeline run - if they aren't already then we add them and give the user a
        #  warning. This is a bit of a clunky way of checking, but ah well these arrays will always be tiny
        rel_lum_bounds = temp_lum_rel.x_energy_bounds

        # Have to make sure that the return from that wasn't None
        if rel_lum_bounds is None:
            raise TypeError(
                "The supplied temperature-luminosity relation does not have the energy bounds which "
                "the luminosity was measured set - you can remedy this by setting the "
                "'x_energy_bounds' property."
            )

        present = False
        for row_ind in range(len(lum_en)):
            if np.isin(rel_lum_bounds, lum_en[row_ind, :]).sum() == 2:
                present = True
                break

        # If the luminosity energies aren't being measured (based on the value of lum_en passed by the user), then
        #  we make sure to add it, so that we have a matching luminosity to feed into the scaling relation
        if not present:
            lum_en = np.vstack([lum_en, rel_lum_bounds])
            warn(
                "The passed value of 'lum_en' meant that the energy-bound luminosity required to predict "
                "temperature from the passed temperature-luminosity scaling relation would not be measured - the"
                "required energy bounds have been added.",
                stacklevel=2,
            )

    # Keeps track of the current iteration number
    iter_num = 0

    # Set up the ClusterSample to be used for this process (I did consider setting up a new one each time but that
    #  adds overhead, and I think that this way should work fine).
    samp = ClusterSample(
        sample_data["ra"].to_numpy(),
        sample_data["dec"].to_numpy(),
        sample_data["redshift"].to_numpy(),
        sample_data["name"].to_numpy(),
        use_peak=use_peak,
        peak_find_method=peak_find_method,
        clean_obs=clean_obs,
        clean_obs_threshold=clean_obs_threshold,
        clean_obs_reg=o_dens,
        load_fits=False,
        cosmology=cosmo,
        back_inn_rad_factor=back_inn_rad_factor,
        back_out_rad_factor=back_out_rad_factor,
        **o_dens_arg,
        telescope=telescope,
        search_distance=search_distance,
        include_core_pnt_srcs=include_core_pnt_srcs,
    )

    # As it is possible some clusters in the sample_data dataframe don't actually have X-ray data, we copy
    #  the sample_data and cut it down, so it only contains entries for clusters that were loaded in the sample at the
    #  beginning of this process
    loaded_samp_data = sample_data.copy()
    loaded_samp_data = loaded_samp_data[loaded_samp_data["name"].isin(samp.names)]

    # This is a boolean array of whether the current radius has been accepted or not - starts off False
    acc_rad = np.full(len(samp), False)

    # In this dictionary we're going to keep a record of the radius history for all clusters for each step. The
    #  keys are names, and the initial setup will have the start aperture as the first entry in the list of
    #  radii for each cluster
    rad_hist = {n: [start_aperture.value] for n in samp.names}

    # This will hopefully be eventually replaced with GalaxyCluster instances storing their own overdensity radius
    #  errors, but for now we use a quantity to keep track of the uncertainties we calculate for the radii. We
    #  initially set it up as None because then we can create an appropriately sized quantity after the first run
    #  of spectrum generation, taking into account any systems that failed for some reason
    cur_rad_errs = None

    # This while loop (never thought I'd be using one of them in XGA!) will keep going either until all radii have been
    #  accepted OR until we reach the maximum number  of iterations
    while acc_rad.sum() != len(samp) and iter_num < max_iter:
        # We have a try-except looking for SAS generation errors - they will only be thrown once all the spectrum
        #  generation processes have finished, so we know that the spectra that didn't throw an error exist and
        #  are fine
        try:
            # TODO THIS WILL BENEFIT FROM THE FUTURE UNIVERSAL SPECTRUM GENERATION FUNCTION
            # Run the spectrum generation for the current values of the over density radius
            if telescope == "xmm":
                # This will generate either core-included or core-excluded spectra - if the user wants to employ
                #  core-included spectra for inference of radii then core_rad_frac will be zero
                evselect_spectrum(
                    samp,
                    samp.get_radius(o_dens),
                    samp.get_radius(o_dens) * core_rad_frac,
                    num_cores=num_cores,
                    one_rmf=False,
                    group_spec=group_spec,
                    min_counts=min_counts,
                    min_sn=min_sn,
                    over_sample=over_sample,
                )

            elif telescope == "erosita" or telescope == "erass":
                # This will generate either core-included or core-excluded spectra - if the user wants to employ
                #  core-included spectra for inference of radii then core_rad_frac will be zero
                srctool_spectrum(
                    samp,
                    samp.get_radius(o_dens),
                    samp.get_radius(o_dens) * core_rad_frac,
                    group_spec=group_spec,
                    min_counts=min_counts,
                    min_sn=min_sn,
                    num_cores=num_cores,
                    combine_tm=stacked_spectra,
                )
            elif telescope == "chandra":
                # This will generate either core-included or core-excluded spectra - if the user wants to employ
                #  core-included spectra for inference of radii then core_rad_frac will be zero
                specextract_spectrum(
                    samp,
                    samp.get_radius(o_dens),
                    samp.get_radius(o_dens) * core_rad_frac,
                    num_cores=num_cores,
                    group_spec=group_spec,
                    min_counts=min_counts,
                    min_sn=min_sn,
                )
            else:
                raise NotImplementedError(
                    "Support for telescopes other than XMM, eROSITA, and Chandra is not yet implemented."
                )
            # If the end of evselect_spectrum doesn't throw a ProductGenerationError then we know we're all good, so we
            #  define the not_bad_gen_ind to just contain an index for all the clusters
            not_bad_gen_ind = np.nonzero(samp.names)
        except ProductGenerationError as err:
            # Otherwise if something went wrong we can parse the error messages and extract the names of the sources
            #  for which the error occurred
            poss_bad_gen = list(
                set(
                    [
                        me.message.split(" is the associated source")[0].split("- ")[-1]
                        for i_err in err.message
                        for me in i_err
                    ]
                )
            )
            # Do also need to check that the entries in poss_bad_gen are actually source names - as XGA is raising
            #  the errors we're parsing, we SHOULD be able to rely on them being a certain format, but we had better
            #  be safe
            bad_gen = [en for en in poss_bad_gen if en in samp.names]
            if len(bad_gen) != len(poss_bad_gen):
                # If there are entries in poss_bad_gen that ARE NOT names in the sample, then something has gone wrong
                #  with the error parsing, and we need to warn the user.
                problem = [en for en in poss_bad_gen if en not in samp.names]
                warn(
                    "ProductGenerationError parsing has recovered a string that is not a source name, a "
                    "problem source may not have been removed from the sample (contact the development team). The "
                    "offending strings are, {}".format(", ".join(problem)),
                    stacklevel=2,
                )

            # Just to be safe I'm adding a check to make sure bad_gen has entries
            if len(bad_gen) == 0:
                raise ProductGenerationError(
                    "Failed to identify sources for which spectrum generation failed."
                ) from err

            # We define the indices that WON'T have been removed from the sample (so these can be used to address
            #  things like the pr_rs quantity we defined up top
            not_bad_gen_ind = np.nonzero(~np.isin(samp.names, bad_gen))
            acc_rad = acc_rad[not_bad_gen_ind]
            # TODO This should be replaced with storing the radii uncertainties in the sources, but this will do
            #  for now I think
            # Have to make sure that, if the current radius errors are not None (i.e. they have been set by a previous
            #  iteration) we remove any that were associated with a source that has now been removed.
            if cur_rad_errs is not None:
                cur_rad_errs = cur_rad_errs[not_bad_gen_ind]

            # Then we can cycle through those names and delete the sources from the sample (throwing a hopefully
            #  useful warning as well).
            for bad_name in bad_gen:
                if bad_name in samp.names:
                    del samp[bad_name]
            warn(
                "Some sources ({}) have been removed because of spectrum generation failures.".format(
                    ", ".join(bad_gen)
                ),
                stacklevel=2,
            )

        # We fit the spectra that we just generated using the current values of the overdensity radii (be they
        #  core-included or core-excluded),
        single_temp_apec(
            samp,
            samp.get_radius(o_dens),
            samp.get_radius(o_dens) * core_rad_frac,
            lum_en=lum_en,
            freeze_nh=freeze_nh,
            freeze_met=freeze_met,
            lo_en=lo_en,
            hi_en=hi_en,
            group_spec=group_spec,
            min_counts=min_counts,
            min_sn=min_sn,
            over_sample=over_sample,
            one_rmf=False,
            num_cores=num_cores,
            start_temp=start_temp,
            freeze_temp=freeze_temp,
            stacked_spectra=stacked_spectra,
            timeout=timeout,
        )

        # This is for the standard use of this pipeline, where the temperature has been allowed to vary during the
        #  spectral fit - as such we are reading out the measured temperatures here
        if not freeze_temp:
            # Just reading out the temperatures, not the uncertainties at the moment
            tx_all = samp.Tx(
                telescope,
                samp.get_radius(o_dens),
                inner_radius=samp.get_radius(o_dens) * core_rad_frac,
                quality_checks=False,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                stacked_spectra=stacked_spectra,
                fit_conf={"lum_en": lum_en, "freeze_nh": freeze_nh, "freeze_met": freeze_met, "start_temp": start_temp},
            )
            txs = tx_all[:, 0]
            tx_errs = tx_all[:, 1]
        # But, if the pipeline has been run in frozen temperature mode then there ARE no temperatures to read out, so
        #  the temperature-luminosity scaling relation has to step in for us, and we just need to read out Lxs
        else:
            if rel_lum_bounds is None or temp_lum_rel is None:
                raise TypeError(
                    "The pipeline is operating in frozen-temperature mode, so 'temp_lum_rel' must be set and "
                    "have its 'x_energy_bounds' property defined."
                )
            lx_all = samp.Lx(
                samp.get_radius(o_dens),
                inner_radius=samp.get_radius(o_dens) * core_rad_frac,
                telescope=telescope,
                quality_checks=False,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                lo_en=rel_lum_bounds[0],
                hi_en=rel_lum_bounds[1],
                stacked_spectra=stacked_spectra,
                fit_conf={
                    "lum_en": lum_en,
                    "freeze_nh": freeze_nh,
                    "freeze_met": freeze_met,
                    "start_temp": start_temp,
                    "freeze_temp": freeze_temp,
                },
            )
            lxs = lx_all[:, 0]
            lx_errs = lx_all[:, 1:]
            # We can also propagate errors in the predict method - so we pass the lx_errs
            tx_all = temp_lum_rel.predict(lxs, samp.redshifts, cosmo, lx_errs)
            txs = tx_all[:, 0]
            tx_errs = tx_all[:, 1]

        # This uses the scaling relation to predict the overdensity radius from the measured temperatures
        pr_rs_all = rad_temp_rel.predict(txs, samp.redshifts, samp.cosmo, tx_errs)
        pr_rs = pr_rs_all[:, 0]
        pr_r_errs = pr_rs_all[:, 1]

        # It is possible that some of these radius entries are going to be NaN - the result of NaN temperature values
        #  passed through the 'predict' method of the scaling relation. As such we identify any NaN results and
        #  remove the radii from the pr_rs array as we're going to do the same for the clusters in the sample
        bad_pr_rs = np.where(np.isnan(pr_rs))[0]
        pr_rs = np.delete(pr_rs, bad_pr_rs)
        pr_r_errs = np.delete(pr_r_errs, bad_pr_rs)
        acc_rad = np.delete(acc_rad, bad_pr_rs)

        # If this is the first iteration then cur_rad_errs will be None, and we need to set up a quantity that is the
        #  same length as the sample (which could be smaller than it was initially because of spectrum generation
        #  failures or some such thing)
        if cur_rad_errs is None:
            cur_rad_errs = pr_r_errs
        else:
            # Have to trim the cur_rad_errs array to match, as we don't currently store overdensity radius errors within
            #  source classes
            cur_rad_errs = np.delete(cur_rad_errs, bad_pr_rs)

        # I am also actually going to remove the clusters with NaN results from the sample - if the NaN was caused
        #  by something like a fit not converging then it's going to keep trying over and over again and that could
        #  slow everything down.
        # I make sure not to try to remove clusters which I've ALREADY removed further up because their spectral
        #  generation failed.
        for name in samp.names[bad_pr_rs]:
            del samp[name]

        # There was probably a more elegant way to do this, but if the pipeline is operating in frozen temperature mode
        #  I read out the lxs from the current sample, and convert them into temperature estimations using the
        #  temperature-luminosity scaling relation. Those estimates are set as the start_temp value, and so will be
        #  fed into the next spectral fit as the frozen temperature value
        # This HAS to go here because it is after sources have been deleted from the sample (if any are) and BEFORE
        #  the overdensity radius calculated from this iteration is added to the sources
        if freeze_temp:
            if rel_lum_bounds is None or temp_lum_rel is None:
                raise TypeError(
                    "The pipeline is operating in frozen-temperature mode, so 'temp_lum_rel' must be set and "
                    "have its 'x_energy_bounds' property defined."
                )
            all_lx = samp.Lx(
                samp.get_radius(o_dens),
                inner_radius=samp.get_radius(o_dens) * core_rad_frac,
                telescope=telescope,
                quality_checks=False,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                lo_en=rel_lum_bounds[0],
                hi_en=rel_lum_bounds[1],
                stacked_spectra=stacked_spectra,
                fit_conf={
                    "lum_en": lum_en,
                    "freeze_nh": freeze_nh,
                    "freeze_met": freeze_met,
                    "start_temp": start_temp,
                    "freeze_temp": freeze_temp,
                },
            )
            lxs = all_lx[:, 0]
            lx_errs = all_lx[:, 1]
            all_start_temp = temp_lum_rel.predict(lxs, samp.redshifts, cosmo, lx_errs)
            start_temp = all_start_temp[:, 0]
            start_temp_errs = all_start_temp[:, 1]

        # The basis of this method is that we measure a temperature, starting in some user-specified fixed aperture,
        #  and then use that to predict an overdensity radius (something far more useful than a fixed aperture). This
        #  process is repeated until the radius fraction converges to within the user-specified limit.
        # It should also be noted that each cluster is made to iterate at least `min_iter` times, nothing will be
        #  allowed to just accept the first result
        rad_rat = pr_rs / samp.get_radius(o_dens)

        # Make a copy of the currently set radius values from the sample - these will then be modified with the
        #  new predicted values if the particular cluster's radius isn't already considered 'accepted' - i.e. it
        #  reached the required convergence in a previous iteration
        new_rads = samp.get_radius(o_dens).copy()
        # The clusters which DON'T have previously accepted radii have their radii updated from those predicted from
        #  temperature
        new_rads[~acc_rad] = pr_rs[~acc_rad]

        # Then that procRess is repeated for the radius errors, which are not currently stored by the GalaxyClusters
        new_rad_errs = cur_rad_errs.copy()
        new_rad_errs[~acc_rad] = pr_r_errs[~acc_rad]
        # Yes I know...
        cur_rad_errs = new_rad_errs

        # Use the new radius value inferred from the temperature + scaling relation and add it to the ClusterSample (or
        #  just re-adding the same value as is already here if that radius has converged and been accepted).
        if o_dens == "r500":
            samp.r500 = new_rads
        elif o_dens == "r2500":
            samp.r2500 = new_rads
        elif o_dens == "r200":
            samp.r200 = new_rads
        else:
            raise XGADeveloperError(
                "XGA-LTR implicitly only supports r500, r2500, r200 overdensities right "
                "now - please contact the developer if you need other overdensities."
            )

        # If there have been enough iterations, then we need to start checking whether any of the radii have
        #  converged to within the user-specified fraction. If they have then we accept them and those radii won't
        #  be changed the next time around.
        if iter_num >= min_iter:
            acc_rad = ((rad_rat > (1 - convergence_frac)) & (rad_rat < (1 + convergence_frac))) | acc_rad
        # This dictionary is used to store the various radius steps that are made for each source
        rad_hist = {
            n: vals + [samp[n].get_radius(o_dens, "kpc").value] if n in samp.names else vals
            for n, vals in rad_hist.items()
        }

        # Got to increment the counter otherwise the while loop may go on and on forever :O
        iter_num += 1

    # Throw a warning if the maximum number of iterations being reached was the reason the loop exited
    if iter_num == max_iter:
        warn(
            "The radius measurement process reached the maximum number of iterations; as such one or more clusters "
            "may have unconverged radii.",
            stacklevel=2,
        )

    # This is probably unnecessary, but rather than rely on ordering staying the same, I am making a lookup
    #  dictionary for the start temperatures IF the pipeline was operating in frozen-temperature mode
    if freeze_temp:
        start_temp_lookup = {sn: [start_temp[sn_ind], start_temp_errs[sn_ind]] for sn_ind, sn in enumerate(samp.names)}

    # At this point we've exited the loop - the final radii have been decided on. However, we cannot guarantee that
    #  the final radii have had spectra generated/fit for them, so we run single_temp_apec again one last time
    # First of all, we run the core-included temperature and luminosity measurements
    single_temp_apec(
        samp,
        samp.get_radius(o_dens),
        lum_en=lum_en,
        freeze_nh=freeze_nh,
        freeze_met=freeze_met,
        lo_en=lo_en,
        hi_en=hi_en,
        group_spec=group_spec,
        min_counts=min_counts,
        min_sn=min_sn,
        over_sample=over_sample,
        one_rmf=False,
        num_cores=num_cores,
        start_temp=start_temp,
        freeze_temp=freeze_temp,
        stacked_spectra=stacked_spectra,
        timeout=timeout,
    )
    # And then we do the same for final core-excised measurements
    single_temp_apec(
        samp,
        samp.get_radius(o_dens),
        samp.get_radius(o_dens) * core_rad_frac,
        lum_en=lum_en,
        freeze_nh=freeze_nh,
        freeze_met=freeze_met,
        lo_en=lo_en,
        hi_en=hi_en,
        group_spec=group_spec,
        min_counts=min_counts,
        min_sn=min_sn,
        over_sample=over_sample,
        one_rmf=False,
        num_cores=num_cores,
        start_temp=start_temp,
        freeze_temp=freeze_temp,
        stacked_spectra=stacked_spectra,
        timeout=timeout,
    )

    # Now to assemble the final sample information dataframe - note that the sample does have methods for the bulk
    #  retrieval of temperature and luminosity values, but they aren't so useful here because I know that some of the
    #  original entries in sample_data might have been deleted from the sample object itself
    # Separate df_row_ind variable to make Mypy happy, as it doesn't like int row_ind being reassigned with Hashable
    for df_row_ind, row in loaded_samp_data.iterrows():
        # We're iterating through the rows of the sample information passed in, because we want there to be an
        #  entry even if the LT pipeline didn't succeed. As such we have to check if the current row's cluster
        #  is actually still a part of the sample
        if row["name"] in samp.names:
            if cur_rad_errs is None:
                raise XGADeveloperError("cur_rad_errs must not be None after pipeline iterations.")
            # Grab the relevant source out of the ClusterSample object
            rel_src = samp[row["name"]]
            rel_rad = rel_src.get_radius(o_dens, "kpc")
            rel_rad_err = cur_rad_errs[np.where(samp.names == rel_src.name)[0]]
            if isinstance(rel_rad_err, np.ndarray):
                rel_rad_err = rel_rad_err[0]

            # These will eventually be to store the read-out temperature and luminosity values, and their corresponding
            #  column names for the dataframe. Firstly though, we make sure that the measured radius is present in the
            #  data, as well as including the nH value used (a pet hate of mine when that isn't in a paper table).
            vals = [rel_src.nH.value, rel_rad.value, rel_rad_err.value]
            #  Column names are all plain strings; the explicit type keeps pandas-stubs happy below
            cols: list[str] = ["nH", o_dens, o_dens + "+-"]

            # If the user let XGA determine a peak coordinate for the cluster, we will need to add it to the results
            #  as all the spectra for the cluster were generated with that as the central point
            if use_peak:
                vals += [*rel_src.peak.value]
                cols += ["peak_ra", "peak_dec"]

            # We have to use try-excepts here, because even at this stage it is possible that we have a failed
            #  spectral fit to contend with - if there are no successful fits then the entry for the current
            #  cluster will be NaN
            try:
                # If the pipeline was operating in its normal mode, where the temperature was allowed to vary during
                #  the spectral fits, then there will be a temperature to read out from the galaxy cluster
                if not freeze_temp:
                    # The temperature measured within the overdensity radius, with its - and + uncertainties are
                    #  read out
                    vals += list(
                        rel_src.get_temperature(
                            rel_rad,
                            telescope=telescope,
                            group_spec=group_spec,
                            min_counts=min_counts,
                            min_sn=min_sn,
                            over_sample=over_sample,
                            stacked_spectra=stacked_spectra,
                            fit_conf={
                                "lum_en": lum_en,
                                "freeze_nh": freeze_nh,
                                "freeze_met": freeze_met,
                                "start_temp": start_temp,
                            },
                        ).value
                    )
                    # We add columns with informative names
                    cols += ["Tx" + o_dens[1:] + p_fix for p_fix in ["", "-", "+"]]

                # If operating in frozen-temperature mode however, we can't extract a temperature from the XGA
                #  sources - instead we use the look-up dictionary for the final temperatures arrived at by feeding
                #  the luminosity into a temperature-luminosity relation.
                else:
                    # Will make a distinction in the column name for temperatures arrived at by this route
                    vals += [start_temp_lookup[rel_src.name][0].value, start_temp_lookup[rel_src.name][1].value]
                    cols += ["froz_Tx" + o_dens[1:], "froz_Tx" + o_dens[1:] + "+-"]

                # Cycle through every available luminosity, this will return all luminosities in all energy bands
                #  requested by the user with lum_en
                for lum_name, lum in rel_src.get_luminosities(
                    rel_rad,
                    telescope=telescope,
                    group_spec=group_spec,
                    min_counts=min_counts,
                    min_sn=min_sn,
                    over_sample=over_sample,
                    stacked_spectra=stacked_spectra,
                    fit_conf={
                        "lum_en": lum_en,
                        "freeze_nh": freeze_nh,
                        "freeze_met": freeze_met,
                        "start_temp": start_temp,
                        "freeze_temp": freeze_temp,
                    },
                ).items():
                    # The luminosity and its uncertainties gets added to the values list
                    vals += list(lum.value)
                    # Then the column names get added
                    cols += ["Lx" + o_dens[1:] + lum_name.split("bound")[-1] + p_fix for p_fix in ["", "-", "+"]]

                # If we note that the metallicity and/or nH were left free to vary, we had better save those values
                #  as well!
                if not freeze_met:
                    met = rel_src.get_results(
                        rel_rad,
                        telescope=telescope,
                        par="Abundanc",
                        group_spec=group_spec,
                        min_counts=min_counts,
                        min_sn=min_sn,
                        over_sample=over_sample,
                        fit_conf={
                            "lum_en": lum_en,
                            "freeze_nh": freeze_nh,
                            "freeze_met": freeze_met,
                            "start_temp": start_temp,
                            "freeze_temp": freeze_temp,
                        },
                    )
                    vals += list(met)
                    cols += ["Zmet" + o_dens[1:] + p_fix for p_fix in ["", "-", "+"]]

                if not freeze_nh:
                    nh = rel_src.get_results(
                        rel_rad,
                        telescope=telescope,
                        par="nH",
                        group_spec=group_spec,
                        min_counts=min_counts,
                        min_sn=min_sn,
                        over_sample=over_sample,
                        fit_conf={
                            "lum_en": lum_en,
                            "freeze_nh": freeze_nh,
                            "freeze_met": freeze_met,
                            "start_temp": start_temp,
                            "freeze_temp": freeze_temp,
                        },
                    )
                    vals += list(nh)
                    cols += ["fit_nH" + o_dens[1:] + p_fix for p_fix in ["", "-", "+"]]

            except ModelNotAssociatedError:
                pass

            # Now we repeat the above process, but for core excised measurements
            try:
                # We can only extract core-excised temperatures when the pipeline is running in normal mode, not
                #  frozen-temperature mode, as that would require a different, core-excised, temperature-luminosity
                #  relation to be passed.
                if not freeze_temp:
                    # Adding temperature value and uncertainties
                    vals += list(
                        rel_src.get_temperature(
                            rel_rad,
                            telescope=telescope,
                            inner_radius=core_rad_frac * rel_rad,
                            group_spec=group_spec,
                            min_counts=min_counts,
                            min_sn=min_sn,
                            over_sample=over_sample,
                            stacked_spectra=stacked_spectra,
                            fit_conf={
                                "lum_en": lum_en,
                                "freeze_nh": freeze_nh,
                                "freeze_met": freeze_met,
                                "start_temp": start_temp,
                            },
                        ).value
                    )
                    # Corresponding column names (with ce now included to indicate core-excised).
                    cols += ["Tx" + o_dens[1:] + "ce" + p_fix for p_fix in ["", "-", "+"]]

                # The same process again for core-excised luminosities
                lce_res = rel_src.get_luminosities(
                    rel_rad,
                    telescope=telescope,
                    inner_radius=core_rad_frac * rel_rad,
                    group_spec=group_spec,
                    min_counts=min_counts,
                    min_sn=min_sn,
                    over_sample=over_sample,
                    stacked_spectra=stacked_spectra,
                    fit_conf={
                        "lum_en": lum_en,
                        "freeze_nh": freeze_nh,
                        "freeze_met": freeze_met,
                        "start_temp": start_temp,
                        "freeze_temp": freeze_temp,
                    },
                )
                for lum_name, lum in lce_res.items():
                    vals += list(lum.value)
                    cols += ["Lx" + o_dens[1:] + "ce" + lum_name.split("bound")[-1] + p_fix for p_fix in ["", "-", "+"]]

                # If we note that the metallicity and/or nH were left free to vary, we had better save those values
                #  as well!
                if not freeze_met:
                    metce = rel_src.get_results(
                        rel_rad,
                        telescope=telescope,
                        inner_radius=core_rad_frac * rel_rad,
                        par="Abundanc",
                        group_spec=group_spec,
                        min_counts=min_counts,
                        min_sn=min_sn,
                        over_sample=over_sample,
                        stacked_spectra=stacked_spectra,
                        fit_conf={
                            "lum_en": lum_en,
                            "freeze_nh": freeze_nh,
                            "freeze_met": freeze_met,
                            "start_temp": start_temp,
                            "freeze_temp": freeze_temp,
                        },
                    )
                    vals += list(metce)
                    cols += ["Zmet" + o_dens[1:] + "ce" + p_fix for p_fix in ["", "-", "+"]]

                if not freeze_nh:
                    nhce = rel_src.get_results(
                        rel_rad,
                        telescope=telescope,
                        inner_radius=core_rad_frac * rel_rad,
                        par="nH",
                        group_spec=group_spec,
                        min_counts=min_counts,
                        min_sn=min_sn,
                        over_sample=over_sample,
                        stacked_spectra=stacked_spectra,
                        fit_conf={
                            "lum_en": lum_en,
                            "freeze_nh": freeze_nh,
                            "freeze_met": freeze_met,
                            "start_temp": start_temp,
                            "freeze_temp": freeze_temp,
                        },
                    )
                    vals += list(nhce)
                    cols += ["fit_nH" + o_dens[1:] + "ce" + p_fix for p_fix in ["", "-", "+"]]

            except ModelNotAssociatedError:
                pass

            # We know that at least the radius will always be there to be added to the dataframe, so we add the
            #  information in vals and cols
            #  pandas-stubs only accepts a tuple of column labels for the .loc column selector, not a list;
            #  pandas itself treats both identically for assignment
            loaded_samp_data.loc[df_row_ind, tuple(cols)] = np.array(vals)

    # If the user wants to save the resulting dataframe to disk then we do so
    if save_samp_results_path is not None:
        loaded_samp_data.to_csv(save_samp_results_path, index=False)

    # Finally, we put together the radius history throughout the iteration-convergence process
    radius_hist_df = pd.DataFrame.from_dict(rad_hist, orient="index")

    # There is already an array detailing whether particular radii have been 'accepted' (i.e. converged) or not, but
    #  it only contains entries for those clusters which are still loaded in the ClusterSample - in the next part
    #  of this pipeline I assemble a radius history dataframe (for all clusters that were initially in the
    #  ClusterSample), and want the final column to declare if they converged or not.
    rad_hist_acc_rad = []
    for _row_ind, row in loaded_samp_data.iterrows():
        if row["name"] in samp.names:
            # Did this radius converge?
            converged = acc_rad[np.argwhere(samp.names == row["name"])[0][0]]
        else:
            converged = False
        rad_hist_acc_rad.append(converged)

    # We add the final column which just tells the user whether the radius was converged or not
    radius_hist_df["converged"] = rad_hist_acc_rad

    # And if the user wants this saved as well they can
    if save_rad_history_path is not None:
        # This one I keep indexing set to True, because the names of the clusters are acting as the index for
        #  this dataframe
        radius_hist_df.to_csv(save_rad_history_path, index=True, index_label="name")

    return samp, loaded_samp_data, radius_hist_df
