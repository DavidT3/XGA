#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/13/26, 8:56 AM. Copyright (c) The Contributors.
"""Functions for fitting XSPEC spectral models to sets of annular spectra to measure radial profiles."""

from inspect import Parameter, signature
from random import randint
from typing import Any

import astropy.units as u
from astropy.units import Quantity

from ... import NUM_CORES
from ...exceptions import FitConfNotAssociatedError, ModelNotAssociatedError, XGADeveloperError
from ...products import Spectrum
from ...samples.base import BaseSample
from ...sources import BaseSource
from ..fitconfgen import FIT_FUNC_ARGS, _gen_fit_conf
from ..run import xspec_call
from ._common import _check_inputs, _pregen_annular_spectra, _write_xspec_script


@xspec_call
def single_temp_apec_profile(
    sources: BaseSource | BaseSample | list[BaseSource],
    radii: Quantity | list[Quantity] | dict[str, Quantity] | dict[str, list[Quantity]],
    start_temp: Quantity = Quantity(3.0, "keV"),
    start_met: float | Quantity = 0.3,
    lum_en: Quantity = Quantity([[0.5, 2.0], [0.01, 100.0]], "keV"),
    freeze_nh: bool = True,
    freeze_met: bool = True,
    lo_en: Quantity = Quantity(0.3, "keV"),
    hi_en: Quantity = Quantity(7.9, "keV"),
    par_fit_stat: float = 1.0,
    lum_conf: float = 68.0,
    abund_table: str = "angr",
    fit_method: str = "leven",
    group_spec: bool = True,
    min_counts: int = 5,
    min_sn: int | float | None = None,
    over_sample: float | None = None,
    one_rmf: bool = True,
    num_cores: int = NUM_CORES,
    spectrum_checking: bool = True,
    timeout: Quantity = Quantity(1, "hr"),
    use_cross_arf: bool = False,
    first_fit_start_pars: bool = True,
    detmap_bin: int = 200,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
) -> BaseSource | BaseSample | list[BaseSource]:
    """
    A function that allows for the fitting of sets of annular spectra (generated from objects such as galaxy
    clusters) with an absorbed plasma emission model (tbabs*apec). This function fits the annuli completely
    independently of one another.

    If the spectrum checking step of the XSPEC fit is enabled (using the boolean flag spectrum_checking), then
    each individual spectrum available for a given source will be fitted, and if the measured temperature is less
    than or equal to 0.01keV, or greater than 20keV, or the temperature uncertainty is greater than 15keV, then
    that spectrum will be rejected and not included in the final fit. Spectrum checking also involves rejecting any
    spectra with fewer than 10 noticed channels.

    :param BaseSource/BaseSample sources: A single source object, or a sample of sources.
    :param List[Quantity]/Quantity radii: A list of non-scalar quantities containing the boundary radii of the
        annuli for the sources. A single quantity containing at least three radii may be passed if one source
        is being analysed, but for multiple sources there should be a quantity (with at least three radii), PER
        source.
    :param Quantity start_temp: The initial temperature for the fit.
    :param float start_met: The initial metallicity for the fit (in ZSun).
    :param Quantity lum_en: Energy bands in which to measure luminosity.
    :param bool freeze_nh: Whether the hydrogen column density should be frozen.
    :param bool freeze_met: Whether the metallicity parameter in the fit should be frozen.
    :param Quantity lo_en: The lower energy limit for the data to be fitted.
    :param Quantity hi_en: The upper energy limit for the data to be fitted.
    :param float par_fit_stat: The delta fit statistic for the XSPEC 'error' command, default is 1.0 which should be
        equivalent to 1σ errors if I've understood (https://heasarc.gsfc.nasa.gov/xanadu/xspec/manual/XSerror.html)
        correctly.
    :param float lum_conf: The confidence level for XSPEC luminosity measurements.
    :param str abund_table: The abundance table to use for the fit.
    :param str fit_method: The XSPEC fit method to use.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal-to-noise in each channel.
        To disable minimum signal-to-noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
        ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
        slightly on position on the detector.
    :param int num_cores: The number of cores to use (if running locally), default is set to 90% of available.
    :param bool spectrum_checking: Should the spectrum checking step of the XSPEC fit (where each spectrum is fit
        individually and tested to see whether it will contribute to the simultaneous fit) be activated?
    :param Quantity timeout: The amount of time each individual fit is allowed to run for, the default is one hour.
        Please note that this is not a timeout for the entire fitting process, but a timeout to individual source
        fits.
    :param bool use_cross_arf: Should the annular spectrum fit be run using cross-arfs to attempt to account for
        cross-contamination of different annuli.
    :param bool first_fit_start_pars: Should a 'standard' fit (without cross-arfs) be run first in order to get
        first fit starting values for the model parameters. Default is True - if any of the starting annular fits fail
        then the default starting values will be used for those annuli.
    :param int detmap_bin: The spatial binning applied to event lists to create the detector maps used in the
        calculations of cross-arf effective areas. The default is 200, smaller values will increase the resolution
        but will cause dramatically slower calculations.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :param str/List[str] telescope: Telescope(s) to perform the XSPEC operations for. Default is None, in which
        case the XSPEC fit will be performed individually for all telescopes associated with a source.
    """
    if not isinstance(start_met, Quantity):
        start_met = Quantity(start_met)

    # In this case the user has specified that they want the fitted parameter values of a non-cross-arf annular
    #  spectrum fit to be the start values for the cross-arf-ENABLED fit we're about to do. So we will recursively
    #  call this function and fix the fit config information.
    if use_cross_arf and first_fit_start_pars:
        # Forward the spectral selection options so the preliminary non-cross-ARF fit uses the same spectra and
        #  telescopes as the requested cross-ARF fit. Was tracked in issue #1667.
        single_temp_apec_profile(
            sources,
            radii,
            start_temp,
            start_met,
            lum_en,
            freeze_nh,
            freeze_met,
            lo_en,
            hi_en,
            par_fit_stat,
            lum_conf,
            abund_table,
            fit_method,
            group_spec,
            min_counts,
            min_sn,
            over_sample,
            one_rmf,
            num_cores,
            spectrum_checking,
            timeout,
            False,
            first_fit_start_pars,
            detmap_bin,
            stacked_spectra,
            telescope,
        )
        # We can recreate the fit_conf key that will have been assigned to the preceding non-cross-arf fit here, which
        #  will make it rather easier to retrieve the fit results we need to use as starting values later on
        rel_args = FIT_FUNC_ARGS["single_temp_apec_profile"]
        cur_locals = locals()
        in_fit_conf = {kn: cur_locals[kn] for kn in rel_args if rel_args[kn]}
        in_fit_conf["use_cross_arf"] = False
        prefit_fit_conf = _gen_fit_conf(in_fit_conf)

    # This makes sure that the annular spectra we need to exist for the requested fit to be performed, have
    #  been generated
    sources, radii, telescope = _pregen_annular_spectra(
        sources,
        radii,
        group_spec,
        min_counts,
        min_sn,
        over_sample,
        one_rmf,
        num_cores,
        gen_cross_arf=use_cross_arf,
        cross_arf_detmap_bin=detmap_bin,
        stacked_spectra=stacked_spectra,
        telescope=telescope,
    )

    sources = _check_inputs(sources, lum_en, lo_en, hi_en, fit_method, abund_table, timeout)

    # TODO MAKE SURE THIS LOGIC IS ROBUST - I FEEL LIKE THE INPUT ISN'T BEING CHECKED
    # Want to make sure that the radii are a list of sets of annular bounds (even if that list only has one set
    #  because there is only one source, or multiple sources with one set of annular bounds).
    if all(isinstance(val, Quantity) for val in radii.values()):
        for key in radii:
            quan = radii[key]
            radii[key] = [quan]

    for key in radii:
        # If there are multiple sources, but only one set of radii, we add more entries to the
        # radii list to make that easier to deal with for the rest of the function
        if len(sources) != 1 and len(radii[key]) == 1:
            radii[key] *= len(sources)

    # Unfortunately, a very great deal of this function is going to be copied from the original single_temp_apec
    model = "constant*tbabs*apec"
    par_names = "{factor nH kT Abundanc Redshift norm}"
    lum_low_lims = "{" + " ".join(lum_en[:, 0].to("keV").value.astype(str)) + "}"
    lum_upp_lims = "{" + " ".join(lum_en[:, 1].to("keV").value.astype(str)) + "}"

    # Here we generate the fit configuration storage key from those arguments to this function that control the fit
    #  and how it behaves
    rel_args = FIT_FUNC_ARGS["single_temp_apec_profile"]
    sig = signature(single_temp_apec_profile)
    cur_args = {k: v.default for k, v in sig.parameters.items() if v.default is not Parameter.empty}

    # This is purely for developers, as a check to make sure that the FIT_FUNC_ARGS dictionary is updated if the
    #  signature of this function is altered.
    if set(list(rel_args.keys())) != set(list(cur_args.keys())):
        problem_pars = set(list(cur_args.keys())) - set(list(rel_args.keys()))
        raise XGADeveloperError(
            f"Current keyword arguments of this function and FIT_FUNC_ARGS entry do not "
            f"match - unmatched arguments are {', '.join(problem_pars)}."
        )

    # We generate the fit configuration key - in this case there are no relevant variables that can have different
    #  values for different sources, so we don't need to put this in the loop. Still, we will pass back  a list of
    #  fit configuration keys because the xspec call decorator will expect a list with one entry per source that
    #  is having a fit run
    cur_locals = locals()
    in_fit_conf = {kn: cur_locals[kn] for kn in rel_args if rel_args[kn]}
    fit_conf = _gen_fit_conf(in_fit_conf)

    script_paths = []
    outfile_paths = []
    src_inds = []
    fit_confs = []
    inv_ents = []
    if isinstance(sources, BaseSource):
        sources = [sources]

    og_start_temp = start_temp.copy()
    og_start_met = start_met.copy()

    deg_rad: dict[str, dict[str, Any]] = {}
    for src_ind, source in enumerate(sources):
        deg_rad[repr(source)] = {}
        # We do not do simultaneous fits with spectra from different telescopes, they are all fit separately - at
        #  least in this current setup
        for tel in source.telescopes:
            if tel not in telescope:
                continue

            # Resetting the start values of temperature and metallicity as they can get overwritten in the cross-arf
            #  setup, and it is important each source starts from the same values to act as defaults
            start_temp = og_start_temp.copy()
            start_met = og_start_met.copy()

            # TODO This is unsustainable, but hopefully every telescope will soon (ish) have a stacking method
            # if stacked_spectra and tel == 'erosita':
            #     search_inst = 'combined'
            # else:
            #     search_inst = None

            # Gets the set of radii for this particular source into a variable
            cur_radii = radii[tel][src_ind]

            # TODO RETURN TO THIS, SEE ISSUE #1513
            # This will fetch the annular_spec, get_annular_spectra will throw an error if no matches
            #  are found, though as we have run spectrum_set that shouldn't happen
            ann_spec = source.get_annular_spectra(cur_radii, group_spec, min_counts, min_sn, over_sample, telescope=tel)

            deg_rad[repr(source)][tel] = ann_spec.radii

            # If source.get_annular_spectra returns a list, it means that multiple matches have been found
            if isinstance(ann_spec, list):
                # This shouldn't ever go off I don't think
                raise ValueError("Multiple annular spectra set matches have been found.")

            # We are going to generate a random identifier for this set of fits, which will be used as part of the
            #  filename for the results files generated from the XSPEC run. We're doing this outside of the
            #  _write_xspec_script function because we will append annulus identifers to the end of the identifiers,
            #  so we can both easily identify the annulus fits which belong together and still have unique results
            #  files for each annulus
            rand_ident = randint(0, int(1e8))

            # ----------------------- NON-CROSS-ARF SETUP -----------------------
            if not use_cross_arf:
                # Track whether every annulus in this AnnularSpectra already has fit results loaded for this model
                #  and fit configuration
                existing_ann_fits = True

                # We step through the annuli and make fitting scripts for them all independently
                for ann_id in range(ann_spec.num_annuli):
                    # We fetch the spectrum objects for this particular annulus
                    spec_objs = ann_spec.get_spectra(ann_id)
                    if isinstance(spec_objs, Spectrum):
                        spec_objs = [spec_objs]

                    # Turn spectra paths into TCL style list for substitution into template
                    specs = "{" + " ".join([spec.path for spec in spec_objs]) + "}"
                    # For this model, we have to know the redshift of the source.
                    if source.redshift is None:
                        raise ValueError("You cannot supply a source without a redshift to this model.")

                    # Whatever start temperature is passed gets converted to keV, this will be put in the template
                    t = start_temp.to("keV", equivalencies=u.temperature_energy()).value
                    # Another TCL list, this time of the parameter start values for this model.
                    par_values = "{{{} {} {} {} {} {}}}".format(
                        1.0, source.nH.to("10^22 cm^-2").value, t, start_met, source.redshift, 1.0
                    )

                    # Set up the TCL list that defines which parameters are frozen, dependant on user input
                    if freeze_nh and freeze_met:
                        freezing = "{F T F T T F}"
                    elif not freeze_nh and freeze_met:
                        freezing = "{F F F T T F}"
                    elif freeze_nh and not freeze_met:
                        freezing = "{F T F F T F}"
                    elif not freeze_nh and not freeze_met:
                        freezing = "{F F F F T F}"

                    # Set up the TCL list that defines which parameters are linked across different spectra
                    linking = "{F T T T T T}"

                    # If the user wants the spectrum cleaning step to be run, then we have to set up some acceptable
                    #  limits. For this function they will be hardcoded, for simplicities’ sake, and we're only going to
                    #  check the temperature, as it's the main thing we're fitting for with constant*tbabs*apec
                    if spectrum_checking:
                        check_list = "{kT}"
                        check_lo_lims = "{0.01}"
                        check_hi_lims = "{20}"
                        check_err_lims = "{15}"
                    else:
                        check_list = "{}"
                        check_lo_lims = "{}"
                        check_hi_lims = "{}"
                        check_err_lims = "{}"

                    # This sets the list of parameter IDs which should be zeroed at the end to calculate unabsorbed
                    #  luminosities. I am only specifying parameter 2 here (though there will likely be multiple models
                    #  because there are likely multiple spectra) because I know that nH of tbabs is linked in this
                    #  setup, so zeroing one will zero them all.
                    nh_to_zero = "{2}"

                    file_prefix = (
                        spec_objs[0].storage_key + f"_ident{spec_objs[0].set_ident}_" + str(spec_objs[0].annulus_ident)
                    )

                    try:
                        ann_spec.get_results(ann_id, model, "kT", fit_conf)
                    except (ModelNotAssociatedError, FitConfNotAssociatedError):
                        existing_ann_fits = False

                        # Lazily verify that each annulus spectrum's FITS header contains valid relative paths to
                        #  its RMF, ARF, and background spectrum before queuing the XSPEC script
                        for spec in spec_objs:
                            spec.check_spec_headers()

                        out_file, script_file, inv_ent = _write_xspec_script(
                            source,
                            file_prefix,
                            model,
                            abund_table,
                            fit_method,
                            specs,
                            lo_en,
                            hi_en,
                            par_names,
                            par_values,
                            linking,
                            freezing,
                            par_fit_stat,
                            lum_low_lims,
                            lum_upp_lims,
                            lum_conf,
                            source.redshift,
                            spectrum_checking,
                            check_list,
                            check_lo_lims,
                            check_hi_lims,
                            check_err_lims,
                            True,
                            tel,
                            fit_conf,
                            nh_to_zero,
                            str(rand_ident) + "_annid" + str(ann_id),
                        )

                        script_paths.append(script_file)
                        outfile_paths.append(out_file)
                        src_inds.append(src_ind)
                        fit_confs.append(fit_conf)
                        inv_ents.append(inv_ent)

                #  If every annulus already has results for this model and fit configuration, no XSPEC scripts are
                #  queued and @xspec_call skips its usual post-fit processing. Generate and attach the corresponding
                #  1D profiles here so loading pre-existing fits does not leave the source without profiles. Metallicity
                #  is included when that parameter is present in the stored results.
                if existing_ann_fits:
                    temp_prof = ann_spec.generate_profile(model, "kT", "keV", fit_conf=fit_conf)
                    source.update_products(temp_prof)

                    norm_prof = ann_spec.generate_profile(model, "norm", "cm^-5", fit_conf=fit_conf)
                    source.update_products(norm_prof)

                    if "Abundanc" in ann_spec.get_results(0, model, fit_conf=fit_conf):
                        met_prof = ann_spec.generate_profile(model, "Abundanc", "", fit_conf=fit_conf)
                        source.update_products(met_prof)

            # ----------------------- CROSS-ARF SETUP -----------------------
            elif use_cross_arf:
                # TODO FORMALIZE THIS SOMEHOW - SEE ISSUE #1514
                # Only XMM currently supports cross-arf generation and assignment to AnnularSpectra
                if tel not in ["xmm"]:
                    continue

                ca_start_temp = []
                ca_start_met = []
                ca_start_norm = []
                for ann_id in ann_spec.annulus_ids:
                    # Here we retrieve the results of the previous fit that was run without cross-arf, to use as
                    #  starting parameters for the cross-arf fits. If we can't get a result for a particular annulus
                    #  then we're going to set the start parameter value to the default
                    if first_fit_start_pars:
                        try:
                            # We retrieve all the results from the previous fit to the current annulus
                            cur_res = ann_spec.get_results(ann_id, "constant*tbabs*apec", fit_conf=prefit_fit_conf)
                            # Now we start reading them out, note that we're checking to see if the user is running this
                            #  with metallicity free before we try to read out a measured metallicity value
                            ca_start_temp.append(cur_res["kT"][0])
                            ca_start_norm.append(cur_res["norm"][0])
                            if not freeze_met:
                                ca_start_met.append(cur_res["Abundanc"][0])
                            else:
                                ca_start_met.append(start_met)
                        except ModelNotAssociatedError:
                            ca_start_temp.append(start_temp)
                            ca_start_norm.append(Quantity(1, "cm^-5"))
                            ca_start_met.append(start_met)
                    else:
                        # If the user doesn't want to use pre-fit parameter results then we revert to the default
                        #  values. The default temperature and metallicity values can be set by the user, but default
                        #  normalisation will currently always be one
                        ca_start_temp.append(start_temp)
                        ca_start_norm.append(Quantity(1, "cm^-5"))
                        ca_start_met.append(start_met)

                # We assign them to the 'start_temp' and 'start_met' variables now because the fit_conf generator will
                #  look at those particular variable names when creating the fit configuration storage key
                start_temp = Quantity(ca_start_temp)
                start_norm = Quantity(ca_start_norm)
                ca_start_met_quant = Quantity(ca_start_met)
                start_met = ca_start_met_quant

                # The start constants will always be one
                start_con = [1] * len(ann_spec.annulus_ids)
                # The nH and redshift values are known quantities that can just be set from information in the source.
                #  The nH can be allowed to vary though
                start_nh = [source.nH.to("10^22 cm^-2").value] * (len(ann_spec.annulus_ids))
                start_z = [source.redshift] * (len(ann_spec.annulus_ids))

                # This creates the string which is formatted into the XSPEC script template that is a list of lists of
                #  start values for the different annuli
                par_values = "{{{c} {nh} {t} {a} {z} {n}}}".format(
                    c="{" + " ".join([str(c) for c in start_con]) + "}",
                    nh="{" + " ".join([str(nh) for nh in start_nh]) + "}",
                    t="{" + " ".join([str(t) for t in start_temp.value]) + "}",
                    a="{" + " ".join([str(a) for a in ca_start_met_quant.value]) + "}",
                    z="{" + " ".join([str(z) for z in start_z]) + "}",
                    n="{" + " ".join([str(n) for n in start_norm.value]) + "}",
                )

                # This helps us run through the different ObsID-instrument combinations that are present in the
                #  annular spectrum we're dealing with
                oi_combos = [(o_id, inst) for o_id, insts in ann_spec.instruments.items() for inst in insts]

                # These lists will store the strings representing tcl lists of annular spectra paths, list of lists of
                #  paths to cross-arf paths for those annular spectra, and the RMF files those cross-arfs were
                #  generated with
                ann_spec_paths = []
                cross_arf_paths = []
                cross_arf_rmf_paths = []
                # Assembling spectrum list strings for the annuli, as well as cross-arf paths, and paths to the rmfs
                #  they were generated with
                for ann_id in ann_spec.annulus_ids:
                    # We can just fetch the annular spectra paths from the annular spectrum object we fetched earlier,
                    #  for the current source annulus defined by ann_id
                    ann_spec_paths.append(
                        "{" + " ".join([ann_spec.get_spectra(ann_id, oi[0], oi[1]).path for oi in oi_combos]) + "}"
                    )
                    # Same deal with the RMFs
                    cross_arf_rmf_paths.append(
                        "{" + " ".join([ann_spec.get_spectra(ann_id, oi[0], oi[1]).rmf for oi in oi_combos]) + "}"
                    )
                    # As each source annulus has a list of cross-arfs associated with it, we need another for loop
                    #  here to go through them - this list will store lists of cross-arfs for each ObsID-instrument
                    #  combo, as they have to be generated separately for each instrument of each observation
                    cur_ann_cross_arfs = []
                    for oi in oi_combos:
                        rel_c_arfs = ann_spec.get_cross_arf_paths(oi[0], oi[1], ann_id)
                        # This is massive overkill, as this will be setup by XGA I can almost guarantee that the keys
                        #  will be integer cross-annulus identifiers, and they will be in the right order.
                        cross_ids = [en for en in list(rel_c_arfs.keys())]
                        cross_ids.sort()
                        cur_ann_cross_arfs.append("{" + " ".join([rel_c_arfs[c_id] for c_id in cross_ids]) + "}")

                    # Creates the list of lists of cross-arfs for the current source annulus
                    cross_arf_paths.append("{" + " ".join(cur_ann_cross_arfs) + "}")

                # Finally, the final strings for inserting into the XSPEC script template are constructed - using
                #  new variable names to make Mypy happy, as it doesn't like list[str] variables being reassigned
                #  with str
                ann_spec_paths_str = "{" + " ".join(ann_spec_paths) + "}"
                cross_arf_rmf_paths_str = "{" + " ".join(cross_arf_rmf_paths) + "}"
                cross_arf_paths_str = "{" + " ".join(cross_arf_paths) + "}"

                # Set up the TCL list that defines which parameters are frozen, dependent on user input
                freezing = "{{F {n} F {ab} T F}}".format(n="T" if freeze_nh else "F", ab="T" if freeze_met else "F")

                # Set up the TCL list that defines which parameters are linked across different spectra
                linking = "{F T T T T T}"

                # If the user wants the spectrum cleaning step to be run, then we have to setup some acceptable
                #  limits. For this function they will be hardcoded, for simplicities' sake, and we're only going to
                #  check the temperature, as it's the main thing we're fitting for with constant*tbabs*apec
                if spectrum_checking:
                    check_list = "{kT}"
                    check_lo_lims = "{0.01}"
                    check_hi_lims = "{20}"
                    check_err_lims = "{15}"
                else:
                    check_list = "{}"
                    check_lo_lims = "{}"
                    check_hi_lims = "{}"
                    check_err_lims = "{}"

                # This sets the list of parameter IDs which should be zeroed at the end to calculate unabsorbed
                #  luminosities. I am only specifying parameter 2 here (though there will likely be multiple models
                #  because there are likely multiple spectra) because I know that nH of tbabs is linked in this
                #  setup, so zeroing one will zero them all.
                nh_to_zero = "{2}"

                file_prefix = ann_spec.storage_key + f"_ident{ann_spec.set_ident}_" + "all"

                try:
                    ann_spec.get_results(0, model, "kT", fit_conf)
                except (ModelNotAssociatedError, FitConfNotAssociatedError) as err:
                    if source.redshift is None:
                        raise ValueError(f"{source.name} has no redshift and cannot be fitted here.") from err

                    # Lazily verify that every component spectrum across all annuli has valid relative paths in its
                    #  FITS header before queuing the cross-ARF XSPEC script
                    for ann_id in ann_spec.annulus_ids:
                        for oi in oi_combos:
                            ann_spec.get_spectra(ann_id, oi[0], oi[1]).check_spec_headers()

                    out_file, script_file, inv_ent = _write_xspec_script(
                        source,
                        file_prefix,
                        model,
                        abund_table,
                        fit_method,
                        ann_spec_paths_str,
                        lo_en,
                        hi_en,
                        par_names,
                        par_values,
                        linking,
                        freezing,
                        par_fit_stat,
                        lum_low_lims,
                        lum_upp_lims,
                        lum_conf,
                        source.redshift,
                        spectrum_checking,
                        check_list,
                        check_lo_lims,
                        check_hi_lims,
                        check_err_lims,
                        True,
                        tel,
                        fit_conf,
                        nh_to_zero,
                        str(rand_ident),
                        cross_arf_paths_str,
                        cross_arf_rmf_paths_str,
                    )

                    script_paths.append(script_file)
                    outfile_paths.append(out_file)
                    src_inds.append(src_ind)
                    fit_confs.append(fit_conf)
                    inv_ents.append(inv_ent)
                else:
                    #  If the cross-ARF results are already loaded, no script is queued and @xspec_call skips
                    #  post-fit ingestion. Recreate the 1D profiles from those results so cached fits have the
                    #  same source products as freshly executed fits; include metallicity when it is available.
                    temp_prof = ann_spec.generate_profile(model, "kT", "keV", fit_conf=fit_conf)
                    source.update_products(temp_prof)

                    norm_prof = ann_spec.generate_profile(model, "norm", "cm^-5", fit_conf=fit_conf)
                    source.update_products(norm_prof)

                    if "Abundanc" in ann_spec.get_results(0, model, fit_conf=fit_conf):
                        met_prof = ann_spec.generate_profile(model, "Abundanc", "", fit_conf=fit_conf)
                        source.update_products(met_prof)

    run_type = "fit"
    return (  # type: ignore[return-value]
        script_paths,
        outfile_paths,
        num_cores,
        run_type,
        src_inds,
        deg_rad,
        timeout,
        model,
        fit_confs,
        inv_ents,
    )


# This allows us to make a link between the model that was fit to a profile and the XGA function
PROF_FIT_FUNC_MODEL_NAMES = {"constant*tbabs*apec": single_temp_apec_profile}
