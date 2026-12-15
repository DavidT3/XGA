#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/16/26, 12:58 PM. Copyright (c) The Contributors.
"""This submodule implements methods to build sets of spatially resolved temperature measurements (e.g. profiles)
for extended sources.
"""

from typing import cast
from warnings import warn

import numpy as np
from astropy.units import Quantity
from scipy.special import erfinv

from .. import ABUND_TABLES, NUM_CORES
from ..exceptions import NoProductAvailableError
from ..generate.sas import region_setup
from ..imagetools.misc import pix_deg_scale
from ..imagetools.profile import annular_mask
from ..products.profile import APECNormalisation1D, GasTemperature3D, ProjectedGasTemperature1D
from ..samples import ClusterSample
from ..sources import BaseSource, GalaxyCluster
from ..xspec.fit import single_temp_apec_profile
from ._common import _get_all_telescopes
from .deproj import shell_ann_vol_intersect

ALLOWED_ANN_METHODS = ["min_snr", "min_cnt"]


def _ann_bins_setup(
    source: BaseSource,
    outer_rad: Quantity,
    min_width: Quantity,
    lo_en: Quantity,
    hi_en: Quantity,
    telescope: str,
    obs_id: str | None = None,
    inst: str | None = None,
    psf_corr: bool = False,
    psf_model: str | None = "ELLBETA",
    psf_bins: int | None = 4,
    psf_algo: str | None = "rl",
    psf_iter: int | None = 15,
) -> tuple:
    """
    This method just sets up radii, masks, etc. for annular binning functions in this file. The operations in
    this function are shared by multiple other binning functions, hence they have been put in a function of their
    own to minimise duplication.

    :param BaseSource source: The source object to generate annuli for.
    :param Quantity outer_rad: The outermost radius of the source region we will generate annuli within.
    :param Quantity min_width: The minimum allowable width of the annuli. This can be set to try and avoid
        PSF effects.
    :param Quantity lo_en: The lower energy bound of the ratemap to use for the signal-to-noise calculations.
    :param Quantity hi_en: The upper energy limit of the ratemap to use for the signal-to-noise calculations.
    :param str telescope: The telescope whose data we are generating annuli for.
    :param str obs_id: An ObsID of a specific ratemap to use for the SNR calculations. Default is None, which
            means the combined ratemap will be used. Please note that inst must also be set to use this option.
    :param str inst: The instrument of a specific ratemap to use for the SNR calculations. Default is None, which
        means the combined ratemap will be used.
    :param bool psf_corr: Set whether you wish to use a PSF corrected ratemap or not.
    :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
    :return: The various variables that this function sets up.
    :rtype: Tuple
    """
    # Parsing the telescope, ObsID, and instrument options, to figure out the exact ratemap that we want to use
    # There are unfortunately two 'types' of combined ratemap for eROSITA (or there can be) - combined in the sense
    #  that all the TMs of an observation are added together for general analysis (even if the cluster is only on
    #  one sky-tile), or combined in the sense of all TMs across all observations are added together. The distinction
    #  is important to how they are stored and retrieved in XGA - that may change soon, see issue #1320
    # TODO May need change when issue #1320 is resolved
    if telescope in ["erosita", "erass"] and len(source.obs_ids[telescope]) > 1:
        # for erosita, no psf correction is available yet
        get_combined = True
        psf_corr = False
        psf_model = None
        psf_bins = None
        psf_algo = None
        psf_iter = None
    elif telescope in ["erosita", "erass"] and len(source.obs_ids[telescope]) == 1:
        # for erosita, no psf correction is available yet
        get_combined = False
        psf_corr = False
        psf_model = None
        psf_bins = None
        psf_algo = None
        psf_iter = None
    elif telescope == "xmm" and all([obs_id is None, inst is None]):
        get_combined = True
    else:
        get_combined = False

    # Parsing the ObsID and instrument options, see if they want to use a specific ratemap
    if get_combined:
        # Here the user hasn't set ObsID or instrument (or we're in some other special case where individual
        #  ObsID-instrument data don't make sense - like with eRASS observations), so we use the combined data
        rt = source.get_combined_ratemaps(lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope)
    else:
        # Both ObsID and instrument have been set by the user
        rt = source.get_ratemaps(
            obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope
        )

    # We now have the correct RateMap, so we will use its ObsID property to fetch the matching mask to exclude
    #  contaminating sources
    interloper_mask = source.get_interloper_mask(telescope, rt.obs_id)

    # Just making sure our relevant distances are in the same units, so that we can convert to pixels
    outer_rad = source.convert_radius(outer_rad, "deg")
    min_width = source.convert_radius(min_width, "deg")

    # Using the ratemap to get a conversion factor from pixels to degrees, though we will use it
    #  the other way around
    pix_to_deg = pix_deg_scale(source.default_coord, rt.radec_wcs)

    # Making sure to go up to the whole number, pixels have to be integer of course, and I think it's
    #  better to err on the side of caution here and make things slightly wider than requested
    outer_rad = int(np.ceil(outer_rad / pix_to_deg).value)
    min_width = int(np.ceil(min_width / pix_to_deg).value)

    # Calculates the maximum number of annuli, based on the input outer radius and minimum width.
    # We have already ensured the outer radius and minimum width are integers, so 'max_ann' is
    #  going to be a whole number of annuli
    max_ann = int(outer_rad / min_width)

    # These are the initial bins, with imposed minimum width, I have to add one to max_ann because linspace wants the
    #  total number of values to generate, and while there are max_ann annuli, there are max_ann+1 radial boundaries
    init_rads = np.linspace(0, outer_rad, max_ann + 1).astype(int)
    # Converts the source's default analysis coordinates to pixels
    pix_centre = rt.coord_conv(source.default_coord, "pix")

    # Setting up our own background region
    back_inn_rad = np.array([np.ceil(source.background_radius_factors[0] * outer_rad)]).astype(int)
    back_out_rad = np.array([np.ceil(source.background_radius_factors[1] * outer_rad)]).astype(int)

    # This is not how this function used to work, but we now cut out the count-rate map data that is relevant to
    #  the current profile - i.e. to just outside the outer background radius. We do this to avoid huge memory
    #  usage when dealing with data released in sky tiles (e.g. eRASS), as the annular mask array generated
    #  later is xpix by ypix by number of annuli, and that can get really really big.
    # Here we construct the slicing limits to select only relevant data - centered on the central pixel, a square of
    #  side length 2*(outer background radius + buffer)
    edge_buffer = 2
    # The lower and upper indexing bounds to select the relevant data - for the x-axis
    y_sel_lims = [
        int(np.floor((pix_centre[1].value - back_out_rad[0]) - edge_buffer)),
        int(np.ceil((pix_centre[1].value + back_out_rad[0]) + edge_buffer + 1)),
    ]
    # Same but for the y-axis
    x_sel_lims = [
        int(np.floor((pix_centre[0].value - back_out_rad[0]) - edge_buffer)),
        int(np.ceil((pix_centre[0].value + back_out_rad[0]) + edge_buffer + 1)),
    ]

    # Checks the calculated slicing boundaries against the size of the image
    if x_sel_lims[0] < 0 or y_sel_lims[0] < 0 or x_sel_lims[1] > rt.shape[1] or y_sel_lims[1] > rt.shape[0]:
        raise ValueError("The outer background radius is outside the bounds of the image.")

    # Don't need to actually read out the data in this preparatory function - just need to know the
    #  shape of the slice
    sel_data_shape = (y_sel_lims[1] - y_sel_lims[0], x_sel_lims[1] - x_sel_lims[0])

    # The new central coordinate is really just the x-y middle of the slice we just made of the ratemap data
    sel_cen = Quantity([sel_data_shape[1] / 2, sel_data_shape[0] / 2], "pix").astype(int)

    # Using my annular mask function to make a nice background region, which will be corrected for instrumental
    #  stuff and interlopers in a second
    back_mask = annular_mask(sel_cen, back_inn_rad, back_out_rad, sel_data_shape)

    # Includes chip gaps, interloper removal, and edge removal (to try and avoid artificially bright pixels)
    #  in the background mask
    # Bit ugly. However, we're applying the same slice that we did to the data arrays - cutting down the
    #  various masks to just those parts actually relevant to the radial profile being generated
    sel_sensor_mask = rt.sensor_mask[y_sel_lims[0] : y_sel_lims[1], x_sel_lims[0] : x_sel_lims[1]]
    sel_edge_mask = rt.edge_mask[y_sel_lims[0] : y_sel_lims[1], x_sel_lims[0] : x_sel_lims[1]]
    sel_inter_mask = interloper_mask[y_sel_lims[0] : y_sel_lims[1], x_sel_lims[0] : x_sel_lims[1]]
    sel_corr_mask = sel_sensor_mask * sel_edge_mask * sel_inter_mask
    # Apply the extra masks to the background mask
    back_mask = back_mask * sel_corr_mask

    # Generates the requested annular masks, while making sure to apply the correcting masks
    ann_masks = annular_mask(sel_cen, init_rads[:-1], init_rads[1:], sel_data_shape) * sel_corr_mask[..., None]
    # Make a copy of the initial radii, as that array may be altered in the function that called this one
    cur_rads = init_rads.copy()

    return (
        rt,
        cur_rads,
        max_ann,
        ann_masks,
        back_mask,
        pix_centre,
        sel_corr_mask,
        pix_to_deg,
        x_sel_lims,
        y_sel_lims,
        sel_cen,
    )


def _snr_bins(
    source: BaseSource,
    outer_rad: Quantity,
    min_snr: float,
    min_width: Quantity,
    lo_en: Quantity,
    hi_en: Quantity,
    telescope: str,
    obs_id: str | None = None,
    inst: str | None = None,
    psf_corr: bool = False,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
    allow_negative: bool = False,
    exp_corr: bool = True,
) -> tuple[Quantity, np.ndarray, int]:
    """
    An internal function that will find the radii required to create annuli with a certain minimum signal to noise
    and minimum annulus width.

    :param BaseSource source: The source object to generate annuli for.
    :param Quantity outer_rad: The outermost radius of the source region we will generate annuli within.
    :param float min_snr: The minimum signal to noise which is allowable in a given annulus.
    :param Quantity min_width: The minimum allowable width of the annuli. This can be set to try and avoid
        PSF effects.
    :param Quantity lo_en: The lower energy bound of the ratemap to use for the signal to noise calculations.
    :param Quantity hi_en: The upper energy bound of the ratemap to use for the signal to noise calculations.
    :param str telescope: The telescope whose data we are generating annuli for.
    :param str obs_id: An ObsID of a specific ratemap to use for the SNR calculations. Default is None, which
            means the combined ratemap will be used. Please note that inst must also be set to use this option.
    :param str inst: The instrument of a specific ratemap to use for the SNR calculations. Default is None, which
        means the combined ratemap will be used.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
    :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
    :param bool allow_negative: Should pixels in the background subtracted count map be allowed to go below
        zero, which results in a lower signal to noise (and can result in a negative signal to noise).
    :param bool exp_corr: Should signal to noises be measured with exposure time correction, default is True. I
            recommend that this be true for combined observations, as exposure time could change quite dramatically
            across the combined product.
    :return: The radii of the requested annuli, the final snr values, and the original maximum number
        based on min_width.
    :rtype: Tuple[Quantity, np.ndarray, int]
    """
    # This calls a function that just sets things up for this (and other annular binning) function
    ann_set_ret = _ann_bins_setup(
        source,
        outer_rad,
        min_width,
        lo_en,
        hi_en,
        telescope,
        obs_id,
        inst,
        psf_corr,
        psf_model,
        psf_bins,
        psf_algo,
        psf_iter,
    )
    # This just makes it much nicer to read
    (
        rt,
        cur_rads,
        max_ann,
        ann_masks,
        back_mask,
        pix_centre,
        corr_mask,
        pix_to_deg,
        x_slice_lims,
        y_slice_lims,
        sel_cen,
    ) = ann_set_ret
    # The shape of the data slice, we'll use this in several places, instead of the shape of the whole ratemap array
    sel_data_shape = (y_slice_lims[1] - y_slice_lims[0], x_slice_lims[1] - x_slice_lims[0])

    if max_ann > 4:
        # This will be modified by the loop until it describes annuli which all have an acceptable signal to noise
        acceptable = False
    else:
        # If there are already 4 or less annuli present then we don't do the reduction while loop, and just take it
        #  as they are, while also issuing a warning
        acceptable = True
        warn(
            f"The min_width combined with the outer radius of the source creates only {max_ann} initial"
            " annuli, so no re-binning will take place.",
            stacklevel=2,
        )
        cur_num_ann = ann_masks.shape[2]
        snr_list = []
        for i in range(cur_num_ann):
            # We're calling the signal-to-noise calculation method of the ratemap for all of our annuli
            snr_list.append(
                rt.signal_to_noise(ann_masks[:, :, i], back_mask, exp_corr, allow_negative, x_slice_lims, y_slice_lims)
            )
        # Becomes a numpy array because they're nicer to work with
        snrs = np.array(snr_list)

    while not acceptable:
        # How many annuli are there at this point in the loop?
        cur_num_ann = ann_masks.shape[2]

        # Just a list for the snrs to live in
        snr_list = []
        for i in range(cur_num_ann):
            # We're calling the signal-to-noise calculation method of the ratemap for all of our annuli
            snr_list.append(
                rt.signal_to_noise(ann_masks[:, :, i], back_mask, exp_corr, allow_negative, x_slice_lims, y_slice_lims)
            )
        # Becomes a numpy array because they're nicer to work with
        snrs = np.array(snr_list)
        # We find any indices of the array (== annuli) where the signal-to-noise is not above our minimum
        bad_snrs = np.where(snrs < min_snr)[0]

        # If there are no annuli below our signal-to-noise threshold then all is good and joyous and we accept
        #  the current radii
        if len(bad_snrs) == 0:
            acceptable = True
        # We work from the outside of the bad list inwards, and if the outermost bad bin is the one right on the
        #  end of the SNR profile, then we merge that leftwards into the N-1th annuli
        elif len(bad_snrs) != 0 and bad_snrs[-1] == cur_num_ann - 1:
            cur_rads = np.delete(cur_rads, -2)
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]
        # A special case must also be added for if the zeroth annulus (i.e. the innermost annulus) isn't meeting the
        #  criteria, because if we leave it to the 'else' statement below then there will be no annulus bound at zero,
        #  which we do require - in this case it means we deleted the 1st annulus
        elif len(bad_snrs) != 0 and bad_snrs[-1] == 0:
            # For where the zeroth annulus is not meeting requirements, we set up this to merge the zeroth and first
            #  annular boundaries
            cur_rads = np.delete(cur_rads, 1)
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]
        # Otherwise if the outermost bad annulus is NOT right at the end of the profile, we merge to the right
        else:
            cur_rads = np.delete(cur_rads, bad_snrs[-1])
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]

        if ann_masks.shape[2] == 4 and not acceptable:
            warn(
                f"The requested annuli for {source.name} cannot be created, the data quality is too low. As such a set "
                "of four annuli will be returned",
                stacklevel=2,
            )
            break

    # Now of course, pixels must become a more useful unit again
    final_rads = (Quantity(cur_rads, "pix") * pix_to_deg).to("arcsec")

    return final_rads, snrs, max_ann


def _cnt_bins(
    source: BaseSource,
    outer_rad: Quantity,
    min_cnt: int | Quantity,
    min_width: Quantity,
    lo_en: Quantity,
    hi_en: Quantity,
    telescope: str,
    obs_id: str | None = None,
    inst: str | None = None,
    psf_corr: bool = False,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
) -> tuple[Quantity, Quantity, int]:
    """
    An internal function that will find the radii required to create annuli with a certain minimum number of counts
    and minimum annulus width.

    :param BaseSource source: The source object to generate annuli for.
    :param Quantity outer_rad: The outermost radius of the source region we will generate annuli within.
    :param int/Quantity min_cnt: The minimum number of counts which are allowable in a given annulus.
    :param Quantity min_width: The minimum allowable width of the annuli. This can be set to try and avoid
        PSF effects.
    :param Quantity lo_en: The lower energy bound of the ratemap to use for the background subtracted count
        calculations.
    :param Quantity hi_en: The upper energy bound of the ratemap to use for the background subtracted count
        calculations.
    :param str telescope: The telescope whose data we are generating annuli for.
    :param str obs_id: An ObsID of a specific ratemap to use for the background subtracted count
        calculations. Default is None, which means the combined ratemap will be used. Please note that inst
        must also be set to use this option.
    :param str inst: The instrument of a specific ratemap to use for the background subtracted count
        calculations. Default is None, which means the combined ratemap will be used.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
    :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
    :return: The radii of the requested annuli, the final count values, and the original maximum number
        based on min_width.
    :rtype: Tuple[Quantity, Quantity, int]
    """
    # This just makes sure that the min_cnt variable is the astropy quantity that we expect it to be, otherwise
    #  some of the comparisons made between it and the values returned by background_subtracted_counts will fail
    if isinstance(min_cnt, int):
        min_cnt = Quantity(min_cnt, "ct")
    elif not isinstance(min_cnt, Quantity) or not min_cnt.unit.is_equivalent("ct"):
        raise TypeError("The min_cnt argument must be either an integer, or an astropy Quantity in units of 'ct'.")

    # Run the setup function for these functions that create different annular bins
    ann_set_ret = _ann_bins_setup(
        source,
        outer_rad,
        min_width,
        lo_en,
        hi_en,
        telescope,
        obs_id,
        inst,
        psf_corr,
        psf_model,
        psf_bins,
        psf_algo,
        psf_iter,
    )
    # This just makes it much nicer to read
    (
        rt,
        cur_rads,
        max_ann,
        ann_masks,
        back_mask,
        pix_centre,
        corr_mask,
        pix_to_deg,
        x_slice_lims,
        y_slice_lims,
        sel_cen,
    ) = ann_set_ret
    # The shape of the data slice, we'll use this in several places, instead of the shape of the whole ratemap array
    sel_data_shape = (y_slice_lims[1] - y_slice_lims[0], x_slice_lims[1] - x_slice_lims[0])

    if max_ann > 4:
        # This will be modified by the loop until it describes annuli which all have an acceptable signal to noise
        acceptable = False
    else:
        # If there are already 4 or less annuli present then we don't do the reduction while loop, and just take it
        #  as they are, while also issuing a warning
        acceptable = True
        warn(
            f"The min_width combined with the outer radius of the source creates only {max_ann} initial"
            " annuli, so no re-binning will take place.",
            stacklevel=2,
        )
        cur_num_ann = ann_masks.shape[2]
        cnts = []
        for i in range(cur_num_ann):
            # We're calling the background subtracted counts calculation method of the ratemap for all of our annuli
            cnts.append(rt.background_subtracted_counts(ann_masks[:, :, i], back_mask, x_slice_lims, y_slice_lims))
        # Becomes an astropy quantity (and so behaves like a numpy array) because they're nicer to work with
        cnts = Quantity(cnts)

    while not acceptable:
        # How many annuli are there at this point in the loop?
        cur_num_ann = ann_masks.shape[2]

        # Just a list for the counts to live in
        cnts = []
        for i in range(cur_num_ann):
            # We're calling the background subtracted count calculation method of the ratemap
            #  for all of our annuli
            cnts.append(rt.background_subtracted_counts(ann_masks[:, :, i], back_mask, x_slice_lims, y_slice_lims))
        # Becomes an astropy Quantity (behaves like a numpy array) because they're nicer to work with
        cnts = Quantity(cnts)
        # We find any indices of the array (== annuli) where the counts are not above our minimum
        bad_cnts = np.where(cnts < min_cnt)[0]

        # If there are no annuli below our count threshold then all is good and joyous, and we
        #  accept the current radii
        if len(bad_cnts) == 0:
            acceptable = True
        # We work from the outside of the bad list inwards, and if the outermost bad bin is the one right on the
        #  end of the count profile, then we merge that leftwards into the N-1th annuli
        elif len(bad_cnts) != 0 and bad_cnts[-1] == cur_num_ann - 1:
            cur_rads = np.delete(cur_rads, -2)
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]
        # A special case must also be added for if the zeroth annulus (i.e. the innermost annulus) isn't meeting the
        #  criteria, because if we leave it to the 'else' statement below then there will be no annulus bound at zero,
        #  which we do require - in this case it means we deleted the 1st annulus
        elif len(bad_cnts) != 0 and bad_cnts[-1] == 0:
            # For where the zeroth annulus is not meeting requirements, we set up this to merge the zeroth and first
            #  annular boundaries
            cur_rads = np.delete(cur_rads, 1)
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]
        # Otherwise if the outermost bad annulus is NOT right at the end (either end) of the profile, we merge
        #  to the right
        else:
            cur_rads = np.delete(cur_rads, bad_cnts[-1])
            ann_masks = annular_mask(sel_cen, cur_rads[:-1], cur_rads[1:], sel_data_shape) * corr_mask[..., None]

        if ann_masks.shape[2] == 4 and not acceptable:
            warn(
                f"The requested annuli for {source.name} cannot be created, the data quality is too low. As such a set "
                "of four annuli will be returned",
                stacklevel=2,
            )
            break
    # Now of course, pixels must become a more useful unit again
    final_rads = (Quantity(cur_rads, "pix") * pix_to_deg).to("arcsec")

    return final_rads, cnts, max_ann


def min_snr_proj_temp_prof(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    outer_radii: Quantity | list[Quantity],
    min_snr: float = 20,
    min_width: Quantity = Quantity(20, "arcsec"),
    use_combined: bool = True,
    use_worst: bool = False,
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2.0, "keV"),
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
    num_cores: int = NUM_CORES,
    telescope: str | list[str] | None = None,
    stacked_spectra: bool = False,
) -> dict[str, list[Quantity]]:
    """
    This is a convenience function that allows you to quickly and easily start measuring projected
    temperature profiles of galaxy clusters, deciding on the annular bins using signal to noise measurements
    from photometric products. This function calls single_temp_apec_profile, but doesn't expose all of the more
    in depth variables, so if you want more control then use single_temp_apec_profile directly. The projected
    temperature profiles which are generated are added to their source's storage structure.

    :param GalaxyCluster/ClusterSample sources: An individual or sample of sources to measure projected
        temperature profiles for.
    :param str/Quantity outer_radii: The name or value of the outer radius to use for the generation of
        the spectra (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
        'region' is chosen (to use the regions in region files), then any inner radius will be ignored. If you are
        generating for multiple sources then you can also pass a Quantity with one entry per source.
    :param float min_snr: The minimum signal to noise which is allowable in a given annulus.
    :param Quantity min_width: The minimum allowable width of an annulus. The default is set to 20 arcseconds to try
        and avoid PSF effects.
    :param bool use_combined: If True then the combined RateMap will be used for signal to noise annulus
        calculations, this is overridden by use_worst.
    :param bool use_worst: If True then the worst observation of the cluster (ranked by global signal to noise) will
        be used for signal to noise annulus calculations.
    :param Quantity lo_en: The lower energy bound of the ratemap to use for the signal to noise calculations.
    :param Quantity hi_en: The upper energy bound of the ratemap to use for the signal to noise calculations.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
    :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
    :param bool allow_negative: Should pixels in the background subtracted count map be allowed to go below
        zero, which results in a lower signal to noise (and can result in a negative signal to noise).
    :param bool exp_corr: Should signal to noises be measured with exposure time correction, default is True. I
            recommend that this be true for combined observations, as exposure time could change quite dramatically
            across the combined product.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal to noise in each channel.
        To disable minimum signal to noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
        ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
        slightly on position on the detector.
    :param bool freeze_met: Whether the metallicity parameter in the fits to annuli in XSPEC should be frozen.
    :param str abund_table: The abundance table to use during the XSPEC fits.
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
    :param int num_cores: The number of cores to use (if running locally), default is set to 90% of available.
    :param str/List[str] telescope: Telescope(s) to produce projected temperature profiles from. Default
        is None, in which case projected temperature profiles will be produced from all telescopes associated
        with a source.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :return: A dictionary of lists of non-scalar astropy quantities containing the annular radii used to generate the
        projected temperature profiles created by this function. Each Quantity element of the list corresponds
        to a source. Each key corresponds to a telescope.
    :rtype: Dict[str, List[Quantity]]
    """
    # TODO REMOVE THE ENTIRE CONCEPT OF 'REGION' AS AN ALLOWABLE RADIUS - IT HAS BEEN UNSUPPORTED FOR AGES
    if outer_radii != "region":
        inn_rad_vals, out_rad_vals = region_setup(
            sources, outer_radii, Quantity(0, "arcsec"), True, "", num_cores=num_cores
        )[1:]
    else:
        raise NotImplementedError("I don't currently support fitting region spectra")

    if all([use_combined, use_worst]):
        warn(
            "You have set both 'use_combined' and 'use_worst' as True. 'use_worst' overrides 'use_combined', so the "
            "worst observation for each source will be used to decide on the annuli.",
            stacklevel=2,
        )
        use_combined = False
    elif all([not use_combined, not use_worst]):
        warn(
            "You have set both 'use_combined' and 'use_worst' as False, but one must be True - defaulting "
            "to 'use_combined=True'.",
            stacklevel=2,
        )
        use_combined = True

    # Validate the selected abundance table
    if abund_table not in ABUND_TABLES:
        avail_abund = ", ".join(ABUND_TABLES)
        raise ValueError(
            f"{abund_table} is not a valid abundance table choice, please use one of the following; {avail_abund}"
        )

    # If the user didn't specify a particular telescope, or telescopes, from which we are to
    #  produce temperature profiles, we fetch all associated with at least one source
    if telescope is None:
        src_telescopes = _get_all_telescopes(sources)
    elif isinstance(telescope, str):
        src_telescopes = [telescope]
    else:
        src_telescopes = telescope

    # Makes sure that sources is iterable, even if it's just a single source - makes writing the rest of this
    #  function a bit neater.
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    # We're setting up a dictionary that will contain lists of annular radius sets, with top level keys being
    #  telescope names, and values being lists. Each list will have one entry per source, even if that source
    #  doesn't have the telescope associated (in those cases, a null value will be added)
    all_rads: dict[str, list[Quantity | None]] = {tel: [] for tel in src_telescopes}

    for src_ind, src in enumerate(src_list):
        # Iterating through all the telescopes being considered
        for tel in src_telescopes:
            # Quite possible that not all sources will have the current telescope associated (if there are
            #  multiple telescopes being used anyway) - in that case we add a null entry for the radii
            if tel not in src.telescopes:
                all_rads[tel].append(None)
                continue

            # If we got here then the telescope is associated with this source, and we need
            #  to define the annular radii
            if use_combined:
                # This is the simplest option, we just use the combined ratemap to construct annuli
                #  reaching the minimum SNR
                rads, snrs, ma = _snr_bins(
                    src,
                    out_rad_vals[src_ind],
                    min_snr,
                    min_width,
                    lo_en,
                    hi_en,
                    tel,
                    psf_corr=psf_corr,
                    psf_model=psf_model,
                    psf_bins=psf_bins,
                    psf_algo=psf_algo,
                    psf_iter=psf_iter,
                    allow_negative=allow_negative,
                    exp_corr=exp_corr,
                )
            else:
                # The return for this function is two dictionaries of arrays ranked worst to best, so we
                #  grab the first dictionary which contains arrays of lists of ObsIDs and instruments
                # combos in ranked order
                # Unfortunately eROSITA and eRASS need special treatment (for now at least).
                #  They get stacked_inst set to True, as we don't really want to deal with
                #  individual ObsID-inst combos there
                stacked_inst = True if tel in ["erosita", "erass"] else False
                lowest_ranked = src.snr_ranking(
                    out_rad_vals[src_ind], lo_en, hi_en, allow_negative, tel, stacked_inst=stacked_inst
                )[0][tel][0]

                rads, snrs, ma = _snr_bins(
                    src,
                    out_rad_vals[src_ind],
                    min_snr,
                    min_width,
                    lo_en,
                    hi_en,
                    tel,
                    lowest_ranked[0],
                    lowest_ranked[1],
                    psf_corr,
                    psf_model,
                    psf_bins,
                    psf_algo,
                    psf_iter,
                    allow_negative,
                    exp_corr,
                )

            # Add the current telescope's radii to the storage dictionary
            #  The single_temp_apec_profile function will use this list to trigger generation of
            #  spectra (if necessary) and fitting to make some nice temperature profiles
            all_rads[tel].append(rads)

    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another
    fit_sources = src_list[0] if len(src_list) == 1 else src_list

    single_temp_apec_profile(
        fit_sources,
        all_rads,
        group_spec=group_spec,
        min_counts=min_counts,
        min_sn=min_sn,
        over_sample=over_sample,
        one_rmf=one_rmf,
        num_cores=num_cores,
        abund_table=abund_table,
        lo_en=temp_lo_en,
        hi_en=temp_hi_en,
        freeze_met=freeze_met,
        use_cross_arf=use_cross_arf,
        first_fit_start_pars=first_fit_start_pars,
        detmap_bin=detmap_bin,
        max_sep=max_sep,
        cross_arf_pairs=cross_arf_pairs,
        stacked_spectra=stacked_spectra,
        telescope=telescope,
    )

    return all_rads


def min_cnt_proj_temp_prof(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    outer_radii: Quantity | list[Quantity],
    min_cnt: int | Quantity = Quantity(1000, "ct"),
    min_width: Quantity = Quantity(20, "arcsec"),
    use_combined: bool = True,
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2.0, "keV"),
    psf_corr: bool = False,
    psf_model: str = "ELLBETA",
    psf_bins: int = 4,
    psf_algo: str = "rl",
    psf_iter: int = 15,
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
    num_cores: int = NUM_CORES,
    telescope: str | list[str] | None = None,
    stacked_spectra: bool = False,
) -> dict[str, list[Quantity]]:
    """
    This is a convenience function that allows you to quickly and easily start measuring projected
    temperature profiles of galaxy clusters, deciding on the annular bins using X-ray count measurements
    from photometric products. This function calls single_temp_apec_profile, but doesn't necessarily expose
    all of single_temp_apec_profile's variables, so if you want more control, then use single_temp_apec_profile
    directly. The projected temperature profiles which are generated are added to their source's storage structure.

    :param GalaxyCluster/ClusterSample sources: An individual or sample of sources to measure projected
        temperature profiles for.
    :param str/Quantity outer_radii: The name or value of the outer radius to use for the generation of
        the spectra (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
        'region' is chosen (to use the regions in region files), then any inner radius will be ignored. If you are
        generating for multiple sources then you can also pass a Quantity with one entry per source.
    :param int/Quantity min_cnt: The minimum counts allowable in a given annulus.
    :param Quantity min_width: The minimum allowable width of an annulus. The default is set to 20 arcseconds to try
        and avoid PSF effects.
    :param bool use_combined: If True then the combined RateMap will be used for count annulus calculations.
        Default is True, if False then the median ObsID-Instrument combo (in terms of background-subtracted counts
        within outer_radii) will be used to generate the annuli.
    :param Quantity lo_en: The lower energy bound of the ratemap to use for the count calculations.
    :param Quantity hi_en: The upper energy bound of the ratemap to use for the count calculations.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
    :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal to noise in each channel.
        To disable minimum signal to noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
        ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
        slightly on position on the detector.
    :param bool freeze_met: Whether the metallicity parameter in the fits to annuli in XSPEC should be frozen.
    :param str abund_table: The abundance table to use during the XSPEC fits.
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
    :param int num_cores: The number of cores to use (if running locally), default is set to 90% of available.
    :param str/List[str] telescope: Telescope(s) to produce projected temperature profiles from. Default
        is None, in which case projected temperature profiles will be produced from all telescopes associated
        with a source.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :return: A dictionary of lists of non-scalar astropy quantities containing the annular radii used to generate the
        projected temperature profiles created by this function. Each Quantity element of the list corresponds
        to a source. Each key corresponds to a telescope.
    :rtype: Dict[str, List[Quantity]]
    """
    # TODO REMOVE THE ENTIRE CONCEPT OF 'REGION' AS AN ALLOWABLE RADIUS - IT HAS BEEN UNSUPPORTED FOR AGES
    if outer_radii != "region":
        inn_rad_vals, out_rad_vals = region_setup(
            sources, outer_radii, Quantity(0, "arcsec"), True, "", num_cores=num_cores
        )[1:]
    else:
        raise NotImplementedError("We no longer support fitting region spectra.")

    # Validate the selected abundance table
    if abund_table not in ABUND_TABLES:
        avail_abund = ", ".join(ABUND_TABLES)
        raise ValueError(
            f"{abund_table} is not a valid abundance table choice, please use one of the following; {avail_abund}"
        )

    # If the user didn't specify a particular telescope, or telescopes, from which we are to
    #  produce temperature profiles, we fetch all associated with at least one source
    if telescope is None:
        src_telescopes = _get_all_telescopes(sources)
    elif isinstance(telescope, str):
        src_telescopes = [telescope]
    else:
        src_telescopes = telescope

    # Makes sure that sources is iterable, even if it's just a single source - makes writing the rest of this
    #  function a bit neater.
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    # We're setting up a dictionary that will contain lists of annular radius sets, with top level keys being
    #  telescope names, and values being lists. Each list will have one entry per source, even if that source
    #  doesn't have the telescope associated (in those cases, a null value will be added)
    all_rads: dict[str, list[Quantity | None]] = {tel: [] for tel in src_telescopes}

    for src_ind, src in enumerate(src_list):
        # Iterating through all the telescopes being considered
        for tel in src_telescopes:
            # Quite possible that not all sources will have the current telescope associated (if there are
            #  multiple telescopes being used anyway) - in that case we add a null entry for the radii
            if tel not in src.telescopes:
                all_rads[tel].append(None)
                continue

            # If we got here then the telescope is associated with this source, and we need
            #  to define the annular radii
            if use_combined:
                # This is the simplest option, we just use the combined ratemap to decide on the
                #  annuli with minimum counts
                rads, cnts, ma = _cnt_bins(
                    src,
                    out_rad_vals[src_ind],
                    min_cnt,
                    min_width,
                    lo_en,
                    hi_en,
                    tel,
                    psf_corr=psf_corr,
                    psf_model=psf_model,
                    psf_bins=psf_bins,
                    psf_algo=psf_algo,
                    psf_iter=psf_iter,
                )
            else:
                # Use the source's built in count ranking method (which in turn uses some RateMap class
                #  methods) to rank the individual observations (cnt_rnk is ObsID, Instrument combinations in
                #  order of ascending counts).
                # We then use the counts measured for each ObsID-Instrument combo (which are returned and
                #  stored in cnts) to decide upon the median observation.
                # Unfortunately eROSITA and eRASS need special treatment (for now at least).
                #  They get stacked_inst set to True, as we don't really want to deal with
                #  individual ObsID-inst combos there
                stacked_inst = True if tel in ["erosita", "erass"] else False
                cnt_rnk_dict, cnts_dict = src.count_ranking(
                    out_rad_vals[src_ind], lo_en, hi_en, tel, stacked_inst=stacked_inst
                )
                cnt_rnk, cnts = cnt_rnk_dict[tel], cnts_dict[tel]
                # Obviously the median counts will not necessarily line up with any particular ObsID-instrument, but we
                #  can use the interpolation feature of numpy percentile to find the nearest existing counts to the
                #  median counts.
                med_obs_ind = np.argwhere(cnts == np.nanpercentile(cnts, 50, method="nearest"))[0]
                # This pulls out the ObsID and instrument that we have chosen to base the annular bins on.
                med_obs_id = cnt_rnk[med_obs_ind, 0][0]
                med_obs_inst = cnt_rnk[med_obs_ind, 1][0]

                # In this instance though, we use the median (in terms of background subtracted counts)
                #  individual (as in individual instrument too) observation to construct the annuli.
                rads, cnts, ma = _cnt_bins(
                    src,
                    out_rad_vals[src_ind],
                    min_cnt,
                    min_width,
                    lo_en,
                    hi_en,
                    tel,
                    med_obs_id,
                    med_obs_inst,
                    psf_corr,
                    psf_model,
                    psf_bins,
                    psf_algo,
                    psf_iter,
                )

            # Add the current telescope's radii to the storage dictionary
            #  The single_temp_apec_profile function will use this list to trigger generation of
            #  spectra (if necessary) and fitting to make some nice temperature profiles
            all_rads[tel].append(rads)

    # Reverses a bodge employed at the beginning of this function
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another
    fit_sources = src_list[0] if len(src_list) == 1 else src_list

    # This runs the fitting (and generation, if that has not already occurred) of the annular spectra.
    single_temp_apec_profile(
        fit_sources,
        all_rads,
        group_spec=group_spec,
        min_counts=min_counts,
        min_sn=min_sn,
        over_sample=over_sample,
        one_rmf=one_rmf,
        num_cores=num_cores,
        abund_table=abund_table,
        lo_en=temp_lo_en,
        hi_en=temp_hi_en,
        freeze_met=freeze_met,
        use_cross_arf=use_cross_arf,
        first_fit_start_pars=first_fit_start_pars,
        detmap_bin=detmap_bin,
        max_sep=max_sep,
        cross_arf_pairs=cross_arf_pairs,
        stacked_spectra=stacked_spectra,
        telescope=telescope,
    )

    return all_rads


def onion_deproj_temp_prof(
    sources: GalaxyCluster | ClusterSample | list[GalaxyCluster],
    outer_radii: Quantity | list[Quantity],
    annulus_method: str = "min_snr",
    min_snr: float = 30,
    min_cnt: int | Quantity = Quantity(1000, "ct"),
    min_width: Quantity = Quantity(20, "arcsec"),
    use_combined: bool = True,
    use_worst: bool = False,
    lo_en: Quantity = Quantity(0.5, "keV"),
    hi_en: Quantity = Quantity(2.0, "keV"),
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
    num_data_real: int = 3000,
    conf_level: int | float = 68.2,
    num_cores: int = NUM_CORES,
    stacked_spectra: bool = False,
    telescope: str | list[str] | None = None,
) -> dict[str, list[GasTemperature3D | None]]:
    """
    This function will generate de-projected, three-dimensional, gas temperature profiles of galaxy clusters using
    the 'onion peeling' deprojection method. It will also generate any projected temperature profiles that may be
    necessary, using the method specified in the function call (the default is the minimum signal to noise annuli
    method). As a side effect of that process APEC normalisation profiles will also be created, as well as Emission
    Measure profiles. The function is an implementation of a fairly old technique, though it has been used recently
    in https://doi.org/10.1051/0004-6361/201731748. For a more in depth discussion of this technique and its uses
    I would currently recommend https://doi.org/10.1051/0004-6361:20020905.

    :param GalaxyCluster/ClusterSample sources: An individual or sample of sources to calculate 3D temperature
        profiles for.
    :param str/Quantity outer_radii: The name or value of the outer radius to use for the generation of
        the spectra (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
        'region' is chosen (to use the regions in region files), then any inner radius will be ignored. If you are
        generating for multiple sources then you can also pass a Quantity with one entry per source.
    :param str annulus_method: The method by which the annuli are designated, this can be 'min_snr' (which will use
        the min_snr_proj_temp_prof function), or 'min_cnt' (which will use the min_cnt_proj_temp_prof function).
    :param int/float min_snr: The minimum signal-to-noise which is allowable in a given annulus, used if annulus_method
        is set to 'min_snr'.
    :param int/Quantity min_cnt: The minimum background subtracted counts which are allowable in a given annulus, used
        if annulus_method is set to 'min_cnt'.
    :param Quantity min_width: The minimum allowable width of an annulus. The default is set to 20 arcseconds to try
        and avoid PSF effects.
    :param bool use_combined: If True (and annulus_method is set to 'min_snr') then the combined RateMap will be
        used for signal-to-noise annulus calculations, this is overridden by use_worst. If True (and annulus_method
        is set to 'min_cnt') then combined RateMaps will be used for annulus count calculations, if False then
        the median observation (in terms of counts) will be used.
    :param bool use_worst: If True then the worst observation of the cluster (ranked by global signal-to-noise) will
        be used for signal-to-noise annulus calculations. Used if annulus_method is set to 'min_snr'.
    :param Quantity lo_en: The lower energy bound of the RateMap to use for the signal-to-noise or background
        subtracted count calculations.
    :param Quantity hi_en: The upper energy bound of the RateMap to use for the signal-to-noise or background
        subtracted count calculations.
    :param bool psf_corr: Sets whether you wish to use a PSF corrected RateMap or not.
    :param str psf_model: If the RateMap you want to use is PSF corrected, this is the PSF model used.
    :param int psf_bins: If the RateMap you want to use is PSF corrected, this is the number of PSFs per
        side in the PSF grid.
    :param str psf_algo: If the RateMap you want to use is PSF corrected, this is the algorithm used.
    :param int psf_iter: If the RateMap you want to use is PSF corrected, this is the number of iterations.
    :param bool allow_negative: Should pixels in the background subtracted count map be allowed to go below
        zero, which results in a lower signal-to-noise (and can result in a negative signal-to-noise).
    :param bool exp_corr: Should signal to noises be measured with exposure time correction, default is True. I
            recommend that this be true for combined observations, as exposure time could change quite dramatically
            across the combined product.
    :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
    :param int min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
        To disable minimum counts set this parameter to None.
    :param int/float min_sn: If generating a grouped spectrum, this is the minimum signal to noise in each channel.
        To disable minimum signal to noise set this parameter to None.
    :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
        over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
    :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
        ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
        slightly on position on the detector.
    :param bool freeze_met: Whether the metallicity parameter in the fits to annuli in XSPEC should be frozen.
    :param str abund_table: The abundance table to use both for the conversion from n_exn_p to n_e^2 during density
        calculation, and the XSPEC fit.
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
        uncertainties, the default is 3000.
    :param int conf_level: What sigma uncertainties should the newly created profiles have, the default is 1σ.
    :param int num_cores: The number of cores to use (if running locally), default is set to 90% of available.
    :param bool stacked_spectra: Whether stacked spectra (of all instruments for an ObsID) should be used for this
        XSPEC spectral fit. If a stacking procedure for a particular telescope is not supported, this function will
        instead use individual spectra for an ObsID. The default is False.
    :param str/List[str] telescope: Telescope(s) to produce deprojected temperature profiles from. Default is
        None, in which case deprojected temperature profiles will be produced from all telescopes associated
        with a source.
    :return: A dictionary of lists of the 3D temperature profiles measured by this function (keys are telescope
        names), though if the measurement was not successful, an entry of None will be added to the list.
    :rtype: Dict[str, List[GasTemperature3D]]
    """
    if annulus_method not in ALLOWED_ANN_METHODS:
        a_meth = ", ".join(ALLOWED_ANN_METHODS)
        raise ValueError(
            f"That is not a valid method for deciding where to place annuli, please use one of these; {a_meth}"
        )

    if annulus_method == "min_snr":
        # This returns the boundary radii for the annuli in a telescope dictionary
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
        #  annulus in a telescope dictionary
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
        # TODO Need to add a method that grows annuli sizes by some factor as you move outward from center
        raise NotImplementedError("This method isn't implemented yet")

    # Reading the relevant telescopes out of the annular radii return
    telescope = list(ann_rads.keys())

    # So we can iterate through sources without worrying if there's more than one cluster
    # Using a new variable name to make Mypy happy, as it doesn't like variables of one type to be reassigned with
    #  another (single source -> list of sources)
    src_list = [sources] if isinstance(sources, BaseSource) else sources

    spec_fit_conf = {
        "lo_en": temp_lo_en,
        "hi_en": temp_hi_en,
        "freeze_met": freeze_met,
        "abund_table": abund_table,
        "use_cross_arf": use_cross_arf,
        "first_fit_start_pars": first_fit_start_pars,
        "detmap_bin": detmap_bin,
    }
    all_3d_temp_profs: dict[str, list[GasTemperature3D | None]] = {key: [None] * len(src_list) for key in telescope}
    # Don't need to check abundance table input because that happens in min_snr_proj_temp_prof
    for src_ind, src in enumerate(src_list):
        for tel in telescope:
            cur_rads = ann_rads[tel][src_ind]

            try:
                # The projected temperature profile we're going to use
                proj_temp = cast(
                    ProjectedGasTemperature1D,
                    src.get_proj_temp_profiles(
                        cur_rads,
                        group_spec,
                        min_counts,
                        min_sn,
                        over_sample,
                        spec_fit_conf=spec_fit_conf,
                        telescope=tel,
                    ),
                )
                # The normalisation profile(s) from the fit that produced the projected temperature profile.
                apec_norm_prof = cast(
                    APECNormalisation1D,
                    src.get_apec_norm_profiles(
                        cur_rads,
                        group_spec,
                        min_counts,
                        min_sn,
                        over_sample,
                        spec_fit_conf=spec_fit_conf,
                        telescope=tel,
                    ),
                )

            except NoProductAvailableError:
                # warn("{s} doesn't have a matching projected temperature profile, skipping.")
                all_3d_temp_profs[tel][src_ind] = None
                continue

            # We need to check if a matching 3D temperature profile has already been generated, as then we
            #  just use that one rather than making another (which would be silly and also eat up more storage
            #  because they are automatically saved to disk).
            try:
                existing_3d_temp_prof = cast(GasTemperature3D, src.get_3d_temp_profiles(set_id=proj_temp.set_ident))
                all_3d_temp_profs[tel][src_ind] = existing_3d_temp_prof
                continue
            except NoProductAvailableError:
                pass

            obs_id = "combined"
            inst = "combined"
            # There are reasons that a projected temperature profile can be considered unusable, so we must check. Also
            #  make sure to only use those profiles that have a minimum of 4 annuli. The len operator retrieves the
            #  number of radial data points a profile has
            if proj_temp.usable and len(proj_temp) > 3:
                # Also make an Emission Measure profile, used for weighting the contributions from different
                #  shells to annuli. The emission_measure_profile method expects a Gaussian sigma multiplier rather
                #  than a percentage confidence level. Because the central probability p = conf_level / 100 of a
                #  normal distribution within +/- k*sigma is given by the error function erf(k / sqrt(2)) = p, we
                #  invert this relation using the inverse error function erfinv to compute k = sqrt(2) * erfinv(p)
                #  (e.g. conf_level=68.2 -> ~1 sigma, conf_level=90 -> ~1.645 sigma, conf_level=95.4 -> ~2 sigma).
                em_sigma = float(np.sqrt(2) * erfinv(conf_level / 100))
                em_prof = apec_norm_prof.emission_measure_profile(
                    src.redshift, src.cosmo, abund_table, num_data_real, sigma=em_sigma
                )
                src.update_products(em_prof)

                # Need to make sure the annular boundaries are a) in a proper distance unit rather than degrees, and b)
                #  in units of centimeters
                cur_rads = src.convert_radius(cur_rads, "cm")
                # Use a handy function I wrote to calculate the volume intersections of spherical shells and
                #  projected annuli
                vol_intersects = shell_ann_vol_intersect(cur_rads, cur_rads)

                # Then it's an inverse matrix problem to recover the 3D temperatures
                temp_3d = (np.linalg.inv(vol_intersects.T) @ (proj_temp.values * em_prof.values)) / (
                    np.linalg.inv(vol_intersects.T) @ em_prof.values
                )

                # I generate random realisations of the projected temperature profile and the emission measure profile
                #  to help me with error propagation
                proj_temp_reals = proj_temp.generate_data_realisations(num_data_real, truncate_zero=True)
                em_reals = em_prof.generate_data_realisations(num_data_real, truncate_zero=True)

                # Set up an N x R array for the random realisations of the 3D temperature, where N is the number
                #  of realisations and R is the number of radius data points
                temp_3d_reals = Quantity(np.zeros(proj_temp_reals.shape), proj_temp_reals.unit)
                for i in range(0, num_data_real):
                    # Calculate and store the 3D temperature profile realisations
                    interim = (np.linalg.inv(vol_intersects.T) @ (proj_temp_reals[i, :] * em_reals[i, :])) / (
                        np.linalg.inv(vol_intersects.T) @ em_reals[i, :]
                    )
                    temp_3d_reals[i, :] = interim

                # Calculate the upper and lower confidence level values as specified by the user
                med = np.nanpercentile(temp_3d_reals, 50, axis=0)
                upper = np.nanpercentile(temp_3d_reals, 50 + (conf_level / 2), axis=0)
                lower = np.nanpercentile(temp_3d_reals, 50 - (conf_level / 2), axis=0)

                # Bit dodgy to do this but oh well
                temp_3d_sigma = Quantity(np.nanmean([med - lower, upper - med], axis=0), "keV")

                # And finally actually set up a 3D temperature profile
                temp_3d_prof = GasTemperature3D(
                    proj_temp.radii,
                    temp_3d,
                    proj_temp.centre,
                    src.name,
                    obs_id,
                    inst,
                    proj_temp.radii_err,
                    temp_3d_sigma,
                    proj_temp.set_ident,
                    proj_temp.associated_set_storage_key,
                    proj_temp.deg_radii,
                    auto_save=True,
                    telescope=tel,
                )
                src.update_products(temp_3d_prof)
                all_3d_temp_profs[tel][src_ind] = temp_3d_prof

            else:
                warn(
                    f"The {tel} projected temperature profile for {src.name} is not considered usable by XGA",
                    stacklevel=2,
                )
                all_3d_temp_profs[tel][src_ind] = None

    return all_3d_temp_profs


# def _grow_ann_proj_temp_prof(sources: Union[BaseSource, BaseSample], outer_radii: Union[Quantity, List[Quantity]],
#                              growth_factor: float = 1.3, start_radius: Quantity = Quantity(20, 'arcsec'),
#                              num_ann: int = None, group_spec: bool = True, min_counts: int = 5, min_sn: float = None,
#                              over_sample: float = None, one_rmf: bool = True, num_cores: int = NUM_CORES):
#     """
#     This is a convenience function that allows you to quickly and easily start measuring projected temperature
#     profiles of galaxy clusters where the outer radius of each annulus is some factor larger than that of the
#     last annulus:
#         .. math::
#              R_{i+1} = R_{i}F
#
#     If a growth factor is passed then the start radius and outer radius of a particular source will be used to solve
#     for the number of annuli which should be generated. However if a number of annuli is passed (through num_ann),
#     then this function will again use the start and outer radii and solve for the growth factor instead, over-riding
#     any growth factor that may have been passed in.
#
#     This function calls single_temp_apec_profile, but doesn't expose all of the more
#     in depth variables, so if you want more control then use single_temp_apec_profile directly. The projected
#     temperature profiles which are generated are added to their source's storage structure.
#
#     :param GalaxyCluster/ClusterSample sources: An individual or sample of sources to measure projected
#         temperature profiles for.
#     :param str/Quantity outer_radii: The name or value of the outer radius to use for the generation of
#         the spectra (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
#         'region' is chosen (to use the regions in region files), then any inner radius will be ignored. If you are
#         generating for multiple sources then you can also pass a Quantity with one entry per source.
#     :param float growth_factor: The factor by which the outer radius of the Nth annulus should be larger than
#         the outer radius of the N-1th annulus. This will be over-ridden by a re-calculated value if a value
#         is passed to num_ann.
#     :param Quantity start_radius: The radius of the innermost circular annulus, the default is 20 arcseconds, which
#         was chosen to try and avoid PSF effects.
#     :param int num_ann: The number of annuli which should be used, default is None, in which case the value will be
#         calculated using the growth factor, outer radius, and start radius. If this parameter is passed then
#         growth_factor will be overridden by a recalculated value.
#     :param bool group_spec: A boolean flag that sets whether generated spectra are grouped or not.
#     :param float min_counts: If generating a grouped spectrum, this is the minimum number of counts per channel.
#         To disable minimum counts set this parameter to None.
#     :param float min_sn: If generating a grouped spectrum, this is the minimum signal to noise in each channel.
#         To disable minimum signal to noise set this parameter to None.
#     :param float over_sample: The minimum energy resolution for each group, set to None to disable. e.g. if
#         over_sample=3 then the minimum width of a group is 1/3 of the resolution FWHM at that energy.
#     :param bool one_rmf: This flag tells the method whether it should only generate one RMF for a particular
#         ObsID-instrument combination - this is much faster in some circumstances, however the RMF does depend
#         slightly on position on the detector.
#     :param int num_cores: The number of cores to use (if running locally), default is set to 90% of available.
#     """
#
#     raise NotImplementedError("This doesn't work yet because I got bored")
#
#     if outer_radii != 'region':
#         inn_rad_vals, out_rad_vals = region_setup(sources, outer_radii, Quantity(0, 'arcsec'), True, '')[1:]
#     else:
#         raise NotImplementedError("I don't currently support fitting region spectra")
#
#     all_rads = []
#     for src_ind, src in enumerate(sources):
#         cur_start = src.convert_radius(start_radius, 'arcsec')
#         if num_ann is None:
#             cur_num_ann = int(np.ceil(np.log(out_rad_vals[src_ind].to('arcsec').value / cur_start.value)
#                                       / np.log(growth_factor)))
#             cur_growth_factor = growth_factor
#         else:
#             cur_growth_factor = np.power(out_rad_vals[src_ind].to('arcsec').value / cur_start.value, 1 / num_ann)
#             cur_num_ann = num_ann
#
#         rads = [cur_start.value]
#         rads += [cur_start.value * ann_ind * cur_growth_factor for ann_ind in range(1, cur_num_ann + 1)]
#
#     single_temp_apec_profile(sources, all_rads, group_spec=group_spec, min_counts=min_counts, min_sn=min_sn,
#                              over_sample=over_sample, one_rmf=one_rmf, num_cores=num_cores)
