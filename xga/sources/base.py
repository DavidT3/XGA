#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 11/20/26, 1:21 PM. Copyright (c) The Contributors.
"""
This module implements the central class for XGA's 'source-based paradigm', BaseSource, as well as the less featured
but more generic NullSource. All the central logic for setting up, interacting with, and re-loading XGA sources
is set up here.
"""

import gc
import os
import pickle
from contextlib import chdir as ctxlib_chdir
from copy import deepcopy
from glob import glob
from shutil import copyfile, move
from typing import Annotated, Any, Literal, no_type_check, overload
from warnings import simplefilter, warn

import numpy as np
import pandas as pd
from astropy import wcs
from astropy.coordinates import SkyCoord
from astropy.cosmology import Cosmology
from astropy.units import Quantity, Unit, UnitBase, UnitConversionError, deg
from fitsio import FITS
from numpy import ndarray
from numpy.typing import NDArray
from regions import (
    CirclePixelRegion,
    CircleSkyRegion,
    EllipsePixelRegion,
    EllipseSkyRegion,
    PixelRegion,
    Region,
    Regions,
    SkyRegion,
)

from xga.exceptions import (
    FitConfNotAssociatedError,
    ModelNotAssociatedError,
    MultipleMatchError,
    NoProductAvailableError,
    NotAssociatedError,
    NotSampleMemberError,
    NoValidObservationsError,
    ParameterNotAssociatedError,
    PeakConvergenceFailedError,
    ProductNotUsableError,
    TelescopeNotAssociatedError,
    XGADeveloperError,
)
from xga.imagetools.misc import pix_deg_scale, sky_deg_scale
from xga.imagetools.profile import annular_mask
from xga.products import (
    PROD_MAP,
    AnnularSpectra,
    BaseAggregateProduct,
    BaseProduct,
    BaseProfile1D,
    EventList,
    ExpMap,
    Image,
    PSFGrid,
    RateMap,
    Spectrum,
)
from xga.products.download import download_products
from xga.products.housekeeping import BadPixels, MissionAttitude, MissionMask
from xga.products.lightcurve import AggregateLightCurve, LightCurve
from xga.sourcetools import ang_to_rad, nh_lookup, rad_to_ang, separation_match
from xga.sourcetools.match import _dist_from_source, census_match
from xga.sourcetools.misc import coord_to_name
from xga.utils import (
    ALLOWED_INST,
    ALLOWED_PRODUCTS,
    COMBINED_INSTS,
    DEFAULT_COSMO,
    OBS_ID_REGEX,
    OUTPUT,
    PRETTY_TELESCOPE_NAMES,
    RAD_MATCH_PRECISION,
    ROOT_DIR_FS,
    SRC_REGION_COLOURS,
    check_telescope_choices,
    dict_search,
    obs_id_test,
    xga_conf,
    xmm_det,
    xmm_sky,
)

# TODO RESTORE THIS WHEN DAXA'S BODGY OVERRIDING OF XGA BLACKLIST CENSUS ETC. HAS
#  BEEN CHANGED SO THAT IT USES THE NEW REINIT XGA METHOD - BLACKLIST IS NOW
#  IMPORTED INSIDE BASESOURCE, SO THAT WHEN DAXA OVERWRITES THE BLACKLIST VARIABLE NAME
#  IN THIS FILE, THAT DOESN'T HAVE ANY EFFECT
# BLACKLIST,

# This disables an annoying astropy warning that pops up all the time with XMM images
# Don't know if I should do this really
simplefilter("ignore", wcs.FITSFixedWarning)


class BaseSource:
    """
    The overlord of all XGA classes, the superclass for all source classes. This contains a huge amount of
    functionality upon which the rest of XGA is built, including selecting observations, reading in data products,
    and storing newly created data products. Base functionality is included, but this type of source shouldn't
    often need to be instantiated by a user.

    :param float ra: The right ascension (in degrees) of the source.
    :param float dec: The declination (in degrees) of the source.
    :param float redshift: The redshift of the source, default is None. Not supplying a redshift means that
        proper distance units such as kpc cannot be used.
    :param str name: The name of the source, default is None in which case a name will be assembled from the
        coordinates given.
    :param Cosmology cosmology: An astropy cosmology object to use for analysis of this source, default is a
        concordance flat LambdaCDM model.
    :param bool load_products: Should existing XGA generated products for this source be loaded in, default
        is True.
    :param bool load_fits: Should existing XSPEC fits for this source be loaded in, will only work if
        load_products is True. Default is False.
    :param bool in_sample: A boolean argument that tells the source whether it is part of a sample or not, setting
        to True suppresses some warnings so that they can be displayed at the end of the sample progress bar. Default
        is False. User should only set to True to remove warnings.
    :param str/List[str] telescope: The telescope(s) to be used in analyses of the source. If specified here, and
        set up with this installation of XGA, then relevant data (if it exists) will be located and used. The
        default is None, in which case all available telescopes will be used. The user can pass a single name
        (see xga.TELESCOPES for a list of supported telescopes, and xga.USABLE for a list of currently usable
        telescopes), or a list of telescope names.
    :param List[str] sel_null_obs: If a NullSource is being declared, this argument controls the ObsIDs that are to
        be selected, in any other circumstances it has no effect. This argument should either be None (in which
        case all ObsIDs will be eligible) or a list of ObsIDs.
    :param Union[Quantity, dict] search_distance: The radius to search for observations within, the default
        is None in which case standard search distances for different telescopes are used. The user may pass a
        single Quantity to use for all telescopes, a dictionary with keys corresponding to ALL or SOME of the
        telescopes specified by the 'telescope' argument. In the case where only SOME of the telescopes are
        specified in a distance dictionary, the default XGA values will be used for any that are missing.
    :param bool null_load_products: Controls whether the image and exposure maps that may be specified in the
        configuration file are loaded. This can cause slow-down with very large NullSources, so by default is
        set to False.
    :param float back_inn_rad_factor: This factor is multiplied by an analysis region radius, and gives the inner
            radius for the background region. Default is 1.05.
    :param float back_out_rad_factor: This factor is multiplied by an analysis region radius, and gives the outer
        radius for the background region. Default is 1.5.
    :param bool load_regions: Whether this BaseSource should load in region files corresponding to the associated
        ObsIDs or not. Default is True.
    :param bool load_spectra: Whether this BaseSource should load in previously generated spectra, which can be
        time-consuming. This adds more nuance to the 'load_products' argument. If 'load_products' is False, then
        this will also be treated as False. If 'load_products' is True and this is False, then images, exposure
        maps, and lightcurves will be loaded, but spectra will not. Default is True.
    :param bool load_profiles: Whether existing profiles should be loaded from disk.
    """

    def __init__(
        self,
        ra: float,
        dec: float,
        redshift: float | None = None,
        name: str | None = None,
        cosmology: Cosmology = DEFAULT_COSMO,
        load_products: bool = True,
        load_fits: bool = False,
        in_sample: bool = False,
        telescope: str | list[str] | None = None,
        search_distance: Quantity | dict | None = None,
        sel_null_obs: list[str] | dict[str, list[str]] | None = None,
        null_load_products: bool = False,
        back_inn_rad_factor: float = 1.05,
        back_out_rad_factor: float = 1.5,
        load_regions: bool = True,
        load_spectra: bool = True,
        load_profiles: bool = True,
    ) -> None:
        """
        The init method for the BaseSource, the most general type of XGA source which acts as a superclass for all
        others. The overlord of all XGA classes, the superclass for all source classes. This contains a huge amount of
        functionality upon which the rest of XGA is built, including selecting observations, reading in data products,
        and storing newly created data products. Base functionality is included, but this type of source shouldn't
        often need to be instantiated by a user.

        :param float ra: The right ascension (in degrees) of the source.
        :param float dec: The declination (in degrees) of the source.
        :param float redshift: The redshift of the source, default is None. Not supplying a redshift means that
            proper distance units such as kpc cannot be used.
        :param str name: The name of the source, default is None in which case a name will be assembled from the
            coordinates given.
        :param Cosmology cosmology: An astropy cosmology object to use for analysis of this source, default is a
            concordance flat LambdaCDM model.
        :param bool load_products: Should existing XGA generated products for this source be loaded in, default
            is True.
        :param bool load_fits: Should existing XSPEC fits for this source be loaded in, will only work if
            load_products is True. Default is False.
        :param bool in_sample: A boolean argument that tells the source whether it is part of a sample or
            not, setting to True suppresses some warnings so that they can be displayed at the end of the sample
            progress bar. Default is False. User should only set to True to remove warnings.
        :param str/List[str] telescope: The telescope(s) to be used in analyses of the source. If specified here, and
            set up with this installation of XGA, then relevant data (if it exists) will be located and used. The
            default is None, in which case all available telescopes will be used. The user can pass a single name
            (see xga.TELESCOPES for a list of supported telescopes, and xga.USABLE for a list of currently usable
            telescopes), or a list of telescope names.
        :param Union[Quantity, dict] search_distance: The radius to search for observations within, the default
            is None in which case standard search distances for different telescopes are used. The user may pass a
            single Quantity to use for all telescopes, a dictionary with keys corresponding to ALL or SOME of the
            telescopes specified by the 'telescope' argument. In the case where only SOME of the telescopes are
            specified in a distance dictionary, the default XGA values will be used for any that are missing.
        :param List[str] sel_null_obs: If a NullSource is being declared, this argument controls the ObsIDs that are to
            be selected, in any other circumstances it has no effect. This argument should either be None (in which
            case all ObsIDs will be eligible) or a list of ObsIDs.
        :param bool null_load_products: Controls whether the image and exposure maps that may be specified in the
            configuration file are loaded. This can cause slow-down with very large NullSources, so by default is
            set to False.
        :param float back_inn_rad_factor: This factor is multiplied by an analysis region radius, and gives the inner
            radius for the background region. Default is 1.05.
        :param float back_out_rad_factor: This factor is multiplied by an analysis region radius, and gives the outer
            radius for the background region. Default is 1.5.
        :param bool load_regions: Whether this BaseSource should load in region files corresponding to the associated
            ObsIDs or not. Default is True.
        :param bool load_spectra: Whether this BaseSource should load in previously generated spectra, which can be
            time-consuming. This adds more nuance to the 'load_products' argument. If 'load_products' is False, then
            this will also be treated as False. If 'load_products' is True and this is False, then images, exposure
            maps, and lightcurves will be loaded, but spectra will not. Default is True.
        :param bool load_profiles: Whether existing profiles should be loaded from disk.
        """
        # This checks whether the overall source being declared is a NullSource - if it is that will affect the
        #  behaviour of this init in some significant ways
        if type(self) is NullSource:
            # In this case a NullSource is being declared - won't be that common as specific source classes
            #  are far more useful
            null_source = True
        else:
            # This will be the case in the vast majority of cases
            null_source = False

        # If load_spectra is True and load_products is False, then load_products overrides it
        if load_spectra and not load_products:
            load_spectra = False

        # This tells the source that it is a part of a sample, which we will check to see whether to
        #  suppress (i.e. store in an attribute rather than display) warnings
        self._samp_member = in_sample
        # This is what the warnings (or warning codes) are stored in instead, so an external process working on the
        #  sample (or in the sample init) can look up what warnings are there.
        self._supp_warn = []

        # This sets up the user-defined coordinate attribute
        self._ra_dec = np.array([ra, dec])
        if name is not None:
            # We don't be liking spaces in source names, we also don't like underscores
            self._name = name.replace(" ", "").replace("_", "-")
            if len(self._name) == 0 or not all(c.isascii() and (c.isalnum() or c in "+-.") for c in self._name):
                raise ValueError(
                    f"The source name '{name}' contains disallowed characters (such as brackets, em-dashes/en-dashes, "
                    f"or other special characters). Only ASCII alphanumeric characters, spaces, underscores, '+', "
                    f"'-', and '.' are permitted."
                )
        else:
            self._name = coord_to_name(self.ra_dec)

        # ---------------------------------- Identifying relevant data ----------------------------------
        # An initial, very specific, check is required to minimize headaches with sources along the eRASS DE:RU
        #  border. We'll ensure that the user defined coordinates are actually in the eRASS:DE footprint, as
        #  eRASS-DR1 initial software generates exposure maps that include IKI regions, which can falsely lead
        #  us to believe that there are data we can use
        # The separation_match function does call this, but we need a validated list of telescopes right now
        #  unfortunately - the position check will just remove eRASS from consideration if the source doesn't pass
        telescope = check_telescope_choices(telescope)

        if "erass" in telescope:
            # Convert the RA-DEC UDC into a galactic lat-long
            gal_udc = SkyCoord(ra, dec, frame="fk5", unit="deg").galactic
            # Then check the galactic coordinate against these boundary conditions to determine if
            #  the UDC is within the eRASS DR1 footprint or not
            if not (gal_udc.l > Quantity(179.94423568, "deg") and gal_udc.b <= Quantity(359.94423568, "deg")):
                # Failing this condition means we won't even look for eRASS data for this source
                telescope = [t for t in telescope if t != "erass"]

                # And we have to check that there is at least one telescope remaining, otherwise we'll get some
                #  quite strange errors later on!
                if len(telescope) == 0:
                    raise NoValidObservationsError(
                        f"Source {self.name} is outside the eRASS1:DE "
                        "footprint, and no other telescopes "
                        "were specified."
                    )

                # We also have to change the search_distance argument to match
                if search_distance is not None and "erass" in search_distance:
                    search_distance = {t: sd for t, sd in search_distance.items() if t != "erass"}
                    # And if we've actually removed all the entries, we set the search_distance to None
                    if len(search_distance) == 0:
                        search_distance = None

        # We use the separation match function to find data relevant to this source, searching within a
        #  telescope dependant radius. This function also validates the input given for 'telescope'. If
        #  no named telescopes are valid, or no data is found, then an error is thrown.
        # The returns are dictionaries, where the key is the telescope name. The values are dataframes of
        #  matching ObsIDs (for the first return, matches), or completely blacklisted (observations with SOME
        #  blacklisted instruments aren't included in this) ObsIDs (the second return).
        if not null_source:
            matches, excluded = separation_match(
                ra, dec, search_distance, telescope, show_warnings=False if in_sample else True
            )
        else:
            # If we are declaring a NullSource, then the RA and Dec are going to be NaN - and we want to use the
            #  entire census of the telescopes specified by the user
            matches, excluded = census_match(telescope, sel_null_obs)
        if not isinstance(matches, dict) or not isinstance(excluded, dict):
            raise XGADeveloperError("Single-coordinate match must return dictionaries.")

        from ..utils import BLACKLIST

        # Observations that seem like they can be used are stored in this dictionary - though some of them may be
        #  removed later after some checks. The top level keys will be telescopes
        obs: dict[str, dict] = {}
        # This will store information on the observations that were never included in analysis (so it's distinct from
        #  the disassociated_obs information) - I don't know if this is the solution I'll stick with, but it'll do
        blacklisted_obs: dict[str, dict] = {}
        # Each telescope will have a key in this dictionary, even if there were no observations that were excluded
        for tel in excluded:
            # Add empty dictionary entries for the current telescope, both for the observations and the blacklisted
            #  observations dictionaries
            #  (the _ prefix on row_ind tells our code linter that this variable isn't used, but that it is okay).
            obs[tel] = {}
            blacklisted_obs[tel] = {}
            for _row_ind, row in excluded[tel].iterrows():
                # Just blacklist all instruments for that telescope for that ObsID because for an ObsID to be in
                #  the excluded return from separation_match this has to be the case
                blacklisted_obs[tel][row["ObsID"]] = ALLOWED_INST[tel]

            # We can safely use the 'tel' from the keys of 'excluded' to access 'matches' as well, because they
            #  will both have entries regardless of whether there is any data associated with them
            #  (the _ prefix on row_ind tells our code linter that this variable isn't used, but that it is okay).
            for _row_ind, row in matches[tel].iterrows():
                # It is possible to blacklist only SOME of the instruments for a given ObsID, in which case that
                #  ObsID would not appear in the 'excluded' dictionary's dataframes. As such we will check each
                #  ObsID to see whether we need to add SOME of the instruments to the blacklisted observations
                #  attribute that we started further up
                if row["ObsID"] in BLACKLIST[tel]["ObsID"].values:
                    # Extract the exact row of the current telescope's blacklist that is relevant to the current
                    #  ObsID
                    bl_row = BLACKLIST[tel][BLACKLIST[tel]["ObsID"] == row["ObsID"]].iloc[0]
                    # Find the instruments that we need to exclude because the 'EXCLUDE_{INST}' column was marked True
                    excl_inst = [
                        col.split("_")[-1].lower() for col in BLACKLIST[tel].columns if "EXCLUDE" in col and bl_row[col]
                    ]
                    # Add the partially excluded observation to the blacklist, with the excluded instrument
                    blacklisted_obs[tel][row["ObsID"]] = excl_inst

                # This vaguely unpleasant looking list comprehension is actually simple - it locates the columns of
                #  the match dataframe that tell us whether the CENSUS for this telescope says we should use the
                #  different instruments of an observation. If the CENSUS says yes for the current ObsID (row['ObsID']),
                #  and that particular ObsID-instrument has not appeared in the blacklist, then it gets added to the
                #  list which will be included in the 'obs' dictionary under the current telescope and ObsID
                acc_insts = [
                    col.split("_")[-1].lower()
                    for col in matches[tel].columns
                    if "USE" in col
                    and row[col]
                    and (
                        row["ObsID"] not in blacklisted_obs[tel]
                        or col.split("_")[-1].lower() not in blacklisted_obs[tel][row["ObsID"]]
                    )
                ]
                # We check that there are actually some instruments that got past the above checks, and if yes then
                #  we add an entry to the obs dictionary
                if len(acc_insts) != 0:
                    obs[tel][row["ObsID"]] = acc_insts

        # Perform a check to make sure that there are some observations left after the usable (from CENSUS) and
        #  blacklist checks have been performed
        cur_obs_nums = {tel: len(obs[tel]) for tel in obs}
        if sum(cur_obs_nums.values()) == 0:
            raise NoValidObservationsError(
                "All {t} observations identified for {s} are either unusable or blacklisted.".format(
                    s=self.name, t=", ".join(list(obs.keys()))
                )
            )
        # In this case one of the telescopes has no observations that are relevant, so we must remove the key
        #  in 'obs' that refers to it
        elif 0 in cur_obs_nums.values():
            new_obs = {tel: obs[tel] for tel, num in cur_obs_nums.items() if num != 0}
            obs = new_obs

        # If this is a null source declaration then there is absolutely no point loading region files - as such we
        #  pass this to self._initial_products, and it will set all region paths to None, which we know the subsequent
        #  region-based methods of BaseSource can handle
        if null_source:
            # We're overriding the passed value here
            load_regions = False
        else:
            # Load regions has been passed in, so we'll just use whatever has been specified
            null_load_products = True

        # Now we run the method which takes those initially identified observations and goes looking for their
        #  actual event list/image/expmap/region files - those initial products are loaded into XGA products
        self._products, region_dict = self._initial_products(obs, load_regions, null_load_products)

        # Identify any observations or instruments that were removed because their event lists (or required
        #  housekeeping files) could not be read in successfully. This comparison is performed before pruning
        #  empty telescope keys from self._products so that a telescope where all observations failed to load
        #  still has its key present in self._products for the lookup. Note that for COMBINED_INSTS telescopes
        #  (e.g. eROSITA/eRASS), _initial_products has already populated empty placeholder dicts for each
        #  individual instrument of every surviving ObsID, so valid observations will not be falsely flagged.
        removed_obs = {
            t: {
                o: [i for i in obs[t][o] if o not in self._products[t] or i not in self._products[t][o]] for o in obs[t]
            }
            for t in obs
        }
        # Clean up the dictionary so it only contains entries that actually have removed instruments
        removed_obs = {t: {o: i for o, i in removed_obs[t].items() if len(i) != 0} for t in removed_obs}
        removed_obs = {t: o for t, o in removed_obs.items() if len(o) != 0}

        # Cut out any mention of a telescope with no loaded observations from both the product and region dicts
        self._products = {tel: prods for tel, prods in self._products.items() if len(prods) != 0}
        region_dict = {tel: region_dict[tel] for tel in self._products}

        # Check that at least one observation across the matched telescopes has valid products loaded
        if len(self._products) == 0:
            raise NoValidObservationsError(
                "None of the {t} observations identified for this {s} have valid event "
                "lists associated with them.".format(s=self.name, t=", ".join(list(obs.keys())))
            )

        # If there are any removed observations/instruments, we raise a warning
        if len(removed_obs) != 0:
            # We construct a message to warn the user
            warn_msg = "The following observations/instruments could not be read in and have been removed: "
            # This nested join formats the dictionary into Telescope: ObsID(inst1, inst2); ...
            warn_msg += "; ".join(
                [
                    "{t}: {o}".format(
                        t=t, o=", ".join(["{o}({i})".format(o=o, i=", ".join(i)) for o, i in removed_obs[t].items()])
                    )
                    for t in removed_obs
                ]
            )
            if not self._samp_member:
                warn(warn_msg, stacklevel=2)
            else:
                self._supp_warn.append(warn_msg)

        # We now have the final set of initial observations, so we'll store them in an attribute. They may change, as
        #  other source classes have different cleaning steps, but any observations will be removed through the
        #  'disassociation' mechanism.
        # NOTE that this attribute has changed considerably since the pre-multi mission version of XGA, as the
        #  instruments attribute has been consolidated into it - plus there is an extra level for telescope names.
        #  Because _initial_products already populates individual instrument keys for COMBINED_INSTS telescopes on
        #  all surviving ObsIDs, we can extract every non-'combined' key present in self._products[t][o], while
        #  retaining a defensive non-empty dict check for non-COMBINED_INSTS telescopes (where each instrument entry
        #  must contain at least its event list).
        self._obs = {
            t: {
                o: [
                    i
                    for i in self._products[t][o]
                    if i != "combined" and (COMBINED_INSTS[t] or len(self._products[t][o][i]) != 0)
                ]
                for o in self._products[t]
            }
            for t in self._products
        }

        # Set the blacklisted observation attribute with our dictionary - if all has gone well then this will be a
        #  dictionary of empty dictionaries
        self._blacklisted_obs = blacklisted_obs

        # Pre-multimission XGA had an attribute that described whether a particular observation was 'on-axis' or
        #  not, but that has less relevance for an all-sky survey (which we intend to support). Now we will
        #  store the separation of the centre of each ObsID region from the user defined coordinate
        self._obs_sep = {
            tel: {
                o: Quantity(matches[tel][matches[tel]["ObsID"] == o].iloc[0]["dist"], "deg") for o in self.obs_ids[tel]
            }
            for tel in self.obs_ids
        }
        # -----------------------------------------------------------------------------------------------

        # ---------------------------------- Creating directory structure ----------------------------------
        # This will ensure that the directories in the output directory (default is xga_output, but it can be set
        #  by the user) necessary to store the XGA output products have been created.

        # If the old way (i.e. when XGA was just for XMM) of structuring the output directory has been detected, then
        #  we need to rename and move things to make it compatible - there will eventually be XSPEC and combined
        #  directories at this level again, but that will only be once we start doing combined telescope analyses
        #  and that is a long way off
        if os.path.exists(OUTPUT) and "combined" in os.listdir(OUTPUT):
            # This is the directory to move the content to - we know that we need to move to a directory named XMM
            #  because that is the only telescope that XGA supported previously
            xmm_dir = OUTPUT + "xmm/"
            # Make sure that directory has been created - don't check to see if it already exists because there
            #  shouldn't be any way that it could already exist
            os.makedirs(xmm_dir)
            # Move the directories we know exist
            move(OUTPUT + "/combined", xmm_dir + "combined")
            move(OUTPUT + "/profiles", xmm_dir + "profiles")
            move(OUTPUT + "/regions", xmm_dir + "regions")

            # Reads out the current contents of the OUTPUT dir - mostly useful to get a list of ObsID directories
            #  to move
            contents = os.listdir(OUTPUT)
            # I think it is possible for XSPEC not to exist - though honestly I don't remember - either way we
            #  just check to see if it is there
            if "XSPEC" in contents:
                move(OUTPUT + "/XSPEC", xmm_dir + "XSPEC")
            # Finally we iterate through the remaining directories, using a regex checker for XMM ObsIDs to see
            #  which match the pattern
            for oi_cand in contents:
                if obs_id_test("xmm", oi_cand):
                    move(OUTPUT + "/" + oi_cand, OUTPUT + f"xmm/{oi_cand}")

        # This part of the init sets up the directory structure in the output directory specified in the
        #  configuration file. Some of this was in xga.utils in a past version of XGA, and a lot of this is now
        #  more resilient to things like inventory files being deleted
        for tel in self.obs_ids:
            # By iterating through self.obs_ids we can create the directories only for those telescopes/ObsIDs that
            #  are relevant to the current source.
            # This is the current telescope's output path
            cur_pth = OUTPUT + tel + "/"
            # Iterate through the relevant ObsIDs, if they don't have a directory then make one. These are for
            #  products generated by XGA to be stored in, they also get an inventory file to store information
            #  about them - largely because some of the informative file names I was using were longer than
            #  256 characters which my OS does not support
            for oi in self.obs_ids[tel]:
                # Make a directory for the current ObsID, if it doesn't already exist
                os.makedirs(os.path.join(cur_pth, oi), exist_ok=True)

                # We also make an inventory file for each ObsID inventory, if we can't find a pre-existing one
                if not os.path.exists(cur_pth + f"/{oi}/inventory.csv"):
                    with open(cur_pth + f"/{oi}/inventory.csv", "w") as inven:
                        inven.writelines(["file_name,obs_id,inst,info_key,src_name,type"])

            # Now we follow the same process but for the profiles, and their inventory
            os.makedirs(os.path.join(cur_pth, "profiles", self.name), exist_ok=True)
            if not os.path.exists(cur_pth + f"profiles/{self.name}/inventory.csv"):
                with open(cur_pth + f"/profiles/{self.name}/inventory.csv", "w") as inven:
                    inven.writelines(["file_name,obs_ids,insts,info_key,src_name,type"])

            # The XSPEC directory (there is currently no inventory file)
            os.makedirs(os.path.join(cur_pth, "XSPEC"), exist_ok=True)

            # The combined ObsID directory (does have an inventory)
            os.makedirs(os.path.join(cur_pth, "combined"), exist_ok=True)
            # And create an inventory file for that directory
            if not os.path.exists(cur_pth + "/combined/inventory.csv"):
                with open(cur_pth + "/combined/inventory.csv", "w") as inven:
                    inven.writelines(["file_name,obs_ids,insts,info_key,src_name,type"])

            # The custom regions file directory
            os.makedirs(os.path.join(cur_pth, "regions", self.name), exist_ok=True)
            # We now create a directory for custom region files for the source to be stored in
            if not os.path.exists(cur_pth + f"/regions/{self.name}/{self.name}_custom.reg"):
                # And a start to the custom file itself, with white (custom source) as the default colour
                with open(cur_pth + f"/regions/{self.name}/{self.name}_custom.reg", "w") as reggo:
                    reggo.write("global color=white\n")
        # --------------------------------------------------------------------------------------------------

        # ---------------------------------- Loading initial region lists ----------------------------------
        # This method takes our vetted (as in we've checked that region files exist) set of region files,
        #  loads them in and starts actually getting the region objects where they need to be for this source
        self._initial_regions, self._initial_region_matches = self._load_regions(region_dict)
        # --------------------------------------------------------------------------------------------------

        # ---------------------------------- Setting up general attributes ---------------------------------
        # The nh_lookup function returns average and weighted average values, so just take the first. If this is a
        #  BaseSource and part of a sample then we're going to avoid the call to nh_lookup, for efficiency
        if in_sample and type(self) is BaseSource:
            self._nH = Quantity(np.nan, "cm^-2")
        else:
            self._nH = nh_lookup(self.ra_dec)[0]

        if redshift is not None and redshift <= 0:
            raise ValueError(
                "Source redshift must be greater than zero; pass redshift=None for sources without a known redshift."
            )
        self._redshift = redshift
        self._cosmo = cosmology
        if redshift is not None:
            self._lum_dist = self._cosmo.luminosity_distance(self._redshift)
            self._ang_diam_dist = self._cosmo.angular_diameter_distance(self._redshift)
        else:
            self._lum_dist = None
            self._ang_diam_dist = None

        # This is a queue for products to be generated for this source, will be a numpy array in practise.
        # Items in the same row will all be generated in parallel, whereas items in the same column will
        # be combined into a command stack and run in order.
        self.queue: np.ndarray | None = None
        # Another attribute destined to be an array, will contain the output type of each command submitted to
        # the queue array.
        self.queue_type: np.ndarray | None = None
        # This contains an array of the paths of the final output of each command in the queue
        self.queue_path: np.ndarray | None = None
        # This contains an array of the extra information needed to instantiate class
        # after the SAS command has run
        self.queue_extra_info: np.ndarray | None = None
        # Defining this here, although it won't be set to a boolean value in this superclass
        self._detected: dict = {}
        # This block defines various dictionaries that are used in the sub source classes, when context allows
        # us to find matching source regions.
        self._regions: dict[str, dict[str, Region | None]] = {}
        self._other_regions: dict[str, dict[str, list[Region]]] = {}
        self._alt_match_regions: dict[str, dict[str, list[Region]]] = {}
        # This dictionary is used to store the masks generated to remove contaminating sources from XGA images and
        #  ratemaps, in order to perform photometric analyses. We used to generate masks for all ObsIDs during
        #  definition of an Extended or Point source, regardless of whether they would be used or not, but this
        #  behaviour was altered when eROSITA support was added, due to the time-cost of generating masks for
        #  all the detected sources in an eROSITA ObsID.
        self._interloper_masks: dict[str, dict[str, dict]] = {
            tel: {o: {} for o in self.obs_ids[tel] + ["combined"]} for tel in self.telescopes
        }

        # Set up an attribute where a default central coordinate will live
        self._default_coord = self.ra_dec

        # Initialisation of fit result attributes
        self._fit_results: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._test_stat: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._fit_stat: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._dof: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._total_count_rate: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._total_exp: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._luminosities: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._abs_luminosities: dict[str, dict] = {tel: {} for tel in self.telescopes}
        self._failed_fits: dict[str, dict] = {tel: {} for tel in self.telescopes}

        # Initialisation of attributes related to Extended and GalaxyCluster sources
        # Initialisation of allowed overdensity radii as None
        if not hasattr(self, "r200"):
            self._r200 = None
        if not hasattr(self, "r500"):
            self._r500 = None
        if not hasattr(self, "r2500"):
            self._r2500 = None
        # Also adding a radius dictionary attribute
        if not hasattr(self, "_radii"):
            self._radii: dict[str, Quantity] = {}
        # Initialisation of cluster observables as None
        self._richness: float | Quantity | None = None
        self._richness_err: float | Quantity | None = None

        self._wl_mass: Quantity | None = None
        self._wl_mass_err: Quantity | None = None

        self._peak_lo_en = Quantity(0.5, "keV")
        self._peak_hi_en = Quantity(2.0, "keV")
        # Peaks don't really have any meaning for the BaseSource class, but we initialize the variable here anyway.
        self._use_peak: bool = True
        # Here we set up storage structures for peak coordinates - though they may never be filled.
        self._peaks: dict[str, dict[str, Any]] = {tel: {o: {} for o in self.obs_ids[tel]} for tel in self.telescopes}
        self._peaks_near_edge: dict[str, dict[str, dict | None]] = {
            tel: {o: {} for o in self.obs_ids[tel]} for tel in self.telescopes
        }
        for tel in self.telescopes:
            self._peaks[tel]["combined"] = None
            self._peaks_near_edge[tel]["combined"] = None

        self._chosen_peak_cluster: dict = {}
        self._other_peak_clusters: dict = {}

        # Here we deal with the user defined background region, if an annulus surrounding the source is
        #  to be used. First though, we check whether that the outer radius factor is larger than the inner radius
        #  factor.
        if back_out_rad_factor <= back_inn_rad_factor:
            raise ValueError(
                "The 'back_out_rad_factor' argument must be larger than the 'back_inn_rad_factor' argument."
            )
        self._back_inn_factor = back_inn_rad_factor
        self._back_out_factor = back_out_rad_factor

        # These attributes pertain to the cleaning of observations (as in disassociating them from the source if
        #  they don't include enough of the object we care about).
        self._disassociated = False
        self._disassociated_obs: dict = {}
        # ---------------------------------------------------------------------------------------------------

        # If there is an existing XGA output directory, then it makes sense to search for products that XGA
        #  may have already generated and load them in - saves us wasting time making them again.
        # The user does have control over whether this happens or not though.
        # This goes at the end of init to make sure everything necessary has been declared
        if os.path.exists(OUTPUT) and load_products:
            # This is meant to help with performance, rather than LOTS of repeated garbage
            #  collection calls during product loading, there will just be one at the end
            gc.disable()
            self._existing_xga_products(load_fits, load_spectra, load_profiles)
            # We turn GC back on, and then call it
            gc.enable()
            gc.collect()

        # Now going to save load_fits in an attribute, just because if the observation is cleaned we need to
        #  run _existing_xga_products again, same for load_products
        self._load_fits = load_fits
        self._load_products = load_products
        self._load_spectra = load_spectra
        self._load_profiles = load_profiles

    # Firstly, we have all the properties
    @property
    def ra_dec(self) -> Quantity:
        """
        A getter for the original ra and dec entered by the user.

        :return: The ra-dec coordinates entered by the user when the source was first defined
        :rtype: Quantity
        """
        # Easier for it be internally kept as a numpy array, but I want the user to have astropy coordinates
        return Quantity(self._ra_dec, "deg")

    @property
    def default_coord(self) -> Quantity:
        """
        A getter for the default analysis coordinate of this source.

        :return: An Astropy quantity containing the default analysis coordinate.
        :rtype: Quantity
        """
        return self._default_coord

    @default_coord.setter
    def default_coord(self, new_coord: Quantity) -> None:
        """
        Setter for the default analysis coordinate of this source.

        :param Quantity new_coord: The new default coordinate.
        """
        if not new_coord.unit.is_equivalent("deg"):
            raise UnitConversionError("The new coordinate must be in degrees")
        else:
            new_coord = new_coord.to("deg")

        self._default_coord = new_coord

    @property
    def instruments(self) -> dict:
        """
        A property of a source that details which instruments have valid data for which observations of
        which telescopes.

        :return: A dictionary where the top level keys are telescopes, the lower level keys are ObsIDs, and
            their values are lists of valid instruments.
        :rtype: Dict
        """
        return self._obs

    @property
    def obs_ids(self) -> dict:
        """
        Property getter for ObsIDs associated with this source that are confirmed to have events files. This
        provides the ObsIDs and the telescopes that they are associated with.

        :return: A dictionary where the keys are telescope names and the values are lists of ObsIDs
        :rtype: Dict
        """
        return {t: list(self._obs[t].keys()) for t in self._obs}

    @property
    def telescopes(self) -> list[str]:
        """
        Property getter for telescopes that are associated with this source.

        :return: A list of telescope names with valid data related to this source.
        :rtype: List[str]
        """
        return list(self._obs.keys())

    @property
    def obs_modes(self) -> dict[str, dict[str, dict[str, dict[str, str | None]]]]:
        """
        Property returning a nested dictionary (structured by telescope, ObsID, and instrument) containing the
        OBS_MODE, DATAMODE, and SUBMODE FITS header values from the associated EventList products. If a header
        key is not present for a given event list, its value in the dictionary will be None.

        :return: Nested dictionary of observation modes organized as
            {telescope: {obs_id: {instrument: {'OBS_MODE': ..., 'DATAMODE': ..., 'SUBMODE': ...}}}}.
        :rtype: dict
        """
        # These are the three standard FITS header keywords across X-ray missions that describe the observation,
        #  data, and instrument sub-modes
        mode_keys = ("OBS_MODE", "DATAMODE", "SUBMODE")
        modes: dict[str, dict[str, dict[str, dict[str, str | None]]]] = {}

        # Iterate through every telescope, ObsID, and instrument associated with this source
        for tel in self.instruments:
            modes[tel] = {}
            for obs_id in self.instruments[tel]:
                modes[tel][obs_id] = {}
                for inst in self.instruments[tel][obs_id]:
                    # Initialise all three mode keys to None in case an event list or specific header keyword is absent
                    inst_modes: dict[str, str | None] = dict.fromkeys(mode_keys, None)
                    # Retrieve the associated EventList product; for missions where instrument event lists are stored
                    #  combined (such as eROSITA), look up the 'combined' instrument key
                    evts = self.get_products(
                        "events",
                        obs_id=obs_id,
                        inst="combined" if COMBINED_INSTS[tel] else inst,
                        telescope=tel,
                    )
                    if len(evts) > 0 and isinstance(evts[0], EventList):
                        evt = evts[0]
                        # First check the primary FITS header of the event list for each mode keyword
                        hdr = evt.header
                        for k in mode_keys:
                            if k in hdr:
                                inst_modes[k] = hdr[k]
                        # If any mode keywords were not found in the primary header, fall back to the EVENTS table
                        #  HDU header
                        if any(inst_modes[k] is None for k in mode_keys):
                            evt_hdr = evt.event_header
                            for k in mode_keys:
                                if inst_modes[k] is None and k in evt_hdr:
                                    inst_modes[k] = evt_hdr[k]
                        # Clear any cached event data from memory once the headers have been read
                        del evt.data
                    modes[tel][obs_id][inst] = inst_modes
        return modes

    @property
    def blacklisted(self) -> dict:
        """
        A property getter that returns the dictionary of telescope ObsIDs and their instruments which have been
        blacklisted, and thus not considered for use in any analysis of this source.

        :return: The dictionary of blacklisted data, top level keys are telescopes.
        :rtype: Dict
        """
        return self._blacklisted_obs

    @property
    def detected(self) -> dict:
        """
        A property getter to return if a match of the correct type has been found.

        :return: The detected dictionary attribute.
        :rtype: dict
        """
        if type(self) is BaseSource:
            raise TypeError(
                "BaseSource objects don't have the ability to define whether a source "
                "is detected or not. Only more specific source classes such as ExtendedSource, "
                "PointSource, and their child classes do."
            )
        else:
            return self._detected

    @property
    def matched_regions(self) -> dict:
        """
        Property getter for the matched regions associated with this particular source.

        :return: A dictionary of matching regions, or None if such a match has not been performed.
        :rtype: dict
        """
        return deepcopy(self._regions)

    @property
    def interloper_regions(self) -> dict[str, Any]:
        """
        Property getter for the interloper regions associated with this particular source, flattened across ObsIDs
        for each telescope.

        :return: A dictionary of flattened lists of interloper regions for each telescope.
        :rtype: dict[str, list[Region]]
        """
        return {tel: self.get_interloper_regions(tel, flattened=True) for tel in self.telescopes}

    @property
    def nH(self) -> Quantity:  # noqa: N802 (allows capital letter in the function name)
        """
        Property getter for neutral hydrogen column attribute.

        :return: Neutral hydrogen column surface density.
        :rtype: Quantity
        """
        return self._nH

    @property
    def redshift(self) -> float | None:
        """
        Property getter for the redshift of this source object.

        :return: Redshift value
        :rtype: float
        """
        return self._redshift

    @property
    def obs_separations(self) -> dict:
        """
        A property getter that returns a dictionary with the Haversine separations between the user-defined
        source coordinate and the pointing coordinate of each observation, for each telescope.

        :return: A dictionary where the top-level keys are telescope names, the lower-level keys are ObsIDs and
            the values are astropy quantities that represent the separation between the user-defined coordinate
            and the pointing coordinate of the observation.
        :rtype: dict
        """
        return self._obs_sep

    @property
    def cosmo(self) -> Cosmology:
        """
        This property returns whatever cosmology object is associated with this source object.

        :return: An astropy cosmology object specified for this source on initialization.
        :rtype: Cosmology
        """
        return self._cosmo

    @property
    def name(self) -> str:
        """
        The name of the source, either given at initialisation or generated from the user-supplied coordinates.

        :return: The name of the source.
        :rtype: str
        """
        return self._name

    @property
    def extended(self) -> bool:
        """
        Property indicating whether this source is treated as an extended X-ray source.

        :return: True if this is an extended source, False otherwise.
        :rtype: bool
        """
        return False

    @property
    def num_inst_obs(self) -> dict:
        """
        A property that returns a dictionary of the total number of each instrument for each telescope associated
        with the source. Top level keys are telescope names, lower level keys are instrument names for the telescope,
        and values are an integer count of the total number of observations for that instrument.

        :return: A dictionary of the total number of each instrument for each telescope associated with the source.
            Top level keys are telescope names, lower level keys are instrument names for the telescope, and values
            are an integer count of the total number of observations for that instrument.
        :rtype: dict
        """
        return {
            tel: {
                i: len([i for o in self.instruments[tel] if i in self.instruments[tel][o]]) for i in ALLOWED_INST[tel]
            }
            for tel in self.instruments
        }

    @property
    def disassociated(self) -> bool:
        """
        Property that describes whether this source has had ObsIDs disassociated from it.

        :return: A boolean flag, True means that ObsIDs/instruments have been removed, False means they haven't.
        :rtype: bool
        """
        return self._disassociated

    @property
    def disassociated_obs(self) -> dict:
        """
        Property that details exactly what data has been disassociated from this source, if any.

        :return: Dictionary describing which instruments of which ObsIDs have been disassociated from this source.
        :rtype: dict
        """
        return self._disassociated_obs

    @property
    def luminosity_distance(self) -> Quantity:
        """
        Tells the user the luminosity distance to the source if a redshift was supplied, if not returns None.

        :return: The luminosity distance to the source, calculated using the cosmology associated with this source.
        :rtype: Quantity
        """
        return self._lum_dist

    @property
    def angular_diameter_distance(self) -> Quantity:
        """
        Tells the user the angular diameter distance to the source if a redshift was supplied, if not returns None.

        :return: The angular diameter distance to the source, calculated using the cosmology
            associated with this source.
        :rtype: Quantity
        """
        return self._ang_diam_dist

    @property
    def all_fitted_models(self) -> list[str]:
        """
        This property cycles through all the available telescopes and fit results, and finds the unique
        names of XSPEC models that have been fitted to this source.

        :return: A list of model names.
        :rtype: List[str]
        """
        models = []
        for tel in self.telescopes:
            for s_key in self._fit_results[tel]:
                models += list(self._fit_results[tel][s_key].keys())

        return models

    @property
    def fitted_models(self) -> dict:
        """
        Property that returns the names of spectral models that have been fit to spectra associated with
        this source, for each telescope associated with this source. The return is a nested dictionary, storing
        the relevant model names for each spectrum storage key related to each telescope.

        :return: A nested dictionary with telescope names as top level keys, spectrum storage identifiers as lower
            levels keys, and lists of model names fit to the corresponding spectra as values.
        :rtype: dict
        """
        return {
            tel: {s_ident: list(self._fit_results[tel][s_ident].keys()) for s_ident in self._fit_results[tel]}
            for tel in self.telescopes
        }

    @property
    def fitted_model_configurations(self) -> dict:
        """
        Property that returns a nested dictionary with telescope names as top level keys, spectrum storage
        identifiers as mid level keys, model names as lower level keys, and lists of fit configuration
        identifiers as values.

        :return: Nested dictionary with with telescope names as top level keys, spectrum storage
            identifiers as mid level keys, model names as lower level keys, and lists of model configuration
            identifiers as values.
        :rtype: dict
        """
        return {
            tel: {
                s_ident: {m: list(self._fit_results[tel][s_ident][m].keys()) for m in self.fitted_models[tel][s_ident]}
                for s_ident in self._fit_results[tel]
            }
            for tel in self.telescopes
        }

    @property
    def fitted_model_failures(self) -> dict:
        """
        Property that returns a nested dictionary with telescope names as top level keys, spectrum storage
        identifiers as middle level keys, model names as lower level keys, and lists of fit configuration
        identifiers that correspond to FAILED fits.

        :return: Nested dictionary with telescope names as top level keys, spectrum storage
            identifiers as middle level keys, model names as lower level keys, and lists of model configuration
            identifiers as values.
        :rtype: dict
        """
        return self._failed_fits

    @property
    def peak_lo_en(self) -> Quantity:
        """
        This property returns the lower energy bound of the image used for peak finding.

        :return: A quantity containing the lower energy limit used for peak finding.
        :rtype: Quantity
        """
        return self._peak_lo_en

    @property
    def peak_hi_en(self) -> Quantity:
        """
        This property returns the upper energy bound of the image used for peak finding.

        :return: A quantity containing the upper energy limit used for peak finding.
        :rtype: Quantity
        """
        return self._peak_hi_en

    @property
    def use_peak(self) -> bool:
        """
        This property shows whether a particular XGA source object has been setup to use peak coordinates
        or not. The property is either True, False, or None (if it's a BaseSource).

        :return: If the source is set to use peaks, True, otherwise False.
        :rtype: bool
        """
        return self._use_peak

    @property
    def background_radius_factors(self) -> ndarray:
        """
        The factors by which to multiply outer radius by to get inner and outer radii for background regions.

        :return: An array of the two factors.
        :rtype: ndarray
        """
        return np.array([self._back_inn_factor, self._back_out_factor])

    @background_radius_factors.setter
    def background_radius_factors(self, new_val: ndarray) -> None:
        """
        The factors by which to multiply outer radius by to get inner and outer radii for background regions.

        :param ndarray new_val: A two element array. The first entry should be the inner background radius
            factor, and the second should be the outer.
        """
        if len(new_val) != 2:
            raise ValueError(
                "The 'background_radius_factors' argument must have two elements, the first being "
                "the factor to set the inner radius of the background annulus, and the second being "
                "for the outer."
            )
        elif new_val[1] <= new_val[0]:
            raise ValueError(
                "The second element of the 'background_radius_factors' argument must be larger than the first."
            )
        else:
            self._back_inn_factor, self._back_out_factor = new_val

    @property
    def suppressed_warnings(self) -> list[str]:
        """
        A property getter (with no setter) for the warnings that have been suppressed from display to the user as
        the source was declared as a member of a sample.

        :return: The list of suppressed warnings for this source.
        :rtype: List[str]
        """
        if not self._samp_member:
            raise NotSampleMemberError(
                f"The source for {self.name} is not a member of a sample, and as such warnings have "
                "not been suppressed."
            )
        else:
            return self._supp_warn

    @property
    def peak(self) -> Quantity:
        """
        A property getter for the COMBINED X-ray peak coordinates - if multiple telescopes are associated with the
        source then this will return the peak that is likely to be the 'best', though that is based on very simplistic
        assumptions of particular telescopes being 'better' than others for this use. All peak coordinates are made
        available through the 'all_peaks' property.

        :return: The fiducial X-ray peak coordinates.
        :rtype: Quantity
        """
        if any([tel not in ["xmm", "erosita", "erass", "chandra"] for tel in self.telescopes]):
            raise XGADeveloperError(
                "This property will not work if there are any telescopes apart from XMM, "
                "eROSITA, or Chandra associated - this should never be seen by a "
                "non-developer, but if it is please get in touch."
            )

        if len(self.telescopes) > 1:
            # We don't yet support combining peak information from multiple telescopes, so we just return the
            #  peak for the first telescope associated with this source.
            warn_text = (
                f"Multiple telescopes are associated with source {self.name} - we do not yet support combining "
                f"peak information, so the {self.telescopes[0]} peak is being returned."
            )
            if not self._samp_member:
                warn(warn_text, stacklevel=2)
            else:
                self._supp_warn.append(warn_text)
            peak = self._peaks[self.telescopes[0]]["combined"]

        else:
            peak = self._peaks[self.telescopes[0]]["combined"]

        return peak

    @peak.setter
    def peak(self, new_peak: Quantity) -> None:
        """
        Allows the user to update the peak value used during analyses manually.

        :param Quantity new_peak: A new RA-DEC peak coordinate, in degrees.
        """
        if any([tel not in ["xmm", "erosita", "erass", "chandra"] for tel in self.telescopes]):
            raise XGADeveloperError(
                "This property will not work if there are any telescopes apart from XMM, "
                "eROSITA, or Chandra associated - this should never be seen by a "
                "non-developer, but if it is please get in touch."
            )

        if not new_peak.unit.is_equivalent("deg"):
            raise UnitConversionError("The new peak value must be in RA and DEC coordinates")
        elif len(new_peak) != 2:
            raise ValueError(
                "Please pass an astropy Quantity, in units of degrees, with two entries - one for RA and one for DEC."
            )

        if len(self.telescopes) > 1:
            # We don't yet support combining peak information from multiple telescopes, so we set the
            #  passed coordinate to the first telescope associated with this source.
            warn_text = (
                f"Multiple telescopes are associated with source {self.name} - we do not yet support combining "
                f"peak information, so the passed coordinate was set as the {self.telescopes[0]} "
                "peak."
            )
            if not self._samp_member:
                warn(warn_text, stacklevel=2)
            else:
                self._supp_warn.append(warn_text)

            self._peaks[self.telescopes[0]]["combined"] = new_peak.to("deg")

        else:
            self._peaks[self.telescopes[0]]["combined"] = new_peak.to("deg")

    @property
    def all_peaks(self) -> dict:
        """
        A property that provides access to the dictionary of all peak coordinates measured by this source.

        :return: A dictionary where the top-level keys are telescope names, mid level keys are ObsIDs (including a
            'combined' ObsID, which is the primary peak for a telescope), and coordinates as values. Note that the
            individual ObsID entries will be None unless XGA was specifically told to compute their peaks.
        :rtype: dict
        """
        return self._peaks

    # Next up we define the protected methods of the class
    def _initial_products(
        self, init_obs: dict, load_regions: bool = True, load_products: bool = True
    ) -> tuple[dict, dict]:
        """
        Assembles the initial dictionary structure of existing data products, for all selected
        telescopes, associated with this source.

        :param dict init_obs: The dictionary (top level keys are telescopes, the lower level keys are ObsIDs with
            values that are lists of instruments) of observations that have initially been identified as being
            relevant to this source.
        :param bool load_regions: This controls whether we read in regions during the course of this method. The
            default is True.
        :param bool load_products: This controls whether products OTHER THAN EVENT LISTS are declared and stored in
            the XGA source product structure.
        :return: A dictionary structure detailing the data products available at initialisation, and another
            dictionary containing paths to region files.
        :rtype: Tuple[dict, dict]
        """
        # Caches directory listings (local or remote) so we don't repeatedly hit a remote filesystem for the
        #  same directory across multiple calls to read_default_products (e.g. once per energy band/ObsID-inst)
        file_dir_list_cache: dict[str, set[str]] = {}

        # These lists will store products that need to be downloaded from remote filesystems, and the local paths
        #  where they should be stored. download_products() will take this list and act on it at once.
        to_download: list[BaseProduct] = []
        to_download_save_paths: list[str] = []

        def read_default_products(en_lims: tuple) -> tuple[str, dict]:
            """
            This nested function takes pairs of energy limits defined in the config file and runs
            through the default products for each telescope defined in the config file, filling in the
            energy limits and checking if the file paths exist. Those that do exist are read into the relevant
            product object and returned.

            :param tuple en_lims: A tuple containing a lower and upper energy limit to generate file names for,
                the first entry should be the lower limit, the second the upper limit.
            :return: A dictionary key based on the energy limits for the file paths to be stored under, and the
                dictionary of file paths.
            :rtype: tuple[str, dict]
            """
            not_these = [f"root_{tel}_dir", "lo_en", "hi_en", "attitude_file", "region_file", "mask_file"] + [
                k for k in rel_sec if "evts" in k
            ]

            # Define the energy limits as astropy quantities, these have originally been retrieved from the
            #  configuration file
            lo = Quantity(float(en_lims[0]), "keV")
            hi = Quantity(float(en_lims[1]), "keV")

            # Depending on whether the current telescope provides combined data by default, or on an instrument by
            #  instrument basis, we have to check for the image/expmap entries in the config file differently.
            if not COMBINED_INSTS[tel]:
                # Formats the generic paths given in the config file for this particular obs and energy range
                files = {
                    k.split("_")[1]: v.format(lo_en=en_lims[0], hi_en=en_lims[1], obs_id=obs_id)
                    for k, v in xga_conf[f"{tel.upper()}_FILES"].items()
                    if k not in not_these and "badpix" not in k and "mask" not in k and inst in k
                }
            else:
                files = {
                    k.split("_")[1]: v.format(lo_en=en_lims[0], hi_en=en_lims[1], obs_id=obs_id)
                    for k, v in xga_conf[f"{tel.upper()}_FILES"].items()
                    if k not in not_these and "badpix" not in k and "mask" not in k
                }

            # This iterates through the directories that seem to hold (per the config file)
            #  initial products that we want to load in, and constructs a set containing all of
            #  the file names. This makes it a lot faster to check that files exist, versus
            #  doing a bunch of 'os.path.exists' (or remote equivalent) calls.
            cur_fs_info = ROOT_DIR_FS[tel]
            cur_fs = cur_fs_info["file_system"]

            cur_init_file_name_list: list[str] = []
            for cur_dir in set([os.path.dirname(file) for file in files.values()]):
                # We've already listed this directory (possibly for a different energy band of the same
                #  ObsID-instrument), so we just re-use the cached result rather than re-querying
                if cur_dir in file_dir_list_cache:
                    cur_init_file_name_list += file_dir_list_cache[cur_dir]
                    continue

                if cur_fs is None:
                    # Local filesystem - retain the original, fast, os.listdir behaviour
                    try:
                        cur_listing = set(os.listdir(cur_dir))
                    except FileNotFoundError:
                        cur_listing = set()
                else:
                    # Remote filesystem (S3, HTTP/HTTPS etc.) - use the fsspec filesystem's own listing
                    #  method rather than checking file existence one-by-one, which would be very slow
                    #  over a network connection. detail=False keeps the call as lightweight as possible,
                    #  as we only need file names.
                    try:
                        cur_listing = {os.path.basename(p.rstrip("/")) for p in cur_fs.ls(cur_dir, detail=False)}
                    except FileNotFoundError:
                        cur_listing = set()
                    except OSError:
                        # Some fsspec backends raise a generic OSError (or subclass) rather than
                        #  FileNotFoundError for a non-existent remote directory
                        cur_listing = set()

                file_dir_list_cache[cur_dir] = cur_listing
                cur_init_file_name_list += cur_listing

            cur_init_file_names = set(cur_init_file_name_list)

            # This looks up the class which corresponds to the key (which is the product ID in this case
            #  e.g. image), then instantiates an object of that class
            prod_objs = {}
            for key, file in files.items():
                if os.path.basename(file) in cur_init_file_names:
                    # Determine if the file is remote
                    is_remote = split_protocol(file)[0] is not None
                    # Instantiate the product
                    new_prod = PROD_MAP[key](
                        file,
                        obs_id=obs_id,
                        instrument=inst,
                        stdout_str="",
                        stderr_str="",
                        gen_cmd="",
                        lo_en=lo,
                        hi_en=hi,
                        telescope=tel,
                        check_exists=False if is_remote else True,
                    )

                    # If it is remote but doesn't exist locally, we add it to the download queue
                    if is_remote and not os.path.exists(file):
                        to_download.append(new_prod)
                        # Remote files are downloaded into a specific subdirectory of the telescope directory
                        save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                        to_download_save_paths.append(save_dir)

                    prod_objs[key] = new_prod

            # If both an image and an exposure map are present for this energy band, a RateMap object is generated
            if "image" in prod_objs and "expmap" in prod_objs:
                prod_objs["ratemap"] = RateMap(prod_objs["image"], prod_objs["expmap"])
            # Adds in the source name to the products
            for prod in prod_objs:
                prod_objs[prod].src_name = self._name
            # As these files existed already, I don't have any stdout/err strings to pass, also no
            # command string.
            bound_key = f"bound_{float(en_lims[0])}-{float(en_lims[1])}"

            return bound_key, prod_objs

        # This dictionary structure will contain paths to all available data products associated with this
        # source instance, both pre-generated and made with XGA.
        obs_dict: dict[str, dict[str, dict]] = {tel: {o: {} for o in init_obs[tel]} for tel in init_obs}
        # Regions will get their own dictionary, I don't care about keeping the reg_file paths as
        # an attribute because they get read into memory in the init of this class
        reg_dict: dict[str, dict] = {tel: {} for tel in init_obs}

        for tel in init_obs:
            # Grab the dictionary relevant to the current telescope, for readability purposes
            cur_obs = init_obs[tel]
            # Also define the section of the configuration file that we'll be looking at here, again to make
            #  latter parts of this method more readable
            rel_sec = xga_conf[f"{tel.upper()}_FILES"]

            if not COMBINED_INSTS[tel]:
                to_iter = [(o, i) for o, insts in cur_obs.items() for i in insts]
            else:
                to_iter = [(o, tel) for o in cur_obs]

            # We iterate through the pairs of ObsIDs and instrument defined by the initial dictionary of useful data
            #  passed into this method
            for oi in to_iter:
                # This is purely to make the code easier to read
                obs_id = oi[0]
                # This could be an instrument or a telescope name depending on whether the telescope in question has
                #  combined event lists from multiple instruments as standard
                inst_or_tel = oi[1]
                # This is somewhat roundabout, but at points I need the name of the telescope and sometimes I need
                #  the 'combined' flag (i.e. this is what they are stored under).
                if inst_or_tel == tel:
                    inst = "combined"
                else:
                    inst = inst_or_tel

                # ObsIDs can be dropped from the obs_dict variable during this loop, if the attitude
                #  file (assuming one is meant to be present) is not usable. So here we check
                #  whether the current ObsID is present in obs_dict, and if not, we skip
                if obs_id not in obs_dict[tel]:
                    continue

                # Produces a list of the combinations of upper and lower energy bounds from the config file. If it
                #  isn't in the loop EVERYTHING breaks.
                # Strict=True here tells it to error if the lo_en and hi_en lists are the same length
                en_comb = zip(rel_sec["lo_en"], rel_sec["hi_en"], strict=True)

                # First off, we set up the relevant paths to various important files that we're going to
                #  ingest. The first one is the current relevant event list.
                evt_file = rel_sec[f"clean_{inst_or_tel}_evts"].format(obs_id=obs_id)
                # Then we do the path to the region file specified in the configuration file. Note that later (in
                #  the_load_regions method) we will make a local copy (if the original file exists) and then use
                #  the copy so that any modifications don't harm the original file.
                reg_file = rel_sec["region_file"].format(obs_id=obs_id)

                # Load the event list - if this doesn't work then there isn't any point continuing to the
                #  rest of the initial product loading process for the current telescope-ObsID-instrument
                from fsspec.core import split_protocol

                is_evt_remote = split_protocol(evt_file)[0] is not None
                evt_list = EventList(
                    evt_file,
                    obs_id=obs_id,
                    instrument=inst,
                    stdout_str="",
                    stderr_str="",
                    gen_cmd="",
                    telescope=tel,
                    check_exists=False if is_evt_remote else True,
                )

                # If it is remote but doesn't exist locally, we add it to the download queue
                if is_evt_remote and not os.path.exists(evt_file):
                    to_download.append(evt_list)
                    # Remote files are downloaded into a specific subdirectory of the telescope directory
                    save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                    to_download_save_paths.append(save_dir)

                if not evt_list.usable and not is_evt_remote:
                    continue

                # Attitude file is a special type of data product, we shouldn't ever deal with it directly so it
                #  doesn't have a product object. It also isn't guaranteed to be a separate thing for all
                #  telescopes, so we do check that the configuration file actually has an entry for it.
                # Track whether an attitude file defined on this iteration is shared across the whole ObsID
                #  ("attitude_file", stored under "combined") or specific to one instrument ("{inst}_attitude_file")
                shared_att = False
                if "attitude_file" in rel_sec:
                    shared_att = True
                    if "combined" not in obs_dict[tel][obs_id] or "attitude" not in obs_dict[tel][obs_id]["combined"]:
                        att_path = rel_sec["attitude_file"].format(obs_id=obs_id)
                        is_att_remote = split_protocol(att_path)[0] is not None
                        att_prod = MissionAttitude(
                            att_path,
                            obs_id,
                            "combined",
                            "",
                            "",
                            "",
                            telescope=tel,
                            check_exists=False if is_att_remote else True,
                        )

                        # If it is remote but doesn't exist locally, we add it to the download queue
                        if is_att_remote and not os.path.exists(att_path):
                            to_download.append(att_prod)
                            # Remote files are downloaded into a specific subdirectory of the telescope directory
                            save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                            to_download_save_paths.append(save_dir)

                        # Makes sure there is a combined entry if there wasn't already
                        obs_dict[tel][obs_id].setdefault("combined", {})
                        obs_dict[tel][obs_id]["combined"]["attitude"] = att_prod
                    else:
                        att_prod = obs_dict[tel][obs_id]["combined"]["attitude"]
                # Here we deal with a hypothetical case where different instruments have different attitude files
                #  (though this isn't something we've actually come across yet)
                elif f"{inst}_attitude_file" in rel_sec:
                    temp_pth = rel_sec[f"{inst}_attitude_file"]
                    att_path = temp_pth.format(obs_id=obs_id)
                    is_att_remote = split_protocol(att_path)[0] is not None
                    att_prod = MissionAttitude(
                        att_path, obs_id, inst, "", "", "", telescope=tel, check_exists=False if is_att_remote else True
                    )

                    # If it is remote but doesn't exist locally, we add it to the download queue
                    if is_att_remote and not os.path.exists(att_path):
                        to_download.append(att_prod)
                        # Remote files are downloaded into a specific subdirectory of the telescope directory
                        save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                        to_download_save_paths.append(save_dir)
                else:
                    att_prod = None

                # If a local attitude file is missing or unusable, stop processing before loading badpix/mask/default
                #  products: discard the whole ObsID if the attitude file is shared, or just this instrument otherwise
                if att_prod is not None and not att_prod.usable:
                    if shared_att:
                        del obs_dict[tel][obs_id]
                    else:
                        obs_dict[tel][obs_id].pop(inst, None)
                    continue

                # Some missions require a path to the badpixel file to be passed in whenever their backend-software
                #  product generation functions are called, and some just access that information from an event
                #  file. If we have XGA setup to write a badpix_file entry in the config, we must try to read it in
                if f"{inst}_badpix_file" in rel_sec:
                    temp_pth = rel_sec[f"{inst}_badpix_file"]
                    bp_path = temp_pth.format(obs_id=obs_id)
                    is_bp_remote = split_protocol(bp_path)[0] is not None
                    badpix_prod = BadPixels(
                        bp_path, obs_id, inst, "", "", "", telescope=tel, check_exists=False if is_bp_remote else True
                    )

                    # If it is remote but doesn't exist locally, we add it to the download queue
                    if is_bp_remote and not os.path.exists(bp_path):
                        to_download.append(badpix_prod)
                        # Remote files are downloaded into a specific subdirectory of the telescope directory
                        save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                        to_download_save_paths.append(save_dir)

                    if not badpix_prod.usable and not is_bp_remote:
                        obs_dict[tel][obs_id].pop(inst, None)
                        continue
                else:
                    badpix_prod = None

                # Exactly the same deal as bad-pixel files above, some telescope's backend software needs
                #  'mask file' to be accessible
                if f"{inst}_mask_file" in rel_sec:
                    temp_pth = rel_sec[f"{inst}_mask_file"]
                    mask_path = temp_pth.format(obs_id=obs_id)
                    is_mask_remote = split_protocol(mask_path)[0] is not None
                    mask_prod = MissionMask(
                        mask_path,
                        obs_id,
                        inst,
                        "",
                        "",
                        "",
                        telescope=tel,
                        check_exists=False if is_mask_remote else True,
                    )

                    # If it is remote but doesn't exist locally, we add it to the download queue
                    if is_mask_remote and not os.path.exists(mask_path):
                        to_download.append(mask_prod)
                        # Remote files are downloaded into a specific subdirectory of the telescope directory
                        save_dir = os.path.join(OUTPUT, tel, "remote-data-download", obs_id) + os.sep
                        to_download_save_paths.append(save_dir)

                    if not mask_prod.usable and not is_mask_remote:
                        obs_dict[tel][obs_id].pop(inst, None)
                        continue
                else:
                    mask_prod = None

                # If we've gotten to this part of the method we know that the EventList and any required local
                #  housekeeping files (attitude, badpix, maskfile) exist and are usable (or are queued for remote
                #  download and will be validated in the post-download loop below), so we can populate obs_dict.
                obs_dict[tel][obs_id].setdefault(inst, {})
                obs_dict[tel][obs_id][inst]["events"] = evt_list

                if load_products:
                    # Dictionary updated with derived product names (only adding energy-bound dictionaries that
                    #  actually contain at least one pre-generated product)
                    map_ret = map(read_default_products, en_comb)
                    obs_dict[tel][obs_id][inst].update(
                        {gen_return[0]: gen_return[1] for gen_return in map_ret if len(gen_return[1]) != 0}
                    )

                # Store any per-instrument housekeeping files (shared ObsID-level attitude was already stored
                #  under the "combined" key above)
                if not shared_att and att_prod is not None:
                    obs_dict[tel][obs_id][inst]["attitude"] = att_prod
                if badpix_prod is not None:
                    obs_dict[tel][obs_id][inst]["badpix"] = badpix_prod
                if mask_prod is not None:
                    obs_dict[tel][obs_id][inst]["maskfile"] = mask_prod

                # The path to the region file, as specified in the configuration file, is added to the returned
                #  dictionary if it exists - we'll make a copy in _load_regions because the BaseSource init
                #  hasn't created the directory at this stage.
                # If the load_regions argument is False, then we aren't going to load regions even if the
                #  file path does exist - this can be useful for NullSource declarations, which don't care
                #  about regions
                if load_regions and os.path.exists(reg_file):
                    # Regions dictionary updated with path to local region file, if it exists
                    reg_dict[tel][obs_id] = reg_file
                else:
                    reg_dict[tel][obs_id] = None

            # Cleans any observations that don't have at least one instrument associated with them
            obs_dict[tel] = {o: v for o, v in obs_dict[tel].items() if len(v) != 0}

        # If there are any remote products that were missing from local storage, we download them now. We do
        #  this in one bulk call at the end of the telescope loop for maximum efficiency.
        if len(to_download) != 0:
            # We disable the progress bar if the source is a member of a sample - otherwise the bar will collide
            #  with the declaration bar produced by the sample.
            # TODO - Figure out how to defer product downloading for sample members until post-basesource
            #  declaration, so we can fetch everything at once. Or actually first I should figure out if
            #  that would be worth the effort efficiency wise.
            download_products(to_download, to_download_save_paths, disable_progress=self._samp_member)

        # We must re-check if the products we were going to load are usable, as some might have been queued for
        #  remote download (where their usability check was deferred during initial instantiation until after
        #  download_products ran above) and may have failed to download or turned out to be unreadable/empty.
        for tel in obs_dict:
            # Snapshot the ObsID keys with list(...) because unusable observations may be deleted in-place
            for obs_id in list(obs_dict[tel]):
                # A shared (per-ObsID) attitude file (e.g. XMM's single attitude file per ObsID) is stored under
                #  the "combined" pseudo-instrument key; if it fails post-download validation, every real instrument
                #  for this ObsID is untrustworthy and the entire ObsID must be discarded, matching the local check.
                shared_att_failed = False

                # Snapshot the instrument keys (including "combined" where present) for safe in-place deletion
                for inst in list(obs_dict[tel][obs_id]):
                    # Tracks whether a required foundational file (event list or per-instrument housekeeping file)
                    #  failed validation, which invalidates all other products for this instrument
                    invalidate_inst = False
                    for prod_type in list(obs_dict[tel][obs_id][inst]):
                        prod = obs_dict[tel][obs_id][inst][prod_type]
                        # Direct BaseProduct entries: "events", "attitude", "badpix", or "maskfile"
                        if isinstance(prod, BaseProduct) and not prod.usable:
                            del obs_dict[tel][obs_id][inst][prod_type]
                            if prod_type == "attitude" and inst == "combined":
                                # Shared per-ObsID attitude failed - flag the whole ObsID for removal
                                shared_att_failed = True
                            elif prod_type in ("events", "attitude", "badpix", "maskfile"):
                                # Event list or per-instrument housekeeping failed - this instrument (or the
                                #  "combined" entry for COMBINED_INSTS telescopes whose single event list lives
                                #  under "combined") cannot be used even if pre-generated images/expmaps exist
                                invalidate_inst = True
                        # Nested dictionary entries (e.g. energy-bound keyed dicts such as "bound_0.5-2.0" holding
                        #  pre-generated "image", "expmap", and "ratemap" products): remove only the specific
                        #  sub-product that failed usability validation
                        elif isinstance(prod, dict):
                            for sub_prod_type in list(prod):
                                if not prod[sub_prod_type].usable:
                                    del obs_dict[tel][obs_id][inst][prod_type][sub_prod_type]
                            # A RateMap is constructed with check_exists=False before remote downloads run, so its
                            #  own .usable flag remains True even if its underlying image or expmap failed to
                            #  download and was removed above; drop the ratemap if either component is now missing
                            if "ratemap" in prod and ("image" not in prod or "expmap" not in prod):
                                del obs_dict[tel][obs_id][inst][prod_type]["ratemap"]
                            # If no valid products remain for this energy bound, remove the empty bound_<lo>-<hi> key
                            if len(obs_dict[tel][obs_id][inst][prod_type]) == 0:
                                del obs_dict[tel][obs_id][inst][prod_type]

                    # If a foundational file for this instrument failed, wipe any remaining products (such as
                    #  images or exposure maps) so the instrument entry is completely empty
                    if invalidate_inst:
                        obs_dict[tel][obs_id][inst] = {}

                    # Remove any instrument entry that now holds no products at all
                    if len(obs_dict[tel][obs_id][inst]) == 0:
                        del obs_dict[tel][obs_id][inst]

                # If the shared per-ObsID attitude file failed, clear all instruments for this ObsID
                if shared_att_failed:
                    obs_dict[tel][obs_id] = {}

                # Remove the ObsID if it has no surviving entries, OR if this is a non-COMBINED_INSTS telescope
                #  (like XMM) where every real instrument failed and only the shared "combined" housekeeping entry
                #  (holding the attitude file) remains
                if len(obs_dict[tel][obs_id]) == 0 or (
                    not COMBINED_INSTS[tel] and set(obs_dict[tel][obs_id].keys()) == {"combined"}
                ):
                    del obs_dict[tel][obs_id]

            # Final pass to ensure no empty ObsID dicts remain for this telescope
            obs_dict[tel] = {o: v for o, v in obs_dict[tel].items() if len(v) != 0}

            # For telescopes whose initial data products are shipped with all instruments combined (COMBINED_INSTS[tel]
            #  is True, e.g. eROSITA/eRASS where the initial event list and images are stored under 'combined'), we
            #  still need empty dictionary entries for each individual instrument (e.g. tm1..tm7) in the product
            #  dictionary so that per-instrument products can be slotted in later and BaseSource.__init__ can verify
            #  which instruments were successfully loaded. Crucially, this MUST happen after the post-download
            #  validation loop above so those intentionally empty per-instrument dicts are not stripped as
            #  "empty/failed" instruments in the cleanup check above, and it only runs over surviving ObsIDs.
            if COMBINED_INSTS[tel]:
                for obs_id in obs_dict[tel]:
                    obs_dict[tel][obs_id].update({i: {} for i in init_obs[tel][obs_id]})

            # Synchronize reg_dict[tel] with the surviving ObsIDs in obs_dict[tel], since reg_dict[tel][obs_id] is
            #  populated before local attitude validation or post-download validation may have dropped an ObsID
            reg_dict[tel] = {o: reg_dict[tel][o] for o in obs_dict[tel] if o in reg_dict[tel]}

        return obs_dict, reg_dict

    # We use this decorator mainly because of the NamedTuples spat out from Pandas in this method.
    @no_type_check
    def _existing_xga_products(self, read_fits: bool, load_spectra: bool, load_profiles: bool) -> None:
        """
        A method specifically for searching an existing XGA output directory for relevant files and loading
        them in as XGA products. This will retrieve images, exposure maps, and spectra; then the source product
        structure is updated. The method also finds previous fit results and loads them in.

        :param bool read_fits: Boolean flag that controls whether past fits are read back in or not.
        :param bool read_fits: Boolean flag that controls whether already-generated spectra are loaded in.
        """

        def parse_image_like(
            file_path: str, exact_type: str, telescope: str, merged: bool = False
        ) -> Image | ExpMap | None:
            """
            Very simple little function that takes the path to an XGA generated image-like product (so either an
            image or an exposure map), parses the file path and makes an XGA object of the correct type by using
            the exact_type variable.

            :param str file_path: Absolute path to an XGA-generated data product.
            :param str exact_type: Either 'image' or 'expmap', the type of product that the file_path leads to.
            :param str telescope: The telescope that this product is from.
            :param bool merged: Whether this is a merged file or not.
            :return: An XGA Image or ExpMap object.
            :rtype: Union[Image, ExpMap]
            """
            # Get rid of the absolute part of the path, then split by _ to get the information from the file name
            im_info = os.path.basename(file_path).split("_")

            if not merged:
                # I know its hard coded but this will always be the case, these are files I generate with XGA.
                cur_obs_id = im_info[0]
                ins = im_info[1]
            else:
                ins = "combined"
                cur_obs_id = "combined"

            en_str = [entry for entry in im_info if "keV" in entry][0]
            lo_en, hi_en = en_str.split("keV")[0].split("-")

            # Have to be astropy quantities before passing them into the Product declaration
            lo_en = Quantity(float(lo_en), "keV")
            hi_en = Quantity(float(hi_en), "keV")

            # We check the file name extracted from the inventory against the list of
            #  all files in the current directory (cur_prod_dir_list) from the outer scope.
            if os.path.basename(file_path) in cur_prod_dir_list:
                # Different types of Product objects, the empty strings are because I don't have the stdout, stderr,
                #  or original commands for these objects.
                if exact_type == "image" and "psfcorr" not in file_path:
                    final_obj = Image(
                        file_path, cur_obs_id, ins, "", "", "", lo_en, hi_en, telescope=telescope, check_exists=False
                    )
                elif exact_type == "image" and "psfcorr" in file_path:
                    final_obj = Image(
                        file_path, cur_obs_id, ins, "", "", "", lo_en, hi_en, telescope=telescope, check_exists=False
                    )
                    final_obj.psf_corrected = True
                    final_obj.psf_bins = int([entry for entry in im_info if "bin" in entry][0].split("bin")[0])
                    final_obj.psf_iterations = int([entry for entry in im_info if "iter" in entry][0].split("iter")[0])
                    final_obj.psf_model = [entry for entry in im_info if "mod" in entry][0].split("mod")[0]
                    final_obj.psf_algorithm = [entry for entry in im_info if "algo" in entry][0].split("algo")[0]
                elif exact_type == "expmap":
                    final_obj = ExpMap(
                        file_path, cur_obs_id, ins, "", "", "", lo_en, hi_en, telescope=telescope, check_exists=False
                    )
                else:
                    raise TypeError("Only image and expmap are allowed.")

            else:
                final_obj = None

            return final_obj

        def parse_lightcurve(inven_entry: Any, telescope: str, combined_obs: bool) -> LightCurve | None:  # noqa: ANN401
            """
            Very simple little function that takes information on an XGA-generated lightcurve (including a path to
            the file), and sets up a LightCurve product that can be added to the product storage structure
            of the source.

            :param NamedTuple inven_entry: The inventory entry from which a LightCurve object should be parsed.
            :param str telescope: The telescope to which this lightcurve belongs.
            :return: An XGA LightCurve object
            :rtype: LightCurve
            """
            if inven_entry.src_name == self.name:
                # The path, ObsID, and instrument can be read directly from inventory entries - we also use the
                #  'cur_d' parameter from the upper scope to provide an absolute path, as the object will need it
                #  later to read in the data
                if combined_obs:
                    rel_obs_id = "combined"
                    # The inventory column names change depending on if it is combined or not
                    # inst_lookup = "insts"
                    rel_inst = inven_entry.insts
                else:
                    # inst_lookup = "inst"
                    rel_obs_id = inven_entry.obs_id
                    rel_inst = inven_entry.inst

                rel_path = cur_d + inven_entry.file_name

                if "/" in rel_inst:
                    rel_inst = "combined"

                # checking for valid obs_ids and insts
                valid = False
                if rel_obs_id == "combined" and rel_inst == "combined":
                    valid = True
                elif rel_obs_id == "combined":
                    for inst_list in self.instruments[telescope].values():
                        if rel_inst in inst_list:
                            valid = True
                elif rel_inst == "combined":
                    # rel_obs_id must exist in obs_ids
                    if rel_obs_id in self.obs_ids[telescope]:
                        valid = True
                else:
                    # Both are specific, must match directly
                    if rel_obs_id in self.obs_ids[telescope] and rel_inst in self.instruments[telescope].get(
                        rel_obs_id, []
                    ):
                        valid = True

                # We only proceed to set up the LightCurve if all the previous checks have been passed, and
                #  the file name we extracted from the inventory is in the outer scope cur_prod_dir_list
                #  variable.
                if valid and os.path.basename(rel_path) in cur_prod_dir_list:
                    # We split up the information contained in the info key - this is going to tell us what
                    #  settings were used to generate the lightcurve
                    lc_info = inven_entry.info_key.split("_")

                    # Pull out the energy bounds of the lightcurve, then make them Astropy Quantity
                    rel_lo_en, rel_hi_en = lc_info[1].split("-")
                    rel_lo_en = Quantity(float(rel_lo_en), "keV")
                    rel_hi_en = Quantity(float(rel_hi_en), "keV")

                    # We also need to grab the central coordinates and turn them into an Astropy Quantity
                    rel_central_coord = Quantity(
                        [float(lc_info[2].replace("ra", "")), float(lc_info[3].replace("dec", ""))], "deg"
                    )

                    # The inner and outer radii are always in degrees at this stage, because then we are
                    #  independent of a cosmology or redshift
                    rel_inn_rad = Quantity(lc_info[4].replace("ri", ""), "deg")
                    rel_out_rad = Quantity(lc_info[5].replace("ro", ""), "deg")

                    # The timebin size is always in seconds
                    rel_time_bin = Quantity(lc_info[6].replace("timebin", ""), "s")

                    rel_patt = lc_info[7].replace("pattern", "")

                    # Setting up the lightcurve to be passed back out and stored in the source
                    final_obj = LightCurve(
                        rel_path,
                        rel_obs_id,
                        rel_inst,
                        "",
                        "",
                        "",
                        rel_central_coord,
                        rel_inn_rad,
                        rel_out_rad,
                        rel_lo_en,
                        rel_hi_en,
                        rel_time_bin,
                        rel_patt,
                        is_back_sub=True,
                        telescope=telescope,
                        check_exists=False,
                    )
                else:
                    final_obj = None

            else:
                final_obj = None

            return final_obj

        def parse_spectrum(row: Any, combined_obs: bool) -> tuple[Spectrum | None, int | None, int | None]:  # noqa:ANN401
            """
            Takes information from a row of the inventory csv and sets up a Spectrum product that can be added
            to the product storage structure of the source. If the row represents an annular spectrum
            then relevant information such as the set id and the annulus id are returned.

            :param NamedTuple row: The inventory dataframe object:
            :param bool combined_obs:
            """
            if row.src_name == self.name:
                if combined_obs:
                    obs_id = "combined"
                    # The inventory column names change depending on if it is combined or not
                    # inst_lookup = "insts"
                    inst = row.insts
                else:
                    obs_id = row.obs_id
                    # The inventory column names change depending on if it is combined or not
                    # inst_lookup = "inst"
                    inst = row.inst

                if tel in ["erosita", "erass"] and not combined_obs:
                    obs_id = str(obs_id).zfill(6)

                if "/" in inst:
                    inst = "combined"

                src_name = row.src_name
                # Spectral files are named with '+' replaced with 'x', as having the plus
                #  symbol in the same can be misinterpreted by some XMM-SAS tools
                no_plus_src_name = src_name.replace("+", "x")

                # We will take the info key from the filename, instead of the actual info key in the
                # inventory. This is because annular spectrum need to be read in, and their info key
                # follows a different format to regular spectrum, so this is more general
                file_name = str(row.file_name)

                info_key = "_".join(file_name.split("/")[-1].split("_spec.fits")[0].split("_")[3:])

                info_key_parts = info_key.split("_")

                central_coord = Quantity(
                    [float(info_key_parts[0].strip("ra")), float(info_key_parts[1].strip("dec"))], "deg"
                )
                r_inner = Quantity(np.array(info_key_parts[2].strip("ri").split("and")).astype(float), "deg")
                r_outer = Quantity(np.array(info_key_parts[3].strip("ro").split("and")).astype(float), "deg")
                # Check if there is only one r_inner and r_outer value each, if so its a circle
                #  (otherwise it's an ellipse)
                if len(r_inner) == 1:
                    r_inner = r_inner[0]
                    r_outer = r_outer[0]

                if "grpTrue" in info_key_parts:
                    grp_ind = info_key_parts.index("grpTrue")
                    grouped = True
                else:
                    grouped = False
                # mincnt or minsn information will only be in the filename if the spectrum is grouped
                if grouped and "mincnt" in info_key:
                    min_counts = int(info_key_parts[grp_ind + 1].split("mincnt")[-1])
                    min_sn = None
                elif grouped and "minsn" in info_key:
                    min_sn = float(info_key_parts[grp_ind + 1].split("minsn")[-1])
                    min_counts = None
                else:
                    # We still need to pass the variables to the spectrum definition, even if it isn't
                    #  grouped
                    min_sn = None
                    min_counts = None

                # Only if oversampling was applied will it appear in the filename
                if "ovsamp" in info_key:
                    over_sample = int(info_key_parts[-2].split("ovsamp")[-1])
                else:
                    over_sample = None

                if "region" in info_key:
                    region = True
                else:
                    region = False

                # defining a standard product path that I can just suffixes to
                if combined_obs:
                    indent_no = row.file_name.split("_")[0]
                    # The info key actually needs to be used here
                    prod_gen_path = cur_d + indent_no + f"_{inst}_" + str(no_plus_src_name) + "_" + info_key
                else:
                    prod_gen_path = cur_d + obs_id + f"_{inst}_" + str(no_plus_src_name) + "_" + info_key

                spec = prod_gen_path + "_spec.fits"
                arf = prod_gen_path + ".arf"
                back = prod_gen_path + "_backspec.fits"

                if tel in ["erosita", "erass"]:
                    back_rmf = prod_gen_path + "_back.rmf"
                    back_arf = prod_gen_path + "_back.arf"
                    rmf = prod_gen_path + ".rmf"

                else:
                    if os.path.basename(prod_gen_path + ".rmf") in cur_prod_dir_list:
                        rmf = prod_gen_path + ".rmf"
                    else:
                        rmf = cur_d + obs_id + "_" + inst + "_" + str(no_plus_src_name) + "_universal.rmf"
                    back_rmf = ""
                    back_arf = ""

                # We check that all the files that need to go into a Spectrum exist, by looking to see whether
                #  the file names are all in the outer scope 'cur_prod_dir_list' variable.
                if all(
                    [
                        os.path.basename(cur_cf) in cur_prod_dir_list
                        for cur_cf in [spec, arf, back, rmf, back_arf, back_rmf]
                        if cur_cf != ""
                    ]
                ):
                    # Defining our XGA spectrum instance with check_exists=False and update_headers=False so
                    #  reloading existing spectra from inventory.csv incurs no extra disk I/O during source init
                    obj = Spectrum(
                        spec,
                        rmf,
                        arf,
                        back,
                        central_coord,
                        r_inner,
                        r_outer,
                        obs_id,
                        inst,
                        grouped,
                        min_counts,
                        min_sn,
                        over_sample,
                        "",
                        "",
                        "",
                        region,
                        back_rmf,
                        back_arf,
                        telescope=tel,
                        check_exists=False,
                        update_headers=False,
                    )
                else:
                    obj = None

                if "ident" in info_key:
                    set_id = int(info_key.split("ident")[-1].split("_")[0])
                    ann_id = int(info_key.split("ident")[-1].split("_")[1])

                else:
                    set_id = None
                    ann_id = None

                return obj, set_id, ann_id
            else:
                return None, None, None

        # Just figure out where we are in the filesystem, we'll make sure to return to this location after all
        #  the changing directory we're about to do
        og_dir = os.getcwd()

        # We iterate through the associated telescopes - the XGA generated products are stored in telescope/ObsID
        #  subdirectories
        for tel in self.telescopes:
            # This is used for spectra that should be part of an AnnularSpectra object
            ann_spec_constituents: dict = {}

            # Here we store paths to annular spectra cross-arf files that will need to be added to annular spectra
            #  after their declaration. They are not guaranteed to exist as they represent an optional product
            #  generation step that users can take for certain missions (e.g. XMM).
            ann_spec_carfs: dict = {}

            for obs in self.obs_ids[tel]:
                # Defines the full path of the product directory we're about to look at
                cur_prod_dir = os.path.join(OUTPUT, tel, obs)
                # We now attempt to construct a list of all the files in said directory - this is for
                #  two reasons. 1) We will be able to check expected file names from the inventory
                #  against this list, rather than doing a bunch of os.path.exists calls; 2) This
                #  will throw an error if cur_prod_dir doesn't exist, and we can skip on by
                try:
                    cur_prod_dir_list = set(os.listdir(cur_prod_dir))
                except FileNotFoundError:
                    cur_prod_dir_list = set()

                if len(cur_prod_dir_list) > 0:
                    with ctxlib_chdir(cur_prod_dir):
                        cur_d = os.getcwd() + "/"
                        # Loads in the inventory file for this ObsID
                        inven = pd.read_csv("inventory.csv", dtype=str)

                        # Here we read in instruments and exposure maps which are relevant to this source
                        im_lines = inven[(inven["type"] == "image") | (inven["type"] == "expmap")]
                        # Instruments is a dictionary with ObsIDs on the top level and then valid instruments on
                        #  the lower level. As such we can be sure here we're only reading in instruments we decided
                        #  are valid
                        # We add the 'combined' entry to account for the possibility of single ObsID combined instrument
                        #  images being created - # TODO decide if this would be better off in the 'combined' section
                        for i in self.instruments[tel][obs] + ["combined"]:
                            # Fetches lines of the inventory which match the current ObsID and instrument
                            rel_ims = im_lines[(im_lines["obs_id"] == obs) & (im_lines["inst"] == i)]
                            for r in rel_ims.itertuples(index=False):
                                # TODO
                                cur_prod_type = r[5]
                                self.update_products(
                                    parse_image_like(cur_d + r.file_name, cur_prod_type, tel), update_inv=False
                                )

                        # TODO THIS NEEDS TO BE UPDATED TO SUPPORT MULTI-MISSION XGA
                        # This finds the lines of the inventory that are lightCurve entries
                        lc_lines = inven[inven["type"] == "lightcurve"]
                        for row in lc_lines.itertuples(index=False):
                            # The parse lightcurve function does check to see if an inventory entry is relevant to this
                            #  source (using the source name), and if the ObsID and instrument are still associated.
                            self.update_products(parse_lightcurve(row, tel, False), update_inv=False)

                        # Loading spectra can be disabled, by the user and in some circumstances by XGA (when doing
                        #  the initial setup of BaseSample for a sample class instance for instance). So we have
                        #  to check the passed 'load_spectra' boolean variable
                        if load_spectra:
                            # Find only the lines of the inventory file that are to do with spectra
                            spec_lines = inven[(inven["type"] == "spectrum") & (inven["src_name"] == self.name)]
                            for row in spec_lines.itertuples(index=False):
                                obj, set_id, ann_id = parse_spectrum(row, False)
                                if set_id is not None:
                                    obj.annulus_ident = ann_id
                                    obj.set_ident = set_id
                                    # Ensures that a default empty list is set as the entry for the current
                                    #  spectrum-set ID, if the set_id key doesn't exist in the dict yet.
                                    ann_spec_constituents.setdefault(set_id, [])
                                    # Add the current spectrum instance to the list of spectra for the current
                                    #  spectrum set ID - once we've gone through all the inventory files, this
                                    #  dictionary will be used to instantiate an AnnularSpectra instance (or instances,
                                    #  if there are multiple spectrum-set ID entries.
                                    ann_spec_constituents[set_id].append(obj)

                                    # The user may have generated 'cross-arfs' for this AnnularSpectra instance.
                                    # Cross-arfs describe the sensitivity lost to PSF-scattering between different
                                    #  regions of the detector, when analysing extended sources. Their generation and
                                    #  use is an optional step for some mission (e.g. XMM), so they are not guaranteed
                                    #  to exist.
                                    # This should find all files in the current directory that have the current
                                    #  spectrum as the originator of the scattered light (cross_{ann_id}).
                                    rel_carfs = glob(f"*{self.name}*ident{set_id}_cross_{ann_id}_*.arf")

                                    # Check whether any cross-arfs were found, and if they were then add
                                    #  them to the dictionary under the current set-id key
                                    if len(rel_carfs) != 0:
                                        # We only ensure that there is an entry for the current spectrum-set ID in the
                                        #  cross-arf storage dictionary if there ARE some cross-arfs
                                        ann_spec_carfs.setdefault(set_id, [])
                                        ann_spec_carfs[set_id] += [
                                            os.path.abspath(carf_file) for carf_file in rel_carfs
                                        ]

                                else:
                                    # And adding it to the source storage structure, but only if its not a member
                                    #  of an AnnularSpectra
                                    try:
                                        self.update_products(obj, update_inv=False)
                                    except NotAssociatedError:
                                        pass

            if load_profiles:
                # Here we will load in existing xga profile objects
                if os.path.exists(OUTPUT + f"{tel}/profiles/{self.name}"):
                    with ctxlib_chdir(OUTPUT + f"{tel}/profiles/{self.name}"):
                        saved_profs = [
                            pf for pf in os.listdir(".") if ".xga" in pf and "profile" in pf and self.name in pf
                        ]
                        for pf in saved_profs:
                            try:
                                with open(pf, "rb") as reado:
                                    temp_prof = pickle.load(reado)  # nosec
                                    try:
                                        self.update_products(temp_prof, update_inv=False)
                                    except (NotAssociatedError, AttributeError):
                                        pass
                            except (EOFError, pickle.UnpicklingError, AttributeError):
                                warn_text = (
                                    "A profile save ({}) appears to be corrupted, it has not been "
                                    "loaded; you can safely delete this file".format(os.getcwd() + "/" + pf)
                                )
                                if not self._samp_member:
                                    # If these errors have been raised then I think that the pickle file has been
                                    #  broken (see issue #935)
                                    warn(warn_text, stacklevel=2)
                                else:
                                    self._supp_warn.append(warn_text)

            # Defines the full path of the product directory we're about to look at
            cur_prod_dir = os.path.join(OUTPUT, tel, "combined")
            # We now attempt to construct a list of all the files in said directory - this is for
            #  two reasons. 1) We will be able to check expected file names from the inventory
            #  against this list, rather than doing a bunch of os.path.exists calls; 2) This
            #  will throw an error if cur_prod_dir doesn't exist, and we can skip on by
            try:
                cur_prod_dir_list = set(os.listdir(cur_prod_dir))
            except FileNotFoundError:
                cur_prod_dir_list = set()

            # Here we load in any combined images and exposure maps that may have been generated
            if len(cur_prod_dir_list) > 0:
                with ctxlib_chdir(OUTPUT + f"{tel}/combined"):
                    cur_d = os.getcwd() + "/"
                    # This creates a set of observation-instrument strings that describe the current combinations
                    #  associated with this source, for testing against to make sure we're loading in combined
                    #  images/expmaps that do belong with this source
                    src_oi_set = set([o + i for o in self.instruments[tel] for i in self.instruments[tel][o]])

                    # Loads in the inventory file for this ObsID
                    inven = pd.read_csv("inventory.csv", dtype=str)

                    rel_inven = inven[(inven["type"] == "image") | (inven["type"] == "expmap")]
                    for row in rel_inven.itertuples(index=False):
                        o_split = row.obs_ids.split("/")
                        i_split = row.insts.split("/")
                        # Assemble a set of observations-instrument strings for the current row, to test against the
                        #  src_oi_set we assembled earlier
                        test_oi_set = set([o + i_split[o_ind] for o_ind, o in enumerate(o_split)])
                        # First we make sure the sets are the same length, if they're not then we know before
                        #  starting that this row's file can't be okay for us to load in. Then we compute the union
                        #  between the test_oi_set and the src_oi_set, and if that is the same length as the original
                        #  src_oi_set then we know that they match exactly and the product can be loaded
                        if len(src_oi_set) == len(test_oi_set) and len(src_oi_set | test_oi_set) == len(src_oi_set):
                            cur_prod_type = row[5]
                            self.update_products(
                                parse_image_like(cur_d + row.file_name, cur_prod_type, tel, merged=True),
                                update_inv=False,
                            )

                    # now assigning combined event lists
                    rel_inven = inven[inven["type"] == "events"]
                    for row in rel_inven.itertuples(index=False):
                        o_split = row.obs_ids.split("/")
                        i_split = row.insts.split("/")
                        # Assemble a set of observations-instrument strings for the current row, to test against the
                        #  src_oi_set we assembled earlier
                        test_oi_set = set([o + i_split[o_ind] for o_ind, o in enumerate(o_split)])
                        # getting a list of obs_ids to parse to the Eventlist object
                        obs_list = list(set(o_split))
                        # First we make sure the sets are the same length, if they're not then we know before starting
                        #  that this row's file can't be okay for us to load in. Then we compute the union between the
                        #  test_oi_set and the src_oi_set, and if that is the same length as the original src_oi_set
                        #  then we know that they match exactly and the product can be loaded
                        if len(src_oi_set) == len(test_oi_set) and len(src_oi_set | test_oi_set) == len(src_oi_set):
                            evt_list = EventList(
                                cur_d + row.file_name, "combined", "combined", "", "", "", tel, obs_list
                            )
                            self.update_products(evt_list, update_inv=False)

                    # now assigning combined lightcurves
                    rel_inven = inven[inven["type"] == "lightcurve"]
                    for row in rel_inven.itertuples(index=False):
                        self.update_products(parse_lightcurve(row, tel, True), update_inv=False)

                    # TODO THIS IS PRETTY BAD, A LOT OF IT IS A REPEAT OF THE CODE FROM LOADING SPECIFIC OBSID
                    #  SPECTRA AND SPECTRUM-SET COMPONENTS - WILL NEED TO BE REWRITTEN, THOUGH ISSUE #1504 WILL
                    #  NECESSITATE A REWRITE OF THIS WHOLE METHOD ANYWAY I THINK.
                    if load_spectra:
                        rel_inven = inven[(inven["type"] == "spectrum") & (inven["src_name"] == self.name)]
                        for row in rel_inven.itertuples(index=False):
                            # Spectra can have combined observations but individual instruments.
                            # Checking that a spectrum is associated to the source is different depending
                            # on if the instrument is combined or not
                            o_split = row.obs_ids.split("/")
                            # If there is a '/' in the %%% insts entry, that means it should be all the
                            #  instruments combined
                            if "/" in row.insts:
                                i_split = row.insts.split("/")
                                # Assemble a set of observations-instrument strings for the current row, to test
                                #  against the src_oi_set we assembled earlier
                                test_oi_set = set([o + i_split[o_ind] for o_ind, o in enumerate(o_split)])
                                # getting a list of obs_ids to parse to the Eventlist object
                                # obs_list = list(set(o_split))
                                # First we make sure the sets are the same length, if they're not then we know before
                                #  starting that this row's file can't be okay for us to load in. Then we compute the
                                #  union between the test_oi_set and the src_oi_set, and if that is the same length
                                #  as the original src_oi_set then we know that they match exactly and the product
                                #  can be loaded
                                if len(src_oi_set) == len(test_oi_set) and len(src_oi_set | test_oi_set) == len(
                                    src_oi_set
                                ):
                                    obj, set_id, ann_id = parse_spectrum(row, True)
                                    if set_id is not None:
                                        obj.annulus_ident = ann_id
                                        obj.set_ident = set_id

                                        ann_spec_constituents.setdefault(set_id, [])
                                        ann_spec_constituents[set_id].append(obj)

                                        # The user may have generated 'cross-arfs' for this AnnularSpectra instance.
                                        # Cross-arfs describe the sensitivity lost to PSF-scattering between different
                                        #  regions of the detector, when analysing extended sources. Their generation
                                        #  and use is an optional step for some mission (e.g. XMM), so they are not
                                        #  guaranteed to exist.
                                        # This should find all files in the current directory that have the current
                                        #  spectrum as the originator of the scattered light (cross_{ann_id}).
                                        rel_carfs = glob(f"*{self.name}*ident{set_id}_cross_{ann_id}_*.arf")

                                        # Check whether any cross-arfs were found, and if they were then add
                                        #  them to the dictionary under the current set-id key
                                        if len(rel_carfs) != 0:
                                            # We only ensure that there is an entry for the current spectrum-set ID
                                            #  in the cross-arf storage dictionary if there ARE some cross-arfs
                                            ann_spec_carfs.setdefault(set_id, [])
                                            ann_spec_carfs[set_id] += [
                                                os.path.abspath(carf_file) for carf_file in rel_carfs
                                            ]

                                    else:
                                        # And adding it to the source storage structure, but only if its not a member
                                        #  of an AnnularSpectra
                                        try:
                                            self.update_products(obj, update_inv=False)
                                        except NotAssociatedError:
                                            pass
                            # This condition deals with checking combined obs, individual instrument
                            elif set(o_split) == set(self.obs_ids[tel]) and all(
                                row.insts in self.instruments[tel][o] for o in self.instruments[tel]
                            ):
                                obj, set_id, ann_id = parse_spectrum(row, True)
                                if set_id is not None:
                                    obj.annulus_ident = ann_id
                                    obj.set_ident = set_id

                                    ann_spec_constituents.setdefault(set_id, [])
                                    ann_spec_constituents[set_id].append(obj)

                                    # The user may have generated 'cross-arfs' for this AnnularSpectra instance.
                                    # Cross-arfs describe the sensitivity lost to PSF-scattering between different
                                    #  regions of the detector, when analysing extended sources. Their generation and
                                    #  use is an optional step for some mission (e.g. XMM), so they are not guaranteed
                                    #  to exist.
                                    # This should find all files in the current directory that have the current
                                    #  spectrum as the originator of the scattered light (cross_{ann_id}).
                                    rel_carfs = glob(f"*{self.name}*ident{set_id}_cross_{ann_id}_*.arf")

                                    # Check whether any cross-arfs were found, and if they were then add
                                    #  them to the dictionary under the current set-id key
                                    if len(rel_carfs) != 0:
                                        # We only ensure that there is an entry for the current spectrum-set ID in the
                                        #  cross-arf storage dictionary if there ARE some cross-arfs
                                        ann_spec_carfs.setdefault(set_id, [])
                                        ann_spec_carfs[set_id] += [
                                            os.path.abspath(carf_file) for carf_file in rel_carfs
                                        ]

                                else:
                                    # And adding it to the source storage structure, but only if its not a member
                                    #  of an AnnularSpectra
                                    try:
                                        self.update_products(obj, update_inv=False)
                                    except NotAssociatedError:
                                        pass

                            else:
                                pass

            # If spectra that should be a part of annular spectra object(s) have been found, then I need to create
            #  those objects and add them to the storage structure
            if len(ann_spec_constituents) != 0:
                for set_id in ann_spec_constituents:
                    # If an obsID used to generate an existing Annular Spectra was disassociated
                    # then the following line will lead to a value error, so we add in a try
                    # except so that a source can still be declared if the AnnularSpectra
                    # can't be declared
                    try:
                        # Pass update_headers=False so reloading existing AnnularSpectra from inventory.csv updates
                        #  each constituent spectrum's background reference in memory without rewriting FITS headers
                        #  on disk during source initialization
                        ann_spec_obj = AnnularSpectra(ann_spec_constituents[set_id], update_headers=False)

                        if self._redshift is not None:
                            # If we know the redshift we will add the radii to the annular spectra in proper
                            #  distance units
                            ann_spec_obj.proper_radii = self.convert_radius(ann_spec_obj.radii, "kpc")

                        # TODO THIS SHOULD IMPROVE A LOT WHEN WE IMPLEMENT ISSUE #1504, BUT THEN THIS ENTIRE
                        #  METHOD OF BASESOURCE WILL IMPROVE WHEN THOSE CHANGES ARE MADE
                        # Here we check if any cross-arf files were identified for this AnnularSpectra instance, and
                        #  if they were then we set about adding them to the annular spectrum prior to adding it
                        #  to product storage for this source
                        if set_id in ann_spec_carfs:
                            for rel_carf_path in ann_spec_carfs[set_id]:
                                cur_f_name = os.path.basename(rel_carf_path)
                                f_name_parts = cur_f_name.split(".arf")[0].split("_")
                                cur_oi = f_name_parts[0]
                                cur_inst = f_name_parts[1]
                                inn_ann = f_name_parts[-2]
                                out_ann = f_name_parts[-1]
                                ann_spec_obj.add_cross_arf(
                                    rel_carf_path, cur_oi, cur_inst, int(inn_ann), int(out_ann), ann_spec_obj.set_ident
                                )

                        # Finally add the instantiated annular spectrum to product storage for this source
                        self.update_products(ann_spec_obj, update_inv=False)

                    # Hopefully this won't get triggered. However, if there is an issue in declaring the
                    #  annular spectrum instance or adding it to the product store, then at least
                    #  we can insulate the user from not being able to declare a source.
                    except (ValueError, ProductNotUsableError) as ann_spec_err:
                        warn_text = (
                            f"{self.name} failed to load a previously generated {tel} AnnularSpectra "
                            f"with the following error:\n\n{ann_spec_err}"
                        )

                        if not self._samp_member:
                            warn(warn_text, stacklevel=2)
                        else:
                            self._supp_warn.append(warn_text)
                        pass

            os.chdir(og_dir)

            # Now loading in previous fits
            rel_fit_inv_path = os.path.join(OUTPUT, tel, "XSPEC", self.name, "inventory.csv")
            if os.path.exists(rel_fit_inv_path) and read_fits:
                # TODO I NEED TO PUT SO MANY COMMENTS ON THE NEW WAY THIS HAS BEEN SET UP
                # Everything in this file will be relevant to the current source
                cur_fit_inv = pd.read_csv(rel_fit_inv_path, dtype={"set_ident": "Int64", "obs_ids": str})

                # TODO DECIDE HOW TO HANDLE THIS PROPERLY - JUST DROPPING DUPLICATES IS NOT SUFFICIENT FOR
                #  ANNULAR SPECTRA IN PARTICULAR.
                # TODO LATER DAVID NOTE - THIS WILL BE HANDLED IN THE CHANGES PLANNED FOR ISSUE #1504
                # cur_fit_inv = cur_fit_inv.drop_duplicates(['spec_key', 'fit_conf_key', 'obs_ids', 'insts', 'src_name',
                #                                            'type', 'set_ident']).reset_index(drop=True)
                glob_cur_fit_inv = cur_fit_inv[cur_fit_inv["type"] == "global"]

                # The _row_ind name tells the linter that we won't be using the variable in the loop
                for _row_ind, row in glob_cur_fit_inv.iterrows():
                    # We'll read out some key information from the row into variables to make our life a little neater
                    fit_file = os.path.join(OUTPUT, tel, "XSPEC", self.name, row["results_file"])
                    spec_key = row["spec_key"]
                    fit_conf = row["fit_conf_key"]
                    fit_ois = np.array(row["obs_ids"].split("/")).flatten()
                    fit_insts = np.array(row["insts"].split("/")).flatten()

                    oi_dict = {
                        oi: list(fit_insts[np.argwhere(fit_ois == oi).T[0]].astype(str)) for oi in list(set(fit_ois))
                    }

                    # Now we check to see if the same observations are associated with the source currently as they
                    #  were at the time of the original fit - if they are not then we are stopping the load process
                    #  here and moving onto the next entry
                    if oi_dict != self.instruments[tel]:
                        continue

                    # We try-except the actual reading of the fit output file, because it is possible
                    #  that it doesn't exist, or has been moved/damaged in some way
                    try:
                        # Load in the results table
                        fit_data = FITS(fit_file)
                        global_results = fit_data["RESULTS"][0]
                        model = global_results["MODEL"].strip(" ")
                    except (OSError, FileNotFoundError):
                        continue

                    inst_lums = {}

                    assign_res = True
                    rel_sps = []
                    # The _line_ind name tells the linter that we won't be using the variable in the loop
                    for _line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                        sp_oi, sp_inst = line["SPEC_PATH"].strip(" ").split("/")[-1].split("_")[:2]
                        # We need to check if this spectrum is a combined_spectrum or not
                        # this can be done by seeing which directory it is stored in
                        directory = line["SPEC_PATH"].strip(" ").split("/")[-2]
                        if directory != "combined":
                            # Finds the appropriate matching spectrum object for the current table line
                            rel_sp = self.get_products("spectrum", sp_oi, sp_inst, extra_key=spec_key, telescope=tel)
                        else:
                            rel_sp = self.get_products(
                                "combined_spectrum", inst=sp_inst, extra_key=spec_key, telescope=tel
                            )

                        if len(rel_sp) != 1:
                            assign_res = False
                            break
                        else:
                            rel_sps.append(rel_sp[0])

                    # TODO I was going to use this
                    #  or len(rel_sps) != len(self.get_products('spectrum', extra_key=spec_key))
                    #  to check for spectra that match our description but weren't included in the fit output, but
                    #  I realise that would break cases where spectrum_checking has excluded some spectra
                    if not assign_res:
                        continue

                    for line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                        rel_sp = rel_sps[line_ind]

                        # Adds information from this fit to the spectrum object.
                        rel_sp.add_fit_data(str(model), line, fit_data["PLOT" + str(line_ind + 1)], fit_conf)

                        # The add_fit_data method formats the luminosities nicely, so we grab them back out
                        #  to help grab the luminosity needed to pass to the source object 'add_fit_data' method
                        processed_lums = rel_sp.get_luminosities(model, fit_conf=fit_conf)
                        if rel_sp.instrument not in inst_lums:
                            inst_lums[rel_sp.instrument] = processed_lums

                    if tel == "xmm":
                        # Ideally the luminosity reported in the source object will be a PN lum, but its not impossible
                        #  that a PN value won't be available. - it shouldn't matter much, lums across the cameras are
                        #  consistent
                        if "pn" in inst_lums:
                            chosen_lums = inst_lums["pn"]
                            # mos2 generally better than mos1, as mos1 has CCD damage after a certain point in its life
                        elif "mos2" in inst_lums:
                            chosen_lums = inst_lums["mos2"]
                        elif "mos1" in inst_lums:
                            chosen_lums = inst_lums["mos1"]
                        else:
                            chosen_lums = None
                    else:
                        # TODO THIS ISN'T NECESSARILY THE WAY I WANT TO DO THIS
                        chosen_lums = processed_lums

                    # Make sure we close the fits file containing the fit information we've been using
                    fit_data.close()

                    # Push global fit results, luminosities etc. into the corresponding source object.
                    self.add_fit_data(model, global_results, chosen_lums, spec_key, tel, fit_conf)

                # ------------ ANNULAR FIT READ IN ------------
                ann_cur_fit_inv = cur_fit_inv[cur_fit_inv["type"] == "ann"].reset_index(drop=True)

                ann_cur_fit_inv["fit_ident"] = ann_cur_fit_inv["results_file"].apply(lambda x: x.split("_")[1])
                ann_ids = ann_cur_fit_inv["results_file"].apply(lambda x: x.split("_annid")[-1].replace(".fits", ""))
                ann_cur_fit_inv["ann_id"] = ann_ids

                for fit_ident in ann_cur_fit_inv["fit_ident"].unique():
                    fit_ann_inv_ent = ann_cur_fit_inv[ann_cur_fit_inv["fit_ident"] == fit_ident].reset_index(drop=True)

                    obs_order = {int(an_id): [] for an_id in fit_ann_inv_ent["ann_id"].values}
                    ann_lums = {int(an_id): None for an_id in fit_ann_inv_ent["ann_id"].values}
                    ann_res = {int(an_id): None for an_id in fit_ann_inv_ent["ann_id"].values}

                    # If we trust that XGA has loaded in previously created annular spectra properly, which we
                    #  must, then it is entirely reasonable to try to retrieve the annular spectra instance with the
                    #  current fit's spectrum set ID.
                    # Hopefully the annular spectrum will be retrieved, but if it isn't present we can catch the
                    #  error, and move on from trying to load this particular fit result. There are several reasons
                    #  that the annular spectrum may not have been loaded in, files are missing, damaged, or moved, or
                    #  the way the source was set up this time means that extra observations are associated - whatever
                    #  the cause, we need to catch it and move on.
                    try:
                        # The passing of 'tel' isn't strictly necessary, as the set-idents should be unique
                        #  identifiers, but it is a useful visual reminder that we are in the telescope loop
                        rel_ann_sp = self.get_annular_spectra(
                            set_id=fit_ann_inv_ent.iloc[0]["set_ident"], telescope=tel
                        )

                    # If we can't fetch the spectrum, we catch the error, and move on to the next annular spectrum
                    #  result to be loaded in.
                    except NoProductAvailableError:
                        continue

                    uniq_cur_fit_ois = fit_ann_inv_ent["obs_ids"].unique()
                    uniq_cur_fit_insts = fit_ann_inv_ent["insts"].unique()

                    # Catching an issue that shouldn't ever happen (I don't think) - though if we make
                    #  XGA more flexible in the future different annuli could (and probably should in some
                    #  cases) have different ObsIDs/instruments associated.
                    if not len(uniq_cur_fit_ois) == 1 or not len(uniq_cur_fit_insts) == 1:
                        raise XGADeveloperError(
                            "XSPEC fit results for different annuli of the same annular "
                            "spectrum have different initial ObsIDs and/or instruments."
                        )

                    # This could be set to False during the loop, and will determine whether we assign
                    #  the results we have gathered to the AnnularSpectra - if this becomes False at any
                    #  point it means that something has gone wrong, and we can't find, or it would be invalid
                    #  to assign, some results to a particular annulus. We don't currently allow missing
                    #  fit data, it's all or nothing in terms of the annuli.
                    assign_res = True
                    # _row_ind lets the linter know we won't be using the variable in the loop
                    for _row_ind, row in fit_ann_inv_ent.iterrows():
                        if not assign_res:
                            break

                        # We'll read out some key information from the row into variables to make our life a
                        #  little neater
                        fit_file = os.path.join(OUTPUT, tel, "XSPEC", self.name, row["results_file"])
                        fit_conf = row["fit_conf_key"]
                        fit_ois = np.array(row["obs_ids"].split("/")).flatten()
                        fit_insts = np.array(row["insts"].split("/")).flatten()

                        oi_dict = {
                            oi: list(fit_insts[np.argwhere(fit_ois == oi).T[0]].astype(str))
                            for oi in list(set(fit_ois))
                        }

                        # Now we check to see if the same observations are associated with the source currently as they
                        #  were at the time of the original fit - if they are not then we are stopping the load process
                        #  here and moving onto the next entry
                        if oi_dict != self.instruments[tel]:
                            assign_res = False
                            break

                        # We try-except the actual reading of the fit output file, because it is possible
                        #  that it doesn't exist, or has been moved/damaged in some way
                        try:
                            # Load in the results table
                            fit_data = FITS(fit_file)
                            global_results = fit_data["RESULTS"][0]
                            model = global_results["MODEL"].strip(" ")
                        except (OSError, FileNotFoundError):
                            assign_res = False
                            continue

                        rel_sps = []
                        inst_lums = {}
                        # _line_ind name lets the linter know we won't be using the variable in the loop
                        for _line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                            spec_info = line["SPEC_PATH"].strip(" ").split("/")[-1].split("_")
                            sp_oi, sp_inst = spec_info[:2]
                            sp_ann_id = int(spec_info[-2])

                            # TODO This is a bit of a sticking plaster, but will do until the inventory back end
                            #  changes to SQLite - the ObsID extracted from the file name will not be real
                            #  for combined ObsID spectra
                            if os.path.dirname(line["SPEC_PATH"].strip(" ")).split("/")[-1] == "combined":
                                sp_oi = "combined"

                            try:
                                rel_sp = rel_ann_sp.get_spectra(sp_ann_id, sp_oi, sp_inst)
                                rel_sps.append(rel_sp)
                            except NoProductAvailableError:
                                assign_res = False
                                break

                            obs_order[sp_ann_id].append([sp_oi, sp_inst])

                        if not assign_res:
                            break

                        for line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                            rel_sp = rel_sps[line_ind]

                            # Adds information from this fit to the spectrum object.
                            rel_sp.add_fit_data(str(model), line, fit_data["PLOT" + str(line_ind + 1)], fit_conf)

                            # The add_fit_data method formats the luminosities nicely, so we grab them back out
                            #  to help grab the luminosity needed to pass to the source object 'add_fit_data' method
                            processed_lums = rel_sp.get_luminosities(model, fit_conf=fit_conf)
                            if rel_sp.instrument not in inst_lums:
                                inst_lums[rel_sp.instrument] = processed_lums

                        if tel == "xmm":
                            # Ideally the luminosity reported in the source object will be a PN lum, but it's
                            #  not impossible that a PN value won't be available. - it shouldn't matter much, lums
                            #  across the cameras are consistent
                            if "pn" in inst_lums:
                                chosen_lums = inst_lums["pn"]
                                # mos2 generally better than mos1, as mos1 has CCD damage after a certain
                                #  point in its life
                            elif "mos2" in inst_lums:
                                chosen_lums = inst_lums["mos2"]
                            elif "mos1" in inst_lums:
                                chosen_lums = inst_lums["mos1"]
                            else:
                                chosen_lums = None
                        else:
                            # TODO THIS ISN'T NECESSARILY THE WAY I WANT TO DO THIS
                            chosen_lums = processed_lums

                        ann_lums[int(row["ann_id"])] = chosen_lums
                        ann_res[int(row["ann_id"])] = global_results
                        fit_data.close()

                    if assign_res:
                        try:
                            rel_ann_sp.add_fit_data(model, ann_res, ann_lums, obs_order, fit_conf)
                        except ValueError:
                            # If the results dictionaries don't have the right number of entries a value error may be
                            #  thrown
                            pass

                # ------------ CROSS-ARF ANNULAR FIT READ IN ------------
                carf_cur_fit_inv = cur_fit_inv[cur_fit_inv["type"] == "ann_carf"]

                # _row_ind variable name lets the linter know we won't be using it during the loop
                for _row_ind, row in carf_cur_fit_inv.iterrows():
                    # Grab the relevant annular spectrum - passing telescope here isn't strictly
                    #  necessary, as the spectrum-set IDs are unique identifiers, but it is a helpful
                    #  visual reminder that we are in the telescope loop.
                    rel_ann_sp = self.get_annular_spectra(set_id=row["set_ident"], telescope=tel)

                    # We'll read out some key information from the row into variables to make our life a little neater
                    fit_file = os.path.join(OUTPUT, tel, "XSPEC", self.name, row["results_file"])
                    spec_key = row["spec_key"]
                    fit_conf = row["fit_conf_key"]
                    fit_ois = np.array(row["obs_ids"].split("/")).flatten()
                    fit_insts = np.array(row["insts"].split("/")).flatten()

                    oi_dict = {
                        oi: list(fit_insts[np.argwhere(fit_ois == oi).T[0]].astype(str)) for oi in list(set(fit_ois))
                    }

                    # Now we check to see if the same observations are associated with the source currently as they
                    #  were at the time of the original fit - if they are not, then we are stopping the load process
                    #  here and moving onto the next entry
                    if oi_dict != self.instruments[tel]:
                        continue

                    # Load in the results table
                    fit_data = FITS(fit_file)
                    global_results = fit_data["RESULTS"][0]
                    model = global_results["MODEL"].strip(" ")

                    inst_lums = {ann_id: {} for ann_id in rel_ann_sp.annulus_ids}
                    obs_order = {int(an_id): [] for an_id in rel_ann_sp.annulus_ids}

                    assign_res = True
                    rel_sps = []
                    # The _line_ind variable name tells the linter we won't use the variable in the loop
                    for _line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                        spec_info = line["SPEC_PATH"].strip(" ").split("/")[-1].split("_")
                        sp_oi, sp_inst = spec_info[:2]
                        sp_ann_id = int(spec_info[-2])

                        try:
                            rel_sp = rel_ann_sp.get_spectra(sp_ann_id, sp_oi, sp_inst)
                        except NoProductAvailableError:
                            assign_res = False
                            break

                        rel_sps.append(rel_sp)

                    if not assign_res:
                        break

                    for line_ind, line in enumerate(fit_data["SPEC_INFO"]):
                        rel_sp = rel_sps[line_ind]

                        # Adds information from this fit to the spectrum object.
                        rel_sp.add_fit_data(str(model), line, fit_data["PLOT" + str(line_ind + 1)], fit_conf)

                        obs_order[rel_sp.annulus_ident].append([rel_sp.obs_id, rel_sp.instrument])

                        # The add_fit_data method formats the luminosities nicely, so we grab them back out
                        #  to help grab the luminosity needed to pass to the source object 'add_fit_data' method
                        processed_lums = rel_sp.get_luminosities(model, fit_conf=fit_conf)
                        if rel_sp.instrument not in inst_lums[rel_sp.annulus_ident]:
                            inst_lums[rel_sp.annulus_ident][rel_sp.instrument] = processed_lums

                    # Ideally the luminosity reported in the source object will be a PN lum, but its not impossible
                    #  that a PN value won't be available. - it shouldn't matter much, lums across the cameras are
                    #  consistent
                    chosen_lums = {}
                    for cur_ann_id in inst_lums:
                        if tel == "xmm":
                            if "pn" in inst_lums[cur_ann_id]:
                                cur_chos_lum = inst_lums[cur_ann_id]["pn"]
                            elif "mos2" in inst_lums[cur_ann_id]:
                                cur_chos_lum = inst_lums[cur_ann_id]["mos2"]
                            else:
                                cur_chos_lum = inst_lums[cur_ann_id]["mos1"]
                        else:
                            # TODO THIS MIGHT BE COMPLETELY WRONG - WAS ADDED DURING THE MERGE
                            #  BETWEEN XGA-MM AND THE NEW FIT_CONF CAPABILITIES
                            cur_chos_lum = list(inst_lums[cur_ann_id].values())[0]
                        chosen_lums[cur_ann_id] = cur_chos_lum

                    # Here our main problem is untangling the parameters in the results table for this fit, as
                    #  we need to be able to assign them to our N annuli. This starts by reading out all
                    #  the column names, and figuring out where the fit parameters (which will be relevant
                    #  to a particular annulus) start.
                    col_names = np.array(global_results.dtype.names)
                    # We know that fit parameters start after the DOF entry, because that is how we designed
                    #  the output files, so we can figure out what index to split on that will let us get
                    #  fit parameters in one array and the general parameters in the other.
                    arg_split = np.argwhere(col_names == "DOF")[0][0]
                    # We split off the columns that aren't parameters
                    not_par_names = col_names[: arg_split + 1]
                    # Then we tile them, as we're going to be reading out these values repeatedly (i.e. N times
                    #  where N is the number of annuli). Strictly speaking all the goodness of fit info is not
                    #  for individual annuli like it is when we don't cross-arf-fit, but the annular spectrum
                    #  still expects there to be an entry per annulus
                    not_par_names = np.tile(not_par_names[..., None], rel_ann_sp.num_annuli).T
                    # We select only the column names which were fit parameters, these we need to split up
                    #  by figuring out which belong to each annulus
                    col_names = col_names[arg_split + 1 :]
                    # Now we figure out how many parameters per annuli there are, this approach is valid
                    #  because the model setups of each annuli are going to be identical
                    par_per_ann = len(col_names) / rel_ann_sp.num_annuli
                    if (par_per_ann % 1) != 0:
                        raise XGADeveloperError(
                            "Assigning results to annular spectrum after cross-arf fit"
                            " has resulted in a non-integer number of parameters per"
                            " annulus. This is the fault of the developers."
                        )
                    # Now we can split the parameter names into those that belong with each
                    par_for_ann = col_names.reshape(rel_ann_sp.num_annuli, int(par_per_ann))
                    # Now we're adding the not-fit-parameters back on to the front of each row - that way
                    #  the not-fit-parameter info will be added into each annulus' information to be passed
                    #  to the annular spectrum
                    par_for_ann = np.concatenate([not_par_names, par_for_ann], axis=1)

                    # Then we put the results in a dictionary, the way the annulus wants it
                    ann_results = {
                        ann_id: fit_data["RESULTS"][par_for_ann[ann_id]][0] for ann_id in rel_ann_sp.annulus_ids
                    }

                    rel_ann_sp.add_fit_data(model, ann_results, chosen_lums, obs_order, fit_conf)
                    fit_data.close()

            os.chdir(og_dir)

            # And finally loading in any conversion factors that have been calculated using XGA's fakeit interface
            if os.path.exists(OUTPUT + f"{tel}/XSPEC/" + self.name) and read_fits and load_spectra:
                conv_factors = [
                    OUTPUT + f"{tel}/XSPEC/" + self.name + "/" + f
                    for f in os.listdir(OUTPUT + f"{tel}/XSPEC/" + self.name)
                    if ".xcm" not in f and "conv_factors" in f
                ]

                # We figure out how long the ObsIDs should be for the current telescope, helps parse the
                #  daft way I made XGA save these conversion files, and that I'm now too lazy to change
                rel_re = OBS_ID_REGEX[tel]
                # We're going to assume we always pad the ObsIDs out to their maximum allowable length
                re_len_seg = rel_re.split("{")[-1].replace("}", "").replace("$", "").split(",")
                rel_oi_len = max([int(re_len) for re_len in re_len_seg])

                for conv_path in conv_factors:
                    res_table = pd.read_csv(conv_path, dtype={"lo_en": str, "hi_en": str})
                    # Gets the model name from the file name of the output results table
                    model = conv_path.split("_")[-4]
                    # We can infer the storage key from the name of the results table, just makes it easier to
                    #  grab the correct spectra
                    storage_key = conv_path.split("/")[-1].split(self.name)[-1][1:].split(model)[0][:-1]

                    # Grabs the ObsID+instrument combinations from the headers of the csv. Makes sure they are unique
                    #  by going to a set (because there will be two columns for each ObsID+Instrument, rate and Lx)
                    # First two columns are skipped because they are energy limits
                    combos = list(set([c.split("_")[1] for c in res_table.columns[2:]]))
                    # Parsing out the ObsID and instrument information

                    # Getting the spectra for each column, then assigning rates and luminosities.
                    # Due to the danger of a fit using a piece of data (an ObsID-instrument combo) that isn't currently
                    #  associated with the source, we first fetch the spectra, then in a second loop we assign the
                    #  factors
                    rel_spec = []
                    try:
                        for comb in combos:
                            # We figure out the ObsID and instrument we need to fetch the spectrum for
                            if "combinedcombined" in comb:
                                rel_obsid = "combined"
                                rel_inst = "combined"
                                prod_fetch_key = "combined_spectrum"
                            elif comb[:8] == "combined":
                                rel_obsid = "combined"
                                rel_inst = comb[8:]
                                prod_fetch_key = "combined_spectrum"
                            else:
                                rel_obsid = comb[:rel_oi_len]
                                rel_inst = comb[rel_oi_len:]
                                prod_fetch_key = "spectrum"

                            spec = self.get_products(prod_fetch_key, rel_obsid, rel_inst, extra_key=storage_key)[0]
                            rel_spec.append(spec)

                        for comb_ind, comb in enumerate(combos):
                            rel_spec[comb_ind].add_conv_factors(
                                res_table["lo_en"].values,
                                res_table["hi_en"].values,
                                res_table[f"rate_{comb}"].values,
                                res_table[f"Lx_{comb}"].values,
                                model,
                            )

                    # This triggers in the case of something like issue #738, where a previous fit used data that is
                    #  not loaded into this source (either because it was manually removed, or because the central
                    #  position has changed etc.)
                    except (NotAssociatedError, IndexError):
                        warn_text = (
                            f"An existing XSPEC simulation result for {self.name} could not be loaded "
                            "due to a mismatch in available data"
                        )
                        if not self._samp_member:
                            warn(warn_text, stacklevel=2)
                        else:
                            self._supp_warn.append(warn_text)

    def _load_regions(self, reg_paths: dict) -> tuple[dict, dict]:
        """
        An internal method that reads and parses region files found for observations associated with this source.
        Also computes simple matches to find regions likely to be related to the source. This is done for each
        observation of each telescope that has been identified as relevant.

        :param dict reg_paths: A nested dictionary, where top level keys are telescope names, lower level keys
            are ObsIDs, and their values are region file paths (or None if the region file does not exist).
        :return: Two nested dictionaries, the first contains the regions for each of the ObsIDs and the second
            contains the regions that have been very simply matched to the source. These should be ordered from
            closest to furthest from the passed source coordinates. The top level keys are telescope names, the
            lower level keys are ObsIDs, and the values are arrays of either region objects or boolean flags.
        :rtype: Tuple[dict, dict]
        """
        # We set up the dictionaries that are to be returned by this method - one for all the region objects that
        #  have been read in, and one for the basic separation-based initial matches that this does between the
        #  user-defined coordinate and the regions. The top level keys are telescopes with dictionaries as
        #  values, the lower level keys are ObsIDs with lists of region objects (or boolean flags for the
        #  match_dict) as values
        reg_dict: dict[str, dict] = {tel: {} for tel in reg_paths}
        match_dict: dict[str, dict] = {tel: {} for tel in reg_paths}

        # The input reg_dict is a dictionary of telescopes, which each have an entry of a dictionary of ObsIDs, and
        #  the values for those ObsID keys is a path to a region file for that ObsID
        for tel in reg_paths:
            # Iterate through the ObsIDs for the current telescope
            for obs_id in reg_paths[tel]:
                # Read out the original region file path from the dictionary
                reg_file = reg_paths[tel][obs_id]
                # We make a local copy of the region file if the original file path exists and if a local copy
                #  DOESN'T already exist
                reg_copy_path = OUTPUT + tel + f"/{obs_id}/{obs_id}_xga_copy.reg"
                # If the reg_file entry in the dictionary for this telescope-ObsID is not None, then we don't need
                #  to check that it exists because that already happened in the initial_products method.
                if reg_file is not None and not os.path.exists(reg_copy_path):
                    # A local copy of the region file is made and used in place of the original - this is because
                    #  parts of XGA can modify it
                    copyfile(reg_file, reg_copy_path)
                    # Regions dictionary updated with path to local region file, if it exists
                    reg_dict[tel][obs_id] = reg_copy_path
                    reg_file = reg_copy_path
                # In the case where there is already a local copy of the region file
                elif reg_file is not None and os.path.exists(reg_copy_path):
                    reg_dict[tel][obs_id] = reg_copy_path
                    reg_file = reg_copy_path

                # Read in the custom region file associated with this source - they are currently on a telescope
                #  level due to the different observational characteristics that might be present for different
                #  telescopes (e.g. different angular resolutions)
                custom_regs = Regions.read(
                    OUTPUT + f"{tel}/regions/{self.name}/{self.name}_custom.reg", format="ds9"
                ).regions

                if not all([isinstance(reg, SkyRegion) for reg in custom_regs]):
                    # What the error says really - we only want custom sources defined in ra-dec coords, not telescope
                    #  specific coordinates
                    raise TypeError("Custom sources can only be defined in RA-Dec coordinates.")

                if reg_file is not None:
                    # With the newer versions of regions we're now using, there is an explicit check for width and
                    #  height of regions being positive (definitely a good idea) - finding such a region in a file
                    #  will trigger a ValueError, and I'd like to catch it and add more context
                    try:
                        ds9_regs = Regions.read(reg_paths[tel][obs_id], format="ds9").regions
                    except ValueError as err:
                        err.args = (err.args[0] + f"- {obs_id} is the associated ObsID.",)
                        raise err

                    # Grab all images for the ObsID, instruments across an ObsID have the same WCS (other than in cases
                    #  where they were generated with different resolutions).
                    #  TODO see issue #908, figure out how to support different resolutions of image
                    try:
                        ims = (
                            self.get_images(obs_id, telescope=tel)
                            if not COMBINED_INSTS[tel]
                            else self.get_images(obs_id, telescope=tel, inst="combined")
                        )
                    except NoProductAvailableError as im_err:
                        raise NoProductAvailableError(
                            f"There is no image available for {tel}-{obs_id}, associated "
                            f"with {self.name}. An image is currently required to check for sky "
                            "coordinates being present within a sky region - though "
                            "hopefully no-one will ever see this because I'll have fixed "
                            "it!"
                        ) from im_err
                        w = None
                    # In this case the try statement worked, and so we can extract the WCS from the image
                    else:
                        # It is possible that either a single image or a list of images have been returned
                        if isinstance(ims, list):
                            w = ims[0].radec_wcs
                        else:
                            w = ims.radec_wcs

                # In the case where there is no region file available to us, or the region file has no entries, then
                #  I just set the ds9_regs to [None] because I know the rest of the code can deal with that. It can't
                #  deal with an empty list
                if reg_file is None or len(ds9_regs) == 0:
                    ds9_regs = [None]

                if isinstance(ds9_regs[0], PixelRegion):
                    # If regions exist in pixel coordinates, we need an image WCS to convert them to RA-DEC, so we need
                    #  one of the images supplied in the config file, not anything that XGA generates.
                    #  But as this method is only run once, before XGA generated products are loaded in, it
                    #  should be fine
                    if w is None:
                        raise NoProductAvailableError(
                            f"There is no image available for observation {tel}-{obs_id} "
                            f"associated with {self.name}. An image is currently required to "
                            "translate pixel regions to "
                            "RA-DEC."
                        )
                    # We use the WCS that we've made sure is available to convert the pixel regions to RA-Dec
                    #  regions, and then we store them in the reg_dict
                    sky_regs = [reg.to_sky(w) for reg in ds9_regs]
                    # The reg_dict has keys for telescopes, and then lower level keys for ObsIDs
                    reg_dict[tel][obs_id] = np.array(sky_regs)
                elif isinstance(ds9_regs[0], SkyRegion):
                    # If the regions are already in sky coordinates then all is well
                    reg_dict[tel][obs_id] = np.array(ds9_regs)
                else:
                    # So there is an entry in this for EVERY ObsID
                    reg_dict[tel][obs_id] = np.array([None])

                # Here we add the custom sources to the source list, we know they are sky regions as we have
                #  already enforced it. If there was no region list for a particular ObsID (detected by the first
                #  entry in the reg dict being None) and there IS a custom region, we just replace the None with the
                #  custom region
                if reg_dict[tel][obs_id][0] is not None:
                    reg_dict[tel][obs_id] = np.append(reg_dict[tel][obs_id], custom_regs)
                elif reg_dict[tel][obs_id][0] is None and len(custom_regs) != 0:
                    reg_dict[tel][obs_id] = np.array(custom_regs)
                    # Currently if only custom_regions are used the variable w doesn't get defined,
                    # so we need to define it here
                    try:
                        ims = self.get_images(obs_id, telescope=tel)
                    except NoProductAvailableError as err:
                        raise NoProductAvailableError(
                            f"There is no image available for {tel}-{obs_id}, associated "
                            f"with {self.name}. An image is currently required to check for sky "
                            "coordinates being present within a sky region - though "
                            "hopefully no-one will ever see this because I'll have fixed "
                            "it!"
                        ) from err
                        w = None
                    # In this case the try statement worked, and so we can extract the WCS from the image
                    else:
                        # It is possible that either a single image or a list of images have been returned
                        if isinstance(ims, list):
                            w = ims[0].radec_wcs
                        else:
                            w = ims.radec_wcs

                else:
                    reg_dict[tel][obs_id] = np.array([None])

                # I'm going to ensure that all regions are elliptical, I don't want to hunt through every place in XGA
                #  where I made that assumption
                for reg_ind, reg in enumerate(reg_dict[tel][obs_id]):
                    if isinstance(reg, CircleSkyRegion):
                        # Multiply radii by two because the ellipse based sources want HEIGHT and WIDTH, not RADIUS
                        # Give small angle (though won't make a difference as circular) to avoid problems with angle=0
                        #  that I've noticed previously
                        new_reg = EllipseSkyRegion(reg.center, reg.radius * 2, reg.radius * 2, Quantity(3, "deg"))
                        new_reg.visual["edgecolor"] = reg.visual["edgecolor"]
                        new_reg.visual["facecolor"] = reg.visual["facecolor"]
                        reg_dict[tel][obs_id][reg_ind] = new_reg

                # Hopefully this bodge doesn't have any unforeseen consequences
                if reg_dict[tel][obs_id][0] is not None and len(reg_dict[tel][obs_id]) > 1:
                    # Quickly calculating the distance between source and center of regions, then sorting
                    # and getting indices. Then we only match to the closest 5 regions. The distances are
                    #  bound to a typed list first so mypy resolves np.array against a concrete list type
                    #  rather than falling back to List[Never] on the bare comprehension
                    distances: list[float] = [
                        _dist_from_source(*self._ra_dec, r)  # type: ignore[call-arg]
                        for r in reg_dict[tel][obs_id]
                    ]
                    diff_sort = np.array(distances).argsort()

                    # Unfortunately, due to a limitation of the regions module, we need images
                    #  to do this contains match...
                    within = np.array(
                        [
                            reg.contains(SkyCoord(*self._ra_dec, unit="deg"), w)
                            for reg in reg_dict[tel][obs_id][diff_sort[0:5]]
                        ]
                    )

                    # Make sure to re-order the region list to match the sorted within array
                    reg_dict[tel][obs_id] = reg_dict[tel][obs_id][diff_sort]

                    # Expands it so it can be used as a mask on the whole set of regions for this observation
                    within = np.pad(within, [0, len(diff_sort) - len(within)])
                    match_dict[tel][obs_id] = within
                # In the case of only one region being in the list, we simplify the above expression
                elif reg_dict[tel][obs_id][0] is not None and len(reg_dict[tel][obs_id]) == 1:
                    if reg_dict[tel][obs_id][0].contains(SkyCoord(*self._ra_dec, unit="deg"), w):
                        match_dict[tel][obs_id] = np.array([True])
                    else:
                        match_dict[tel][obs_id] = np.array([False])
                else:
                    match_dict[tel][obs_id] = np.array([False])

        return reg_dict, match_dict

    def _source_type_match(self, source_type: str) -> tuple[dict, dict, dict]:
        """
        A method that looks for matches not just based on position, but also on the type of source
        we want to find. Finding no matches is allowed, but the source will be declared as undetected.
        An error will be thrown if more than one match of the correct type per observation is found.

        :param str source_type: Should either be ext or pnt, describes what type of source I
            should be looking for in the region files.
        :return: A dictionary containing the matched region for each ObsID + a combined region, another
            dictionary containing any sources that matched to the coordinates and weren't chosen,
            and a final dictionary with sources that aren't the target, or in the 2nd dictionary.
        :rtype: Tuple[Dict, Dict, Dict]
        """
        # Definitions of the colours of XCS regions can be found in the thesis of Dr Micheal Davidson
        #  University of Edinburgh - 2005. These are the default XGA colour meanings
        # Red - Point source
        # Green - Extended source
        # Magenta - PSF-sized extended source
        # Blue - Extended source with significant point source contribution
        # Cyan - Extended source with significant Run1 contribution
        # Yellow - Extended source with less than 10 counts
        try:
            # Gets the allowed colours for the current source type
            allowed_colours = SRC_REGION_COLOURS[source_type]
        except KeyError as err:
            raise ValueError(
                f"{source_type} is not a recognised source type, please don't use this internal function!"
            ) from err

        # Here we store the actual matched sources
        results_dict: dict[str, dict] = {tel: {} for tel in self.telescopes}
        # And in this one go all the sources that aren't the matched source, we'll need to subtract them.
        anti_results_dict: dict[str, dict] = {tel: {} for tel in self.telescopes}
        # Sources in this dictionary are within the target source region AND matched to initial coordinates,
        # but aren't the chosen source.
        alt_match_dict: dict[str, dict] = {tel: {} for tel in self.telescopes}
        # Goes through all the telescopes and ObsIDs associated with this source, and checks if they have regions
        #  If not, then Nones are added to the various dictionaries, otherwise you end up with a list of regions
        #  with missing ObsIDs

        for tel in self.telescopes:
            for obs in self.obs_ids[tel]:
                if obs in self._initial_regions[tel]:
                    # This sets up an array of matched regions, accounting for the problems that can occur when
                    #  there is only one region in the region list (numpy's indexing gets very angry). The array
                    #  of matched region(s) set up here is used in this method.
                    if len(self._initial_regions[tel][obs]) == 1 and not self._initial_region_matches[tel][obs][0]:
                        init_region_matches = np.array([])
                    elif len(self._initial_regions[tel][obs]) == 1 and self._initial_region_matches[tel][obs][0]:
                        init_region_matches = self._initial_regions[tel][obs]
                    elif len(self._initial_regions[tel][obs][self._initial_region_matches[tel][obs]]) == 0:
                        init_region_matches = np.array([])
                    else:
                        init_region_matches = self._initial_regions[tel][obs][self._initial_region_matches[tel][obs]]

                    # If there are no matches then the returned result is just None.
                    if len(init_region_matches) == 0:
                        results_dict[tel][obs] = None
                    else:
                        interim_reg = []
                        # The only solution I could think of is to go by the XCS standard of region files, so green
                        #  is extended, red is point etc. - not ideal but I'll just explain in the documentation
                        # for entry in self._initial_regions[obs][self._initial_region_matches[obs]]:
                        for entry in init_region_matches:
                            if entry.visual["edgecolor"] in allowed_colours:
                                interim_reg.append(entry)

                        # Different matching possibilities
                        if len(interim_reg) == 0:
                            results_dict[tel][obs] = None
                        elif len(interim_reg) == 1:
                            results_dict[tel][obs] = interim_reg[0]
                        # Matching to multiple sources would be very problematic, so throw an error
                        elif len(interim_reg) > 1 and source_type == "pnt":
                            # I made the _load_regions method sort the outputted region dictionaries by distance
                            #  from the input coordinates, so I know that the 0th entry will be the closest to the
                            #  source coords. Hence I choose that one for pnt source multi-matches like this, see
                            #  comment 2 of issue #639 for an example.
                            results_dict[tel][obs] = interim_reg[0]
                            warn_text = (
                                f"{len(interim_reg)} matches for the point source {self.name} are found in "
                                f"the {tel}-{obs} region file. The source nearest to the passed coordinates is "
                                f"accepted, all others will be placed in the alternate match category and will "
                                f"not be removed by masks."
                            )
                            if not self._samp_member:
                                warn(warn_text, stacklevel=2)
                            else:
                                self._supp_warn.append(warn_text)

                        elif len(interim_reg) > 1 and source_type == "ext":
                            # raise MultipleMatchError("More than one match for {n} is found in the region file "
                            #                          "for observation {t}-{o}, this cannot yet be dealt with "
                            #                          "for extended sources.".format(o=obs, n=self.name, t=tel))

                            results_dict[tel][obs] = interim_reg[0]
                            warn_text = (
                                f"{len(interim_reg)} matches for the extended source {self.name} are found in "
                                f"the {tel}-{obs} region file. The source nearest to the passed coordinates is "
                                f"accepted, all others will be placed in the alternate match category and will "
                                f"not be removed by masks."
                            )
                            if not self._samp_member:
                                warn(warn_text, stacklevel=2)
                            else:
                                self._supp_warn.append(warn_text)

                    # Alt match is used for when there is a secondary match to a point source
                    alt_match_reg = [entry for entry in init_region_matches if entry != results_dict[tel][obs]]
                    alt_match_dict[tel][obs] = alt_match_reg

                    # These are all the sources that aren't a match, and so should be removed from any analysis
                    not_source_reg = [
                        reg
                        for reg in self._initial_regions[tel][obs]
                        if reg != results_dict[tel][obs] and reg not in alt_match_reg
                    ]
                    anti_results_dict[tel][obs] = not_source_reg

                else:
                    results_dict[tel][obs] = None
                    alt_match_dict[tel][obs] = []
                    anti_results_dict[tel][obs] = []

        return results_dict, alt_match_dict, anti_results_dict

    def _generate_interloper_mask(self, mask_image: Image, region_distance: Quantity | None = None) -> ndarray:
        """
        An internal method to create masks for the removal of contaminating sources - the passed image is used both
        to provide dimension/WCS information, but also to identify the telescope used for the image. Regions are
        kept separate across telescopes.

        :param Image mask_image: The image for which to create the interloper mask.
        :param Quantity region_distance: The distance from the central coordinate within which contaminating
            regions will be included in this mask. Introduced as a counter to the very large numbers of regions
            associated with eROSITA observations. Default is None, in which case all contaminating regions will be
            included in the mask.
        :return: A numpy array of 0s and 1s which acts as a mask to remove interloper sources.
        :rtype: ndarray
        """
        # This is the array that the mask gets built in - initially all ones and as we move through the regions we
        #  start to set the bits that need to be excluded to zero
        mask = np.ones(mask_image.shape)
        if mask_image.telescope is None:
            raise XGADeveloperError("Mask image has no associated telescope.")
        inter_regs = self.interloper_regions[mask_image.telescope]

        # If a region inclusion distance has not been set, then we create a mask of all True so that all regions
        #  are included in the final mask
        if region_distance is None:
            for_mask = np.full(len(inter_regs), True)
        # However, if an inclusion distance has been passed, we use it to create a True-False array to define which
        #  regions we want to include.
        else:
            #  Bind the distances to a typed list first so mypy resolves np.array against a concrete
            #  list type rather than falling back to List[Never] on the bare comprehension
            distances: list[float] = [
                _dist_from_source(*self._ra_dec, r)  # type: ignore[call-arg]
                for r in inter_regs
            ]
            for_mask = Quantity(np.array(distances)) < region_distance

        # TODO Maybe this is a candidate for some intelligent multi-threading?
        for r in np.array(inter_regs)[for_mask]:
            if r is not None:
                # The central coordinate of the current region
                c = Quantity([r.center.ra.value, r.center.dec.value], "deg")
                try:
                    # Checks if the central coordinate can be converted to pixels for the mask_image, if it fails then
                    #  its likely off of the image, as a ValueError will be thrown if a pixel coordinate is less
                    #  than zero, or greater than the size of the image in that axis
                    mask_image.coord_conv(c, "pix")
                    pr = r.to_pixel(mask_image.radec_wcs)

                    # If the rotation angle is zero then the conversion to mask by the regions module will be upset,
                    #  so I perturb the angle by 0.1 degrees
                    if isinstance(pr, EllipsePixelRegion) and pr.angle.value == 0:
                        pr.angle += Quantity(0.1, "deg")

                    mask[pr.to_mask().to_image(mask_image.shape) != 0] = 0
                except ValueError:
                    pass

        # masks = [reg.to_pixel(mask_image.radec_wcs).to_mask().to_image(mask_image.shape)
        #          for reg in self._interloper_regions if reg is not None]
        # interlopers = sum([m for m in masks if m is not None])
        #
        # mask[interlopers != 0] = 0

        return mask

    @staticmethod
    def _interloper_sas_string(reg: EllipseSkyRegion, im: Image, output_unit: UnitBase | str) -> str:
        """
        Converts ellipse sky regions into SAS region strings for use in SAS tasks.

        :param EllipseSkyRegion reg: The interloper region to generate a SAS string for
        :param Image im: The XGA image to use for coordinate conversion.
        :param UnitBase/str output_unit: The output unit for this SAS region, either xmm_sky or xmm_det.
        :return: The SAS string region for this interloper
        :rtype: str
        """
        # TODO METHODS LIKE THIS DO NOT BELONG IN THE SOURCE CLASS - THEY SHOULD ACT ON THE SOURCE CLASS, PARTICULARLY
        #  NOW THAT WE'RE GOING TO SUPPORTING DIFFERENT TELESCOPES
        if output_unit == xmm_det:
            c_str = "DETX,DETY"
            raise NotImplementedError(
                "This coordinate system is not yet supported, and isn't a priority. Please "
                "submit an issue on https://github.com/DavidT3/XGA/issues if you particularly "
                "want this."
            )
        elif output_unit == xmm_sky:
            c_str = "X,Y"
        else:
            raise NotImplementedError(
                "Only detector and sky coordinates are currently supported for generating SAS region strings."
            )

        cen = Quantity([reg.center.ra.value, reg.center.dec.value], "deg")
        sky_to_deg = sky_deg_scale(im, cen).value
        conv_cen = im.coord_conv(cen, output_unit)
        # Have to divide the width by two, I need to know the half-width for SAS regions, then convert
        #  from degrees to XMM sky coordinates using the factor we calculated in the main function
        w = (reg.width.to("deg").value / 2 / sky_to_deg).round(4)
        # We do the same for the height
        h = (reg.height.to("deg").value / 2 / sky_to_deg).round(4)
        if w == h:
            shape_str = "(({t}) IN circle({cx},{cy},{r}))"
            shape_str = shape_str.format(t=c_str, cx=conv_cen[0].round(4).value, cy=conv_cen[1].round(4).value, r=h)
        else:
            # The rotation angle from the region object is in degrees already
            shape_str = (
                f"(({c_str}) IN ellipse({conv_cen[0].round(4).value},{conv_cen[1].round(4).value},"
                f"{w},{h},{reg.angle.round(4).value}))"
            )
        return shape_str

    def _get_phot_prod(
        self,
        prod_type: str,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
    ) -> Image | ExpMap | RateMap | list[Image] | list[ExpMap] | list[RateMap]:
        """
        An internal method that is the basis of the get_images, get_expmaps, and get_ratemaps methods.

        :param str prod_type: XGA name for the type of phot product to be retrieved.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all images/expmaps/ratemaps matching the other criteria will be returned.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all images/expmaps/ratemaps matching the other criteria will be returned.
        :param Quantity lo_en: The lower energy limit of the images/expmaps/ratemaps you wish to
            retrieve, the default is None (which will retrieve all images/expmaps/ratemaps regardless of
            energy limit).
        :param Quantity hi_en: The upper energy limit of the images/expmaps/ratemaps you wish to
            retrieve, the default is None (which will retrieve all images/expmaps/ratemaps regardless of
            energy limit).
        :param bool psf_corr: Sets whether you wish to retrieve a PSF corrected images/ratemaps or not.
        :param str psf_model: If the images/ratemaps you want are PSF corrected, this is the PSF model used.
        :param int psf_bins: If the images/ratemaps you want are PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the images/ratemaps you want are PSF corrected, this is the algorithm used.
        :param int psf_iter: If the images/ratemaps you want are PSF corrected, this is the number of iterations.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is
            None, which means all images/expmaps/ratemaps matching the other criteria will be returned.
        :return: An XGA Image/RateMap/ExpMap object (if there is an exact match), or a list of XGA
            Image/RateMap/ExpMap objects (if there were multiple matching products).
        :rtype: Union[Image, ExpMap, RateMap, List[Image], List[ExpMap], List[RateMap]]
        """
        # Combined products are those where the obs_id equals 'combined', and we want to make sure that they
        #  have the combined_ prefix on their product type key
        if obs_id == "combined" and not prod_type.startswith("combined_"):
            prod_type = "combined_" + prod_type
            warn(
                "A request for a combined ObsID product was made without the 'combined_' prefix in the product type; "
                "this has been corrected, but please contact the developers.",
                stacklevel=2,
            )

        # Checks to make sure that an allowed combination of lo_en and hi_en has been passed.
        if lo_en is None and hi_en is None:
            # Sets a flag to tell the rest of the method whether we have energy lims or not
            with_lims = False
        elif lo_en is not None and hi_en is not None:
            with_lims = True
            lo_en = lo_en.to("keV")
            hi_en = hi_en.to("keV")
        else:
            raise ValueError(
                f"'lo_en' ({lo_en}) and hi_en ({hi_en}) must be either BOTH None or BOTH an Astropy quantity."
            )

        # Type check psf_corr - had some instances where None was being passed in silently, which
        #  will stop any product being returned by this method.
        if not isinstance(psf_corr, bool):
            raise TypeError(f"Value passed to 'psf_corr' ({psf_corr}) must be a boolean variable.")

        # If we are looking for a PSF corrected product then we check the product type
        #  The use of np.char like that means we can catch when the product type has been
        #  passed as 'combined_image' and 'combined_ratemap' as well
        if psf_corr and not (np.char.find(prod_type, ["image", "ratemap"]) != -1).any():
            raise ValueError(
                "We only recognize PSF correction for product keys containing 'image' "
                "or 'ratemap' - contact the developers if you think this is in error."
            )

        broad_matches = self.get_products(prod_type, obs_id, inst, telescope=telescope)
        # Check the types return from the get method, mostly to make the static type checker happy
        filt_broad_matches = [p for p in broad_matches if isinstance(p, Image)]
        if len(filt_broad_matches) != len(broad_matches):
            types_matched_prods = [type(en) for en in broad_matches]
            raise TypeError(
                f"Expected a list of objects sub-classed from Image, instead there "
                f"are {set(types_matched_prods)} entries."
            )

        # If energy bounds were specified, we filter the products based on them
        if with_lims:
            filt_broad_matches = [
                en for en in filt_broad_matches if en.energy_bounds[0] == lo_en and en.energy_bounds[1] == hi_en
            ]

        # Then, if we have been asked to find only PSF corrected products we apply further filters. We also
        #  require that the PSF correction configuration information of selected products matches what was
        #  passed to this method.
        filt_broad_matches = [
            en
            for en in filt_broad_matches
            if en.psf_corrected == psf_corr
            and (
                not psf_corr
                or (
                    en.psf_model == psf_model
                    and en.psf_bins == psf_bins
                    and en.psf_algorithm == psf_algo
                    and en.psf_iterations == psf_iter
                )
            )
        ]

        # This part of the code ensures that if inst is None (the default), only products for 'real'
        #  instruments are returned. To retrieve a multi-instrument combined product, the user must
        #  explicitly specify inst='combined'.
        if inst is None:
            filt_broad_matches = [m_prod for m_prod in filt_broad_matches if m_prod.instrument != "combined"]

        if len(filt_broad_matches) == 0:
            raise NoProductAvailableError(f"Cannot find any {prod_type}s matching your input.")
        elif len(filt_broad_matches) == 1:
            return filt_broad_matches[0]
        else:
            return filt_broad_matches

    def _get_spec_prod(
        self,
        outer_radius: str | Quantity,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum | list[Spectrum]:
        """
        A useful method that wraps the get_products function to allow you to easily retrieve XGA Spectrum objects.
        Simply pass the desired ObsID/instrument, and the same settings you used to generate the spectrum, and the
        spectra(um) will be provided to you. If no match is found then a NoProductAvailableError will be raised.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectrum (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
            'region' is chosen (to use the regions in region files), then any inner radius will be ignored.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectrum (for instance 'r500' would be acceptable for a GalaxyCluster, or Quantity(300, 'kpc')). By
            default this is zero arcseconds, resulting in a circular spectrum.
        :param bool group_spec: Was the spectrum you wish to retrieve grouped?
        :param int min_counts: If the spectrum you wish to retrieve was grouped on minimum counts, what was
            the minimum number of counts?
        :param float min_sn: If the spectrum you wish to retrieve was grouped on minimum signal to noise, what was
            the minimum signal-to-noise.
        :param float over_sample: If the spectrum you wish to retrieve was over sampled, what was the level of
            over sampling used?
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned.
        :return: An XGA Spectrum object (if there is an exact match), or a list of XGA Spectrum objects (if there
            were multiple matching products).
        :rtype: Union[Spectrum, List[Spectrum]]
        """
        if isinstance(inner_radius, Quantity):
            inn_rad_num = self.convert_radius(inner_radius, "deg")
        elif isinstance(inner_radius, str):
            inn_rad_num = self.get_radius(inner_radius, "deg")
        else:
            raise TypeError("You may only pass a quantity or a string as inner_radius")

        if isinstance(outer_radius, Quantity):
            out_rad_num = self.convert_radius(outer_radius, "deg")
        elif isinstance(outer_radius, str):
            out_rad_num = self.get_radius(outer_radius, "deg")
        else:
            raise TypeError("You may only pass a quantity or a string as outer_radius")

        # If min_sn has been supplied, min_counts is automatically set to None so the user doesn't have to
        #  explicitly pass min_counts=None
        if min_sn is not None:
            min_counts = None

        # Checking spectrum generation inputs, and making sure they are in the right types
        over_sample = int(over_sample) if over_sample is not None else None
        min_counts = int(min_counts) if min_counts is not None else None
        min_sn = float(min_sn) if min_sn is not None else None

        # Combined products are those where EITHER obs_id OR inst (or both) equals 'combined'
        # This covers all three scenarios:
        # Combined products are those where the obs_id equals 'combined', and we want to make sure that they
        #  have the combined_ prefix on their product type key
        if obs_id == "combined":
            init_matched_prods = self.get_products("combined_spectrum", obs_id=obs_id, inst=inst, telescope=telescope)
        else:
            init_matched_prods = self.get_products("spectrum", obs_id=obs_id, inst=inst, telescope=telescope)

        # Check the types return from the get method, mostly to make the static type checker happy
        filt_matched_prods = [p for p in init_matched_prods if isinstance(p, Spectrum)]
        if len(filt_matched_prods) != len(init_matched_prods):
            types_matched_prods = [type(en) for en in init_matched_prods]
            raise TypeError(
                f"Expected a list of objects sub-classed from Spectrum, instead there "
                f"are {set(types_matched_prods)} entries."
            )

        # This part of the code ensures that if inst is None (the default), only products for 'real'
        #  instruments are returned. To retrieve a multi-instrument combined product, the user must
        #  explicitly specify inst='combined'.
        if inst is None:
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.instrument != "combined"]

        # Checking for matching radii first - this will likely whittle down the spectra best of all. We have
        #  had matching problems sometimes because of float precision (the last digit flips and is no longer
        #  an exact match to the other radius)
        filt_matched_prods = [
            m_prod
            for m_prod in filt_matched_prods
            if np.isclose(inn_rad_num, m_prod.inner_rad, rtol=0, atol=RAD_MATCH_PRECISION)
            and np.isclose(out_rad_num, m_prod.outer_rad, rtol=0, atol=RAD_MATCH_PRECISION)
        ]

        # Now we match central coordinates
        filt_matched_prods = [
            m_prod for m_prod in filt_matched_prods if (m_prod.central_coord == self.default_coord).all()
        ]

        # Separating the matching steps can also give us the opportunity to say exactly where matching failed
        #  in the future. Now we check for matches to the spectrum generation settings - in a for loop this time
        #  because we have to distinguish between searching for grouped and ungrouped spectra
        final_matched_prods = []
        for m_prod in filt_matched_prods:
            # If the current spectrum doesn't match user specified grouping (or not) boolean, we move on
            if not group_spec == m_prod.grouped:
                continue
            # Getting here means that the grouped status of the current spectrum matches the user
            #  specification, and then if they aren't grouped we don't need to do the other comparisons
            elif not group_spec:
                final_matched_prods.append(m_prod)
                continue

            # If we're here then we have to compare this spectrum's grouping settings to those passed by
            #  the user
            if min_counts == m_prod.min_counts and min_sn == m_prod.min_sn and over_sample == m_prod.over_sample:
                final_matched_prods.append(m_prod)

        if len(final_matched_prods) == 0:
            raise NoProductAvailableError("Cannot find any spectra matching your input.")
        elif len(final_matched_prods) == 1:
            return final_matched_prods[0]
        else:
            return final_matched_prods

    def _get_prof_prod(
        self,
        search_key: str,
        obs_id: str | None = None,
        inst: str | None = None,
        central_coord: Quantity | None = None,
        radii: Quantity | None = None,
        annuli_bound_radii: Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
        spec_model: str | None = None,
        spec_fit_conf: str | dict | None = None,
    ) -> BaseProfile1D | list[BaseProfile1D]:
        """
        The internal method which is the guts of get_profiles and get_combined_profiles. It parses the input and
        searches for full and partial matches in this source's product storage structure.

        :param str search_key: The exact search key which defined profile type, and whether it is combined or not.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned.
        :param Quantity central_coord: The central coordinate of the profile you wish to retrieve, the default
            is None which means the method will use the default coordinate of this source.
        :param Quantity radii: The central radii of the profile points, it is not likely that this option will be
            used often as you likely won't know the radial values a priori.
        :param Quantity annuli_bound_radii: The radial boundaries of the annuli of the profile you wish to
            retrieve, the inner and outer radii of the annuli (the centres of which can instead be passed to
            the 'radii' argument). The default is None, in which no matching on annuli radii will be performed.
        :param Quantity lo_en: The lower energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed hi_en must be too.
        :param Quantity hi_en: The higher energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed lo_en must be too.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned.
        :param str spec_model: The name of the spectral model from which the profile originates.
        :param str/dict spec_fit_conf: Only relevant to profiles that were generated from annular spectra, this
            uniquely identifies the configuration (start parameters, abundance tables, settings, etc.) of the
            spectral model fit to measure the properties used in this profile. Either a dictionary with keys being
            the names of parameters passed to the spectrum fitting function and values being the changed values (only
            values changed-from-default need be included) or a full string representation of the fit configuration.
        :return: An XGA profile object (if there is an exact match), or a list of XGA profile objects (if there
            were multiple matching products).
        :rtype: Union[BaseProfile1D, List[BaseProfile1D]]
        """
        # Just making sure it ends with profile before we pass to get_products
        if not search_key.endswith("_profile"):
            search_key += "_profile"

        # Combined products are those where the obs_id equals 'combined', and we want to make sure that they
        #  have the combined_ prefix on their product type key
        if obs_id == "combined" and not search_key.startswith("combined_"):
            search_key = "combined_" + search_key
            warn(
                "A request for a combined ObsID profile was made without the 'combined_' prefix in the "
                "product type; this has been corrected, but please contact the developers.",
                stacklevel=2,
            )

        # Show a warning if a strange profile type has been passed.
        if (prof_type := search_key.replace("combined_", "")) not in ALLOWED_PRODUCTS:
            prof_allowed = list(set([ptype for ptype in ALLOWED_PRODUCTS if "profile" in ptype]))
            warn(f"{prof_type} is not a recognized profile type; those are {prof_allowed}.", stacklevel=2)

        # Now we convert the input radii to degrees for future comparisons to profile annuli radii - whether those
        #  radii be annular bounds or central radii
        if all([radii is not None, annuli_bound_radii is not None]):
            raise ValueError(
                "Both the 'radii' and 'annuli_bound_radii' arguments are not None - please supply one or the other."
            )
        elif radii is not None:
            radii = self.convert_radius(radii, "deg")
        elif annuli_bound_radii is not None:
            annuli_bound_radii = self.convert_radius(annuli_bound_radii, "deg")

        # Fetch all the matching profiles for the specified telescope
        init_matched_prods = self.get_products(search_key, obs_id, inst, just_obj=True, telescope=telescope)

        # Check the types return from the get method, mostly to make the static type checker happy
        filt_matched_prods = [p for p in init_matched_prods if isinstance(p, BaseProfile1D)]
        if len(filt_matched_prods) != len(init_matched_prods):
            types_matched_prods = [type(en) for en in init_matched_prods]
            raise TypeError(
                f"Expected a list of objects sub-classed from BaseProfile1D, instead there "
                f"are {set(types_matched_prods)} entries."
            )

        # This part of the code ensures that if inst is None (the default), only products for 'real'
        #  instruments are returned. To retrieve a multi-instrument combined product, the user must
        #  explicitly specify inst='combined'.
        if inst is None:
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.instrument != "combined"]

        # The radii argument refers specifically to the central radii of annular bins, rather than the
        #  boundaries of those bins
        if radii is not None:
            # First we'll check which profiles have the same number of radii as those that have
            #  been passed in by the user
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if len(radii) == len(m_prod.radii)]
            # Then look for actual radii matches - we use the allclose() method here to check that the
            #  radii of the annuli are all within a very small tolerance of the passed radii. This is
            #  to head off problems we've had with float precision, the last digit of the float gets flipped
            #  and then exact comparisons no longer work
            filt_matched_prods = [
                m_prod
                for m_prod in filt_matched_prods
                if np.allclose(radii, m_prod.deg_radii, rtol=0, atol=RAD_MATCH_PRECISION)
            ]

        # This is the same check as above, but for annular boundary radii
        if annuli_bound_radii is not None:
            filt_matched_prods = [
                m_prod for m_prod in filt_matched_prods if len(annuli_bound_radii) == len(m_prod.annulus_bounds)
            ]

            filt_matched_prods = [
                m_prod
                for m_prod in filt_matched_prods
                if np.allclose(
                    annuli_bound_radii,
                    self.convert_radius(m_prod.annulus_bounds, "deg"),
                    rtol=0,
                    atol=RAD_MATCH_PRECISION,
                )
            ]

        # Now onto matching to some of the other information that may have been passed to this method
        # First the energy bounds, making sure we convert the input energy to keV
        if lo_en is not None:
            lo_en = lo_en.to("keV")
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.energy_bounds[0] == lo_en]
        if hi_en is not None:
            hi_en = hi_en.to("keV")
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.energy_bounds[1] == hi_en]

        # The central coordinate is also checked against the current default coordinate if the
        #  user didn't pass anything else in to override that
        check_coord = self.default_coord if central_coord is None else central_coord
        filt_matched_prods = [m_prod for m_prod in filt_matched_prods if (m_prod.centre == check_coord).all()]

        # At this point, we might have to impose more checks on the keys of the identified products - if the
        #  user has passed information that indicates the profile originated from an annular spectrum, then the
        #  profile key will have an additional component that identifies the spectral model and fit configuration
        #  that it originates from.
        if spec_model is not None:
            filt_matched_prods = [p for p in filt_matched_prods if p.spec_model == spec_model]

        # Then the fit configuration
        if spec_fit_conf is not None:
            from ..xspec.fit import PROF_FIT_FUNC_MODEL_NAMES
            from ..xspec.fitconfgen import fit_conf_from_function

            # At this point we've already applied any constraints on the spectral model name, so we just
            #  cycle through the profiles, and see if any of their stored spectral fit configuration match the
            #  fit configuration that was passed to this method. We give the passed spec_fit_conf to the
            #  fit_conf_from_function function to ensure that fit configuration dictionaries are converted
            #  to full fit configuration keys
            new_matched_prods = []
            for p in filt_matched_prods:
                if p.spec_model is None:
                    continue
                try:
                    cur_gen_fit_conf = fit_conf_from_function(PROF_FIT_FUNC_MODEL_NAMES[p.spec_model], spec_fit_conf)
                    if cur_gen_fit_conf == p.spec_fit_conf:
                        new_matched_prods.append(p)

                # If there is a KeyError, that means that the passed spec_fit_conf isn't compatible with the
                #  model of the current profile, so we skip right on by
                except KeyError:
                    pass
            return new_matched_prods
        else:
            return filt_matched_prods

    def _get_lc_prod(
        self,
        outer_radius: str | Quantity | None = None,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        telescope: str | None = None,
    ) -> LightCurve | list[LightCurve] | AggregateLightCurve | list[AggregateLightCurve]:
        """
        A protected method to retrieve XGA LightCurve objects, the user should never interact with this directly.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(100, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all lightcurves matching the other criteria will be returned.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all lightcurves matching the other criteria will be returned.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(0, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param Quantity lo_en: The lower energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity time_bin_size: The time bin size used to generate the desired lightcurve. The default value
            is None, in which case all lightcurves matching other criteria will be retrieved.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned.
        :return: An XGA LightCurve object (if there is an exact match), or a list of XGA LightCurve objects (if there
            were multiple matching products), or a single/list of AggregateLightCurve objects.
        :rtype: Union[LightCurve, List[LightCurve], AggregateLightCurve, List[AggregateLightCurve]]
        """
        # We check the validity of the user inputs, before trying to retrieve any products
        inn_rad_num: Quantity | None = None
        if isinstance(inner_radius, Quantity):
            inn_rad_num = self.convert_radius(inner_radius, "deg")
        elif isinstance(inner_radius, str):
            inn_rad_num = self.get_radius(inner_radius, "deg")
        elif inner_radius is not None:
            raise TypeError("You may only pass a quantity, a string, or None as 'inner_radius'")

        out_rad_num: Quantity | None = None
        if isinstance(outer_radius, Quantity):
            out_rad_num = self.convert_radius(outer_radius, "deg")
        elif isinstance(outer_radius, str):
            out_rad_num = self.get_radius(outer_radius, "deg")
        elif outer_radius is not None:
            raise TypeError("You may only pass a quantity, a string, or None as 'outer_radius'")

        if time_bin_size is not None and not time_bin_size.unit.is_equivalent("s"):
            raise UnitConversionError("The 'time_bin_size' argument must be convertible to seconds.")

        if (lo_en is not None and not lo_en.unit.is_equivalent("keV")) or (
            hi_en is not None and not hi_en.unit.is_equivalent("keV")
        ):
            raise UnitConversionError("The 'lo_en' and 'hi_en' arguments must be convertible to keV.")

        # Set the search key to use for get_products
        search_key: Literal["combined_lightcurve", "lightcurve"] = (
            "combined_lightcurve" if obs_id == "combined" else "lightcurve"
        )

        # Grabbing every single lightcurve that matches ObsID, instrument, and telescope passed by the
        #  user (None by default) - we'll then sweep through whatever list is returned and narrow them down
        init_matched_prods = self.get_products(search_key, obs_id, inst, telescope=telescope)
        # Check the types return from the get method, mostly to make the static type checker happy
        filt_matched_prods = [p for p in init_matched_prods if isinstance(p, LightCurve)]
        if len(filt_matched_prods) != len(init_matched_prods):
            types_matched_prods = [type(en) for en in init_matched_prods]
            raise TypeError(
                f"Expected a list of objects sub-classed from LightCurve, instead there "
                f"are {set(types_matched_prods)} entries."
            )

        # This part of the code ensures that if inst is None (the default), only products for 'real'
        #  instruments are returned. To retrieve a multi-instrument combined product, the user must
        #  explicitly specify inst='combined'.
        if inst is None:
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.instrument != "combined"]

        # Checking for matching radii first - this will likely whittle down the LCs best of all. We have
        #  had matching problems sometimes because of float precision (the last digit flips and is no longer
        #  an exact match to the other radius)
        if inn_rad_num is not None:
            filt_matched_prods = [
                m_prod
                for m_prod in filt_matched_prods
                if np.isclose(inn_rad_num, m_prod.inner_rad, rtol=0, atol=RAD_MATCH_PRECISION)
            ]
        if out_rad_num is not None:
            filt_matched_prods = [
                m_prod
                for m_prod in filt_matched_prods
                if np.isclose(out_rad_num, m_prod.outer_rad, rtol=0, atol=RAD_MATCH_PRECISION)
            ]

        # Now we match central coordinates
        filt_matched_prods = [
            m_prod for m_prod in filt_matched_prods if (m_prod.central_coord == self.default_coord).all()
        ]

        # Comparing the user-input energy bounds to the lightcurves, making sure we convert the input energy to keV
        if lo_en is not None:
            lo_en = lo_en.to("keV")
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.energy_bounds[0] == lo_en]
        if hi_en is not None:
            hi_en = hi_en.to("keV")
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.energy_bounds[1] == hi_en]

        # And finally the time bin size matching
        if time_bin_size is not None:
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.time_bin_size == time_bin_size]

        if len(filt_matched_prods) == 0:
            raise NoProductAvailableError("Cannot find any lightcurves matching your input.")

        return filt_matched_prods

    @no_type_check  # We disable type checking here for now because this method is likely to be replaced
    def _all_peaks(self, method: str, source_type: str) -> None:
        """
        An internal method that finds the X-ray peaks for all the available telescopes, observations, and
        instruments, as well as the combined ratemap. Peak positions for individual ratemap products are allowed
        to not converge, and will just write None to the peak dictionary, but if the peak of the combined ratemap
        fails to converge an error will be thrown. The combined ratemap peak will also be stored by itself in an
        attribute, to allow a property getter easy access.

        :param str method: The method to be used for peak finding.
        :param str source_type: Whether the source is point or extended, as this affects how the find_peak method
            works. For extended it will be iterative, but not for the point source.
        """
        # TODO Make this all more elegant

        if self == BaseSource:
            raise TypeError("This internal method cannot be used from BaseSource!")

        if source_type not in ["extended", "point"]:
            raise ValueError("The 'source_type' argument must either be 'extended' or 'point'.")

        for tel in self.telescopes:
            try:
                comb_rt = self.get_combined_ratemaps(self._peak_lo_en, self._peak_hi_en, telescope=tel)
            except NoProductAvailableError:
                if self._use_peak and tel == "xmm":
                    # I didn't want to import this here, but otherwise circular imports become a problem
                    from xga.generate.sas import emosaic

                    emosaic(self, "image", self._peak_lo_en, self._peak_hi_en, disable_progress=True)
                    emosaic(self, "expmap", self._peak_lo_en, self._peak_hi_en, disable_progress=True)
                    comb_rt = self.get_combined_ratemaps(self._peak_lo_en, self._peak_hi_en, telescope=tel)

                # This part deals with eROSITA data - have to account for the fact that there may not be a combined
                #  image because it could just be on a single sky tile, and we haven't had to merge anything
                elif self._use_peak and (tel == "erosita" or tel == "erass"):
                    from xga.generate.esass import combine_phot_prod

                    combine_phot_prod(self, "image", self._peak_lo_en, self._peak_hi_en, disable_progress=True)

                    # Fetch the ratemap we wish to use - checking to see if there are multiple observations or not
                    if len(self.obs_ids[tel]) > 1:
                        comb_rt = self.get_combined_ratemaps(self._peak_lo_en, self._peak_hi_en, telescope=tel)
                    else:
                        comb_rt = self.get_ratemaps(
                            lo_en=self._peak_lo_en,
                            hi_en=self._peak_hi_en,
                            telescope=tel,
                            inst="combined" if COMBINED_INSTS[tel] else None,
                        )

                # This part deals with Chandra data
                elif self._use_peak and tel == "chandra":
                    warn_text = (
                        "Generating the combined images required for this is not yet supported for "
                        "Chandra - we will use the highest exposure ObsID instead - associated with source "
                        f"{self.name}"
                    )
                    if not self._samp_member:
                        warn(warn_text, stacklevel=2)
                    else:
                        self._supp_warn.append(warn_text)

                    # Imports here are because of circular import issues, but this function will make us the
                    #  individual images and exposure maps we need
                    from xga.generate.ciao import chandra_image_expmap

                    chandra_image_expmap(self, self._peak_lo_en, self._peak_hi_en, disable_progress=True)

                    # This snippet is how we deal with not being able to make combined ratemaps for Chandra right
                    #  now - it'll figure out which observation has the highest exposure at the source coord.
                    rel_rts = self.get_ratemaps(lo_en=self._peak_lo_en, hi_en=self._peak_hi_en, telescope=tel)
                    if not isinstance(rel_rts, list):
                        rel_rts = [rel_rts]
                    comb_rt = np.array(rel_rts)[
                        np.argmax([rt.expmap.get_exp(self.ra_dec).to("s").value for rt in rel_rts])
                    ]

                # Here we include a catch-all for when we might be developing and incorporating support for a new
                #  telescope (or one new to XGA at least)
                elif self._use_peak:
                    warn_text = (
                        f"Generating the combined images required for this is not supported for {tel} "
                        f"currently - associated with source {self.name}"
                    )
                    if not self._samp_member:
                        warn(warn_text, stacklevel=2)
                    else:
                        self._supp_warn.append(warn_text)
                    comb_rt = None
                else:
                    comb_rt = None

            # TODO return this to not checking if comb_rt is None once other telescopes fully supported
            if self._use_peak and comb_rt is not None and source_type == "extended":
                coord, near_edge, converged, cluster_coords, other_coords = self.find_peak(comb_rt, method=method)
                # Updating nH for new coord, probably won't make a difference most of the time
                self._nH = nh_lookup(coord)[0]

            elif self._use_peak and comb_rt is not None and source_type == "point":
                coord, near_edge = self.find_peak(comb_rt)
                # Updating nH for new coord, probably won't make a difference most of the time
                self._nH = nh_lookup(coord)[0]

            else:
                # If we don't care about peak finding then this is the one to go for
                coord = self.ra_dec
                converged = True
                cluster_coords = np.ndarray([])
                other_coords = []
                if comb_rt is not None:
                    near_edge = comb_rt.near_edge(coord)
                else:
                    # TODO remove this once full other telescope support is implemented
                    near_edge = False

            # Unfortunately if the peak convergence fails for the combined ratemap I have to raise an error
            if source_type == "extended" and converged:
                self._peaks[tel]["combined"] = coord
                self._peaks_near_edge[tel]["combined"] = near_edge
                # I'm only going to save the point cluster positions for the combined ratemap
                self._chosen_peak_cluster[tel] = cluster_coords
                self._other_peak_clusters[tel] = other_coords
            elif source_type == "point":
                self._peaks[tel]["combined"] = coord
                self._peaks_near_edge[tel]["combined"] = near_edge
            else:
                raise PeakConvergenceFailedError(
                    f"Peak finding on the combined {tel} ratemap failed to converge within "
                    f"15kpc for {self.name} in the {self._peak_lo_en}-{self._peak_hi_en} energy "
                    "band."
                )

        # for obs in self.obs_ids:
        #     for rt in self.get_products("ratemap", obs_id=obs, extra_key=en_key, just_obj=True):
        #         if self._use_peak:
        #             coord, near_edge, converged, cluster_coords, other_coords = self.find_peak(rt)
        #             if converged:
        #                 self._peaks[obs][rt.instrument] = coord
        #                 self._peaks_near_edge[obs][rt.instrument] = near_edge
        #             else:
        #                 self._peaks[obs][rt.instrument] = None
        #                 self._peaks_near_edge[obs][rt.instrument] = None
        #         else:
        #             self._peaks[obs][rt.instrument] = self.ra_dec
        #             self._peaks_near_edge[obs][rt.instrument] = rt.near_edge(self.ra_dec)

    def _get_fit_checks(
        self,
        spec_storage_key: str,
        telescope: str,
        model: str | None = None,
        par: str | None = None,
        fit_conf: str | dict | None = None,
    ) -> tuple[str, str]:
        """
        An internal function to perform input checks and pre-processing for get methods that access fit results, or
        other related information such as fit statistic.

        :param str spec_storage_key: The XGA product storage key of the spectrum for which we're checking
            spectral fit configurations.
        :param str telescope: The telescope for which the spectra that have been fit were generated.
        :param str model: The name of the fitted model that you're requesting the results from
            (e.g. constant*tbabs*apec).
        :param str par: The name of the parameter you want a result for.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the spectrum
            fitting function and values being the changed values (only values changed-from-default need be included)
            or a full string representation of the fit configuration that is being requested.
        :return: The model name and fit configuration.
        :rtype: Tuple[str, str]
        """
        if telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")

        from ..xspec.fitconfgen import fit_conf_from_function

        # It is possible to pass a null value for the 'model' parameter, but we'll only accept that if a single model
        #  has been fit to this spectrum - otherwise how are we to know which model they want?
        if len(self.fitted_models[telescope]) == 0:
            raise ModelNotAssociatedError(f"There are no {telescope} XSPEC fits associated with {self.name}.")
        elif spec_storage_key not in self.fitted_models[telescope]:
            raise ModelNotAssociatedError(
                f"There are no XSPEC fits associated with the specified Spectrum object ({telescope} - "
                f"{spec_storage_key})."
            )
        elif model is None and len(self.fitted_models[telescope][spec_storage_key]) != 1:
            av_mods = ", ".join(self.fitted_models[telescope][spec_storage_key])
            raise ValueError(
                f"Multiple models have been fit to the specified spectrum ({telescope} - {spec_storage_key}), so "
                f"model=None is not valid; available models are {av_mods}"
            )
        elif model is None:
            # In this case there is ONE model fit, and the user didn't pass a model parameter value, so we'll just
            #  automatically select it for them
            model = self.fitted_models[telescope][spec_storage_key][0]
        elif model is not None and model not in self.fitted_models[telescope][spec_storage_key]:
            av_mods = ", ".join(self.fitted_models[telescope][spec_storage_key])
            raise ModelNotAssociatedError(
                f"{model} has not been fitted to the specified spectrum; available models are {av_mods}"
            )

        # Checks the input fit configuration values - if they are completely illegal we throw an error
        if fit_conf is not None and not isinstance(fit_conf, (str, dict)):
            raise TypeError(
                "'fit_conf' must be a string fit configuration key, or a dictionary with "
                "changed-from-default fit function arguments as keys and changed values as items."
            )
        # If the input is a dictionary then we need to construct the key, as opposed to it being passed in whole
        #  as a string. Passing existing_fconfs allows fit_conf_from_function to resolve whether the fit used a
        #  built-in convenience function or general_model_fit/custom_xspec_fit.
        elif isinstance(fit_conf, dict):
            existing_fconfs = self.fitted_model_configurations[telescope][spec_storage_key][model]
            fit_conf = fit_conf_from_function(model, fit_conf, existing_fconfs)
        # In this case the user passed no fit configuration key, but there are multiple fit configurations stored here
        elif fit_conf is None and len(self.fitted_model_configurations[telescope][spec_storage_key][model]) != 1:
            av_fconfs = ", ".join(self.fitted_model_configurations[telescope][spec_storage_key][model])
            raise ValueError(
                f"The {model} model has been fit to the specified spectrum with multiple configuration, so "
                "fit_conf=None is not valid; available fit configurations are "
                f"{av_fconfs}."
            )
        # However here they passed no fit configuration, and only one has been used for the model, so we're all good
        #  and will select it for them
        elif fit_conf is None and len(self.fitted_model_configurations[telescope][spec_storage_key][model]) == 1:
            fit_conf = self.fitted_model_configurations[telescope][spec_storage_key][model][0]

        # Check to make sure the requested results actually exist
        if fit_conf not in self._fit_results[telescope][spec_storage_key][model]:
            av_fconfs = ", ".join(self.fitted_model_configurations[telescope][spec_storage_key][model])
            raise FitConfNotAssociatedError(
                f"The {fit_conf} fit configuration has not been used for any {model} fit to the "
                "specified spectrum; available fit configurations are "
                f"{av_fconfs}"
            )
        elif par is not None and par not in self._fit_results[telescope][spec_storage_key][model][fit_conf]:
            av_pars = ", ".join(self._fit_results[telescope][spec_storage_key][model][fit_conf].keys())
            raise ParameterNotAssociatedError(
                f"{par} was not a free parameter in the {model} fit to the specified spectra; "
                f"available parameters are {av_pars}"
            )

        return model, fit_conf  # type: ignore[return-value]

    @no_type_check
    def update_queue(
        self,
        cmd_arr: np.ndarray,
        p_type_arr: np.ndarray,
        p_path_arr: np.ndarray,
        extra_info: np.ndarray,
        stack: bool = False,
    ) -> None:
        """
        Small function to update the numpy array that makes up the queue of products to be generated.

        :param np.ndarray cmd_arr: Array containing SAS commands.
        :param np.ndarray p_type_arr: Array of product type identifiers for the products generated
            by the cmd array. e.g. image or expmap.
        :param np.ndarray p_path_arr: Array of final product paths if cmd is successful
        :param np.ndarray extra_info: Array of extra information dictionaries
        :param stack: Should these commands be executed after a preceding line of commands,
            or at the same time.
        :return:
        """
        # TODO frankly I don't know if there is any point to this anymore, but I won't remove it for now
        if self.queue is None:
            # I could have done all of these in one array with 3 dimensions, but felt this was easier to read
            # and with no real performance penalty
            self.queue = cmd_arr
            self.queue_type = p_type_arr
            self.queue_path = p_path_arr
            self.queue_extra_info = extra_info
        elif stack:
            self.queue = np.vstack((self.queue, cmd_arr))
            self.queue_type = np.vstack((self.queue_type, p_type_arr))
            self.queue_path = np.vstack((self.queue_path, p_path_arr))
            self.queue_extra_info = np.vstack((self.queue_extra_info, extra_info))
        else:
            self.queue = np.append(self.queue, cmd_arr, axis=0)
            self.queue_type = np.append(self.queue_type, p_type_arr, axis=0)
            self.queue_path = np.append(self.queue_path, p_path_arr, axis=0)
            self.queue_extra_info = np.append(self.queue_extra_info, extra_info, axis=0)

    @no_type_check
    def get_queue(self) -> tuple[list[str], list[str], list[list[str]], list[dict]]:
        """
        Calling this indicates that the queue is about to be processed, so this function combines SAS
        commands along columns (command stacks), and returns N SAS commands to be run concurrently,
        where N is the number of columns.

        :return: List of strings, where the strings are bash commands to run SAS procedures, another
            list of strings, where the strings are expected output types for the commands, a list of
            lists of strings, where the strings are expected output paths for products of the SAS commands.
        :rtype: Tuple[List[str], List[str], List[List[str]]]
        """
        # TODO frankly I don't know if there is any point to this anymore, but I won't remove it for now
        if self.queue is None:
            # This returns empty lists if the queue is undefined
            processed_cmds = []
            types = []
            paths = []
            extras = []
        elif len(self.queue.shape) == 1 or self.queue.shape[1] <= 1:
            processed_cmds = list(self.queue)
            # types = self.queue_type.flatten().tolist()
            types = list(self.queue_type)
            # The expected output paths can now be either a string or a list - hence the ternary logic
            paths = [[path] if isinstance(path, str) else list(path) for path in self.queue_path]
            extras = list(self.queue_extra_info)
        else:
            processed_cmds = [";".join(col) for col in self.queue.T]
            types = list(self.queue_type[-1, :])
            paths = [list(col.astype(str)) for col in self.queue_path.T]
            extras = []
            for col in self.queue_path.T:
                # This nested dictionary comprehension combines a column of extra information
                # dictionaries into one, for ease of access.
                comb_extra = {k: v for ext_dict in col for k, v in ext_dict.items()}
                extras.append(comb_extra)

        # This is only likely to be called when processing is beginning, so this will wipe the queue.
        self.queue = None
        self.queue_type = None
        self.queue_path = None
        self.queue_extra_info = None
        # The returned paths are lists of strings because we want to include every file in a stack to be able
        # to check that exists
        return processed_cmds, types, paths, extras

    @no_type_check
    def update_products(
        self,
        prod_obj: BaseProduct
        | BaseAggregateProduct
        | BaseProfile1D
        | list[BaseProduct]
        | list[BaseAggregateProduct]
        | list[BaseProfile1D]
        | None,
        update_inv: bool = True,
    ) -> None:
        """
        Setter method for the products attribute of source objects. Cannot delete existing products, but will
        overwrite existing products. Raises errors if the telescope or ObsID is not associated with this source
        or the instrument is not associated with the ObsID. Lists of products can also be passed
        and will be added to the source storage structure, these lists may also contain None values, as typically
        XGA will return None if a profile fails to generate (for instance), in which case that entry will simply
        be ignored.

        :param BaseProduct/BaseAggregateProduct/BaseProfile1D/List[BaseProduct]/List[BaseProfile1D] prod_obj: The
            new product object(s) to be added to the source object.
        :param bool update_inv: This flag is to avoid unnecessary read-writes when this method is called by a method
            (such as _existing_xga_products) which want to add products to the source storage structure, but don't
            want the inventory file altered (as they know the product is already in there).
        """
        # Aggregate products are things like PSF grids and sets of annular spectra.
        if not isinstance(prod_obj, (BaseProduct, BaseAggregateProduct, BaseProfile1D, list)) and prod_obj is not None:
            raise TypeError("Only product objects can be assigned to sources.")
        elif isinstance(prod_obj, list) and not all(
            [isinstance(p, (BaseProduct, BaseAggregateProduct, BaseProfile1D)) or p is None for p in prod_obj]
        ):
            raise TypeError("If a list is passed, only product objects (or None values) may be included.")
        elif not isinstance(prod_obj, list):
            prod_obj = [prod_obj]

        for po in prod_obj:
            if po is not None:
                if isinstance(po, Image) or isinstance(po, LightCurve):
                    extra_key = po.storage_key
                    en_key = f"bound_{float(po.energy_bounds[0].value)}-{float(po.energy_bounds[1].value)}"
                elif (
                    type(po) is Spectrum
                    or type(po) is AnnularSpectra
                    or isinstance(po, BaseProfile1D)
                    or isinstance(po, AggregateLightCurve)
                ):
                    extra_key = po.storage_key

                elif type(po) is PSFGrid:
                    # The first part of the key is the model used (by default its ELLBETA for example), and
                    #  the second part is the number of bins per side. - Enough to uniquely identify the PSF.
                    extra_key = po.model + "_" + str(po.num_bins)
                else:
                    extra_key = None

                # All information about where to place it in our storage hierarchy can be pulled from the product
                # object itself
                obs_id = po.obs_id
                inst = po.instrument
                tel = po.telescope
                p_type = po.type

                # Previously, merged images/exposure maps were stored in a separate dictionary, but now everything lives
                #  together - merged products do get a 'combined' prefix on their product type key though
                if obs_id == "combined":
                    p_type = "combined_" + p_type

                if tel not in self.telescopes:
                    raise TelescopeNotAssociatedError(
                        f"The {tel} telescope is not associated with this X-ray "
                        f"source; the {obs_id}-{inst} {p_type} cannot be added to "
                        f"{self.name}."
                    )

                # 'Combined' will effectively be stored as another ObsID
                if "combined" not in self._products[tel]:
                    self._products[tel]["combined"] = {}

                # There can be combined obs ids using only one instrument
                for allowed_inst in ALLOWED_INST[tel]:
                    if allowed_inst not in self._products[tel]["combined"]:
                        self._products[tel]["combined"][allowed_inst] = {}

                # This is for combined obs and combined instrument
                if "combined" not in self._products[tel]["combined"]:
                    self._products[tel]["combined"]["combined"] = {}

                # TODO set up combined and all instrument names - needs to be generalised remember!

                # The product gets the name of this source object added to it
                po.src_name = self.name

                # Double check that something is trying to add products from another source to the current one.
                if obs_id != "combined" and obs_id not in self.obs_ids[tel]:
                    raise NotAssociatedError(f"{tel}-{obs_id} is not associated with source {self.name}.")
                elif inst != "combined" and obs_id != "combined" and inst not in self.instruments[tel][obs_id]:
                    raise NotAssociatedError(
                        f"{inst} is not associated with {PRETTY_TELESCOPE_NAMES[tel]} observation "
                        f"{obs_id} for source {self.name}."
                    )

                if extra_key is not None and obs_id != "combined":
                    # If there is no entry for this 'extra key' (energy band for instance) already, we must make one
                    if extra_key not in self._products[tel][obs_id][inst]:
                        self._products[tel][obs_id][inst][extra_key] = {}
                    self._products[tel][obs_id][inst][extra_key][p_type] = po

                elif extra_key is None and obs_id != "combined":
                    self._products[tel][obs_id][inst][p_type] = po

                # Here we deal with merged products, they live in the same dictionary, but with no instrument entry
                #  and ObsID = 'combined'
                elif extra_key is not None and obs_id == "combined":
                    if extra_key not in self._products[tel][obs_id][inst]:
                        self._products[tel][obs_id][inst][extra_key] = {}
                    self._products[tel][obs_id][inst][extra_key][p_type] = po

                elif extra_key is None and obs_id == "combined":
                    self._products[tel][obs_id][inst][p_type] = po

                # This is for an image being added, so we look for a matching exposure map. If it exists we can
                #  make a ratemap
                if p_type == "image":
                    # No chance of an expmap being PSF corrected, so we just use the energy key to
                    #  look for one that matches our new image
                    exs = [
                        prod
                        for prod in self.get_products("expmap", obs_id, inst, just_obj=False, telescope=tel)
                        if en_key in prod
                    ]
                    if len(exs) == 1:
                        new_rt = RateMap(po, exs[0][-1])
                        new_rt.src_name = self.name
                        self._products[tel][obs_id][inst][extra_key]["ratemap"] = new_rt

                # However, if it's an exposure map that's been added, we have to look for matching image(s). There
                #  could be multiple, because there could be a normal image, and a PSF corrected image
                elif p_type == "expmap":
                    # PSF corrected extra keys are built on top of energy keys, so if the en_key is within the extra
                    #  key string it counts as a match
                    ims = [
                        prod
                        for prod in self.get_products("image", obs_id, inst, just_obj=False, telescope=tel)
                        if en_key in prod[-2]
                    ]
                    # If there is at least one match, we can go to work
                    if len(ims) != 0:
                        for im in ims:
                            new_rt = RateMap(im[-1], po)
                            new_rt.src_name = self.name
                            self._products[tel][obs_id][inst][im[-2]]["ratemap"] = new_rt

                # The same behaviours hold for combined_image and combined_expmap, but they get
                #  stored in slightly different places
                elif p_type == "combined_image":
                    exs = [
                        prod
                        for prod in self.get_products("combined_expmap", obs_id, inst, just_obj=False, telescope=tel)
                        if en_key in prod
                    ]
                    if len(exs) == 1:
                        new_rt = RateMap(po, exs[0][-1])
                        new_rt.src_name = self.name
                        # Remember obs_id for combined products is just 'combined'
                        self._products[tel][obs_id][inst][extra_key]["combined_ratemap"] = new_rt

                elif p_type == "combined_expmap":
                    ims = [
                        prod
                        for prod in self.get_products("combined_image", obs_id, inst, just_obj=False, telescope=tel)
                        if en_key in prod[-2]
                    ]
                    if len(ims) != 0:
                        for im in ims:
                            new_rt = RateMap(im[-1], po)
                            new_rt.src_name = self.name
                            self._products[tel][obs_id][inst][im[-2]]["combined_ratemap"] = new_rt

                if isinstance(po, BaseProfile1D) and not os.path.exists(po.save_path):
                    po.save()
                # Here we make sure to store a record of the added product in the relevant inventory file
                if isinstance(po, (BaseProduct)) and po.obs_id != "combined" and update_inv:
                    inven = pd.read_csv(OUTPUT + f"{tel}/{obs_id}/inventory.csv", dtype=str)

                    # Don't want to store a None value as a string for the info_key
                    if extra_key is None:
                        info_key = ""
                    else:
                        info_key = extra_key

                    # I want only the name of the file as it is in the storage directory, I don't want an
                    #  absolute path, so I remove the leading information about the absolute location in
                    #  the .path string
                    f_name = po.path.split(OUTPUT + f"{tel}/{obs_id}/")[-1]

                    # Images, exposure maps, and other such things are not source specific, so I don't want
                    #  the inventory file to assign them a specific source
                    if isinstance(po, Image):
                        s_name = ""
                    else:
                        s_name = po.src_name

                    # Creates new pandas series to be appended to the inventory dataframe
                    new_line = pd.Series(
                        [f_name, obs_id, inst, info_key, s_name, po.type],
                        ["file_name", "obs_id", "inst", "info_key", "src_name", "type"],
                        dtype=str,
                    )
                    # Concatenates the series with the inventory dataframe
                    inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)

                    # Checks for rows that are exact duplicates, this should never happen as far as I can tell, but
                    #  if it did I think it would cause problems so better to be safe and add this.
                    inven = inven.drop_duplicates(subset=None, keep="first")
                    # Saves the updated inventory file
                    inven.to_csv(OUTPUT + f"{tel}/{obs_id}/inventory.csv", index=False)

                elif isinstance(po, (BaseProduct)) and obs_id == "combined" and update_inv:
                    inven = pd.read_csv(OUTPUT + f"{tel}/combined/inventory.csv", dtype=str)

                    # Don't want to store a None value as a string for the info_key
                    if extra_key is None:
                        info_key = ""
                    else:
                        info_key = extra_key

                    # TODO AT LEAST SOME COMBINED PRODUCTS NOW DO HAVE THIS INFORMATION STORED IN THEM, IT WOULD
                    #  PROBABLY BE A GOOD IDEA TO UPDATE HOW THIS WORKS AT SOME POINT
                    # We know that this particular product is a combination of multiple ObsIDs, and those ObsIDs
                    #  are not stored explicitly within the product object. However we are currently within the
                    #  source object that they were generated from, thus we do have that information available
                    # Using the _instruments attribute also gives us access to inst information
                    inst = po.instrument
                    if inst == "combined":
                        i_str = "/".join([i for o in self.instruments[tel] for i in self.instruments[tel][o]])
                    else:
                        i_str = inst
                    o_str = "/".join([o for o in self.instruments[tel] for i in self.instruments[tel][o]])
                    # They cannot be stored as lists for a single column entry in a csv though, so I am smushing
                    #  them into strings

                    f_name = po.path.split(OUTPUT + f"{tel}/combined/")[-1]
                    if isinstance(po, Image):
                        s_name = ""
                    else:
                        s_name = po.src_name

                    # Creates new pandas series to be appended to the inventory dataframe
                    new_line = pd.Series(
                        [f_name, o_str, i_str, info_key, s_name, po.type],
                        ["file_name", "obs_ids", "insts", "info_key", "src_name", "type"],
                        dtype=str,
                    )
                    # Concatenates the series with the inventory dataframe
                    inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)
                    inven = inven.drop_duplicates(subset=None, keep="first")
                    inven.to_csv(OUTPUT + f"{tel}/combined/inventory.csv", index=False)

                # Here we make sure to store a record of the added product in the relevant inventory file
                # TODO update this for all BaseAggregateProducts - I think the iteration method is acting strangley
                elif isinstance(po, AnnularSpectra) and update_inv:
                    if extra_key is None:
                        info_key = ""
                    else:
                        info_key = extra_key
                    # Adding each component product to the inventory
                    for comp_po in po.all_spectra:
                        if comp_po.path is None:
                            raise XGADeveloperError("The component spectrum path cannot be None.")
                        if comp_po.obs_id == "combined":
                            inven = pd.read_csv(OUTPUT + f"{tel}/combined/inventory.csv", dtype=str)

                            # For the erosita telescope it is possible to have a combined obs product for
                            # an individual instrument - with spectra and annular spectra
                            use_inst = comp_po.instrument
                            # TODO AT LEAST SOME COMBINED PRODUCTS NOW DO HAVE THIS INFORMATION STORED IN THEM, IT WOULD
                            #  PROBABLY BE A GOOD IDEA TO UPDATE HOW THIS WORKS AT SOME POINT
                            # We know that this particular product is a combination of multiple ObsIDs, and those ObsIDs
                            #  are not stored explicitly within the product object. However we are currently within the
                            #  source object that they were generated from, thus we do have that information available
                            # Using the _instruments attribute also gives us access to inst information
                            if use_inst == "combined":
                                i_str = "/".join([i for o in self.instruments[tel] for i in self.instruments[tel][o]])
                            else:
                                i_str = use_inst
                            o_str = "/".join([o for o in self.instruments[tel] for i in self.instruments[tel][o]])
                            # They cannot be stored as lists for a single column entry in a csv though, so I am smushing
                            #  them into strings

                            f_name = comp_po.path.split(OUTPUT + f"{tel}/combined/")[-1]
                            if isinstance(comp_po, Image):
                                s_name = ""
                            else:
                                s_name = comp_po.src_name

                            # Creates new pandas series to be appended to the inventory dataframe
                            new_line = pd.Series(
                                [f_name, o_str, i_str, info_key, s_name, comp_po.type],
                                ["file_name", "obs_ids", "insts", "info_key", "src_name", "type"],
                                dtype=str,
                            )
                            # Concatenates the series with the inventory dataframe
                            inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)
                            inven = inven.drop_duplicates(subset=None, keep="first")
                            inven.to_csv(OUTPUT + f"{tel}/combined/inventory.csv", index=False)

                        else:
                            inven = pd.read_csv(OUTPUT + f"{tel}/{comp_po.obs_id}/inventory.csv", dtype=str)

                            # I want only the name of the file as it is in the storage directory, I don't want an
                            #  absolute path, so I remove the leading information about the absolute location in
                            #  the .path string
                            f_name = comp_po.path.split(OUTPUT + f"{tel}/{comp_po.obs_id}/")[-1]

                            # Images, exposure maps, and other such things are not source specific, so I don't want
                            #  the inventory file to assign them a specific source
                            if isinstance(comp_po, Image):
                                s_name = ""
                            else:
                                s_name = comp_po.src_name

                            # Creates new pandas series to be appended to the inventory dataframe
                            new_line = pd.Series(
                                [f_name, comp_po.obs_id, comp_po.instrument, info_key, s_name, comp_po.type],
                                ["file_name", "obs_id", "inst", "info_key", "src_name", "type"],
                                dtype=str,
                            )
                            # Concatenates the series with the inventory dataframe
                            inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)

                            # Checks for rows that are exact duplicates, this should never happen as far as I can
                            #  tell, but if it did I think it would cause problems so better to be safe and add this.
                            inven = inven.drop_duplicates(subset=None, keep="first")
                            # Saves the updated inventory file
                            inven.to_csv(OUTPUT + f"{tel}/{comp_po.obs_id}/inventory.csv", index=False)

                elif isinstance(po, BaseProfile1D) and obs_id != "combined" and update_inv:
                    inven = pd.read_csv(OUTPUT + f"{tel}/profiles/{self.name}/inventory.csv", dtype=str)

                    # Don't want to store a None value as a string for the info_key
                    if extra_key is None:
                        info_key = ""
                    else:
                        info_key = extra_key

                    f_name = po.save_path.split(OUTPUT + f"{tel}/profiles/{self.name}/")[-1]
                    i_str = po.instrument
                    o_str = po.obs_id
                    # Creates new pandas series to be appended to the inventory dataframe
                    new_line = pd.Series(
                        [f_name, o_str, i_str, info_key, po.src_name, po.type],
                        ["file_name", "obs_ids", "insts", "info_key", "src_name", "type"],
                        dtype=str,
                    )
                    # Concatenates the series with the inventory dataframe
                    inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)
                    inven = inven.drop_duplicates(subset=None, keep="first")
                    inven.to_csv(OUTPUT + f"{tel}/profiles/{self.name}/inventory.csv", index=False)

                elif isinstance(po, BaseProfile1D) and obs_id == "combined" and update_inv:
                    inven = pd.read_csv(OUTPUT + f"{tel}/profiles/{self.name}/inventory.csv", dtype=str)

                    # Don't want to store a None value as a string for the info_key
                    if extra_key is None:
                        info_key = ""
                    else:
                        info_key = extra_key

                    f_name = po.save_path.split(OUTPUT + f"{tel}/profiles/{self.name}/")[-1]
                    i_str = "/".join([i for o in self.instruments[tel] for i in self.instruments[tel][o]])
                    o_str = "/".join([o for o in self.instruments[tel] for i in self.instruments[tel][o]])
                    # Creates new pandas series to be appended to the inventory dataframe
                    new_line = pd.Series(
                        [f_name, o_str, i_str, info_key, po.src_name, po.type],
                        ["file_name", "obs_ids", "insts", "info_key", "src_name", "type"],
                        dtype=str,
                    )
                    # Concatenates the series with the inventory dataframe
                    inven = pd.concat([inven, new_line.to_frame().T], ignore_index=True)
                    inven = inven.drop_duplicates(subset=None, keep="first")
                    inven.to_csv(OUTPUT + f"{tel}/profiles/{self.name}/inventory.csv", index=False)

    # @overload signatures map literal product type strings (e.g. 'events', 'image', 'spectrum') to their concrete
    #  XGA product list types when just_obj=True, and to nested metadata lists (list[list[Any]]) when just_obj=False
    @overload
    def get_products(
        self,
        p_type: Literal["events", "combined_events"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[EventList]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["image", "combined_image"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[Image]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["expmap", "combined_expmap"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[ExpMap]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["ratemap", "combined_ratemap"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[RateMap]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["psf"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[PSFGrid]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["spectrum", "combined_spectrum"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[Spectrum]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["annular_spectra", "combined_annular_spectra"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[AnnularSpectra]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["lightcurve"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[LightCurve]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["combined_lightcurve"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[AggregateLightCurve]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["badpix", "attitude", "maskfile"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[BaseProduct]: ...

    @overload
    def get_products(
        self,
        p_type: Literal["combined_brightness_profile"],
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[Any]: ...

    @overload
    def get_products(
        self,
        p_type: str,
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: Literal[True] = True,
        telescope: str | None = None,
    ) -> list[BaseProduct] | list[BaseProfile1D] | list[BaseAggregateProduct]: ...

    @overload
    def get_products(
        self,
        p_type: str,
        obs_id: str | None,
        inst: str | None,
        extra_key: str | None,
        just_obj: Literal[False],
        telescope: str | None = None,
    ) -> list[list[Any]]: ...

    @overload
    def get_products(
        self,
        p_type: str,
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        *,
        just_obj: Literal[False],
        telescope: str | None = None,
    ) -> list[list[Any]]: ...

    def get_products(
        self,
        p_type: str,
        obs_id: str | None = None,
        inst: str | None = None,
        extra_key: str | None = None,
        just_obj: bool = True,
        telescope: str | None = None,
    ) -> list[Any]:
        """
        This is the getter for the products data structure of Source objects. Passing a product type
        such as 'events' or 'images' will return every matching entry in the product storage data structure.

        :param str p_type: Product type identifier. e.g. image or expmap.
        :param str obs_id: Optionally, a specific obs_id to search can be supplied.
        :param str inst: Optionally, a specific instrument to search can be supplied.
        :param str extra_key: Optionally, an extra key (like an energy bound) can be supplied.
        :param bool just_obj: A boolean flag that controls whether this method returns just the product objects,
            or the other information that goes with it like ObsID and instrument.
        :param str telescope: Optionally, a specific telescope to search can be supplied.
        :return: List of matching products.
        :rtype: Union[List[BaseProduct], List[BaseProfile1D]]
        """

        def unpack_list(to_unpack: list) -> None:
            """
            A recursive function to go through every layer of a nested list and flatten it all out. It
            doesn't return anything because to make life easier the 'results' are appended to a variable
            in the namespace above this one.

            :param list to_unpack: The list that needs unpacking.
            """
            # Must iterate through the given list
            for entry in to_unpack:
                # If the current element is not a list then all is chill, this element is ready for appending
                # to the final list
                if not isinstance(entry, list):
                    out.append(entry)
                else:
                    # If the current element IS a list, then obviously we still have more unpacking to do,
                    # so we call this function recursively.
                    unpack_list(entry)

        # We check to see if the telescope the user has passed (assuming it isn't just None) is actually relevant
        #  to this source
        if telescope is not None and telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")
        # If the telescope IS associated and the ObsID has been supplied then we can check that it is valid
        elif (telescope is not None and telescope in self.telescopes) and (
            obs_id is not None and obs_id != "combined" and obs_id not in self.obs_ids[telescope]
        ):
            raise NotAssociatedError(f"{obs_id} is not associated with the {telescope} telescope for {self.name}.")
        # Finally we can see if supplied instruments are valid, if telescope and ObsID are supplied
        elif (
            (telescope is not None and telescope in self.telescopes)
            and (obs_id is not None and obs_id in self.obs_ids[telescope])
            and (inst is not None and inst != "combined" and inst not in self.instruments[telescope][obs_id])
        ):
            raise NotAssociatedError(
                f"{telescope}-{obs_id} is associated with {self.name}, but {inst} is not associated with that "
                "observation"
            )

        # This dictionary is used to store the matching products that are located
        matches = []

        # Iterates through the dict search return, but each match is likely to be a very nested list,
        # with the degree of nesting dependent on product type (as event lists live a level up from
        # images for instance
        for match in dict_search(p_type, self._products):
            out: list = []
            unpack_list(match)
            # Only adds to matches dict if this particular match is for the obs_id and instrument passed to this method
            # Though all matches will be returned if no obs_id/inst is passed
            if (
                (telescope == out[0] or telescope is None)
                and (obs_id == out[1] or obs_id is None)
                and (inst == out[2] or inst is None)
                and (extra_key in out or extra_key is None)
                and not just_obj
            ):
                matches.append(out)
            elif (
                (telescope == out[0] or telescope is None)
                and (obs_id == out[1] or obs_id is None)
                and (inst == out[2] or inst is None)
                and (extra_key in out or extra_key is None)
                and just_obj
            ):
                matches.append(out[-1])

        return matches

    # And here I'm adding a bunch of get methods that should mean the user never has to use get_products, for
    #  individual product types. It will also mean that they will never have to figure out extra keys themselves
    #  and I can make lists of 1 product return just as the product without being a breaking change
    # @overload signatures allow Mypy to infer that get_images returns a single Image (rather than Image | list[Image])
    #  when obs_id, inst, lo_en, and hi_en are all explicitly provided
    @overload
    def get_images(
        self,
        obs_id: str,
        inst: str,
        lo_en: Quantity,
        hi_en: Quantity,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
    ) -> Image: ...

    @overload
    def get_images(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
    ) -> Image | list[Image]: ...

    def get_images(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
    ) -> Image | list[Image]:
        """
        A method to retrieve XGA Image objects. This supports the retrieval of both PSF corrected and non-PSF
        corrected images, as well as setting the energy limits of the specific image you would like. A
        NoProductAvailableError error will be raised if no matches are found.

        For combined images (multi-observation or multi-instrument), you can pass 'combined' as the obs_id and/or
        inst parameter to retrieve products generated by merging data.

        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all images matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-observation combined images.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all images matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined images.
        :param Quantity lo_en: The lower energy limit of the image you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the image you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param bool psf_corr: Sets whether you wish to retrieve a PSF corrected image or not.
        :param str psf_model: If the image you want is PSF corrected, this is the PSF model used.
        :param int psf_bins: If the image you want is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the image you want is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the image you want is PSF corrected, this is the number of iterations.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all images matching the other criteria will be returned.
        :return: An XGA Image object (if there is an exact match), or a list of XGA Image objects (if there
            were multiple matching products).
        :rtype: Union[Image, List[Image]]
        """
        # All of this is just to make the static type checker happy - otherwise we would just return the
        #  return from _get_phot_prod
        search_key = "combined_image" if obs_id == "combined" else "image"
        init_matches = self._get_phot_prod(
            search_key, obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope
        )
        init_matches = [init_matches] if not isinstance(init_matches, list) else init_matches

        filt_init_matches = [p for p in init_matches if type(p) is Image]
        if len(filt_init_matches) != len(init_matches):
            types_matched_prods = [type(en) for en in init_matches]
            raise TypeError(f"Expected a list of Image objects, instead there are {set(types_matched_prods)} entries.")

        return filt_init_matches[0] if len(filt_init_matches) == 1 else filt_init_matches

    # @overload signatures allow Mypy to infer that get_expmaps returns a single ExpMap (rather than
    #  ExpMap | list[ExpMap]) when obs_id, inst, lo_en, and hi_en are all explicitly provided
    @overload
    def get_expmaps(
        self,
        obs_id: str,
        inst: str,
        lo_en: Quantity,
        hi_en: Quantity,
        telescope: str | None = None,
    ) -> ExpMap: ...

    @overload
    def get_expmaps(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
    ) -> ExpMap | list[ExpMap]: ...

    def get_expmaps(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
    ) -> ExpMap | list[ExpMap]:
        """
        A method to retrieve XGA ExpMap objects. This supports setting the energy limits of the specific
        exposure maps you would like. A NoProductAvailableError error will be raised if no matches are found.

        For combined exposure maps, you can pass 'combined' as the obs_id and/or inst parameter.

        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all exposure maps matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-observation combined exposure maps.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all exposure maps matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined exposure maps.
        :param Quantity lo_en: The lower energy limit of the exposure maps you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the exposure maps you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all exposure maps matching the other criteria will be returned.
        :return: An XGA ExpMap object (if there is an exact match), or a list of XGA ExpMap objects (if there
            were multiple matching products).
        :rtype: Union[ExpMap, List[ExpMap]]
        """
        # All of this is just to make the static type checker happy - otherwise we would just return the
        #  return from _get_phot_prod
        search_key = "combined_expmap" if obs_id == "combined" else "expmap"
        init_matches = self._get_phot_prod(search_key, obs_id, inst, lo_en, hi_en, False, telescope=telescope)
        init_matches = [init_matches] if not isinstance(init_matches, list) else init_matches

        filt_init_matches = [p for p in init_matches if type(p) is ExpMap]
        if len(filt_init_matches) != len(init_matches):
            types_matched_prods = [type(en) for en in init_matches]
            raise TypeError(f"Expected a list of ExpMap objects, instead there are {set(types_matched_prods)} entries.")

        return filt_init_matches[0] if len(filt_init_matches) == 1 else filt_init_matches

    # @overload signatures allow Mypy to infer that get_ratemaps returns a single RateMap (rather than
    #  RateMap | list[RateMap]) when lo_en and hi_en are both explicitly provided as Quantity objects
    @overload
    def get_ratemaps(
        self,
        obs_id: str | None,
        inst: str | None,
        lo_en: Quantity,
        hi_en: Quantity,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
    ) -> RateMap: ...

    @overload
    def get_ratemaps(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        *,
        lo_en: Quantity,
        hi_en: Quantity,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
    ) -> RateMap: ...

    @overload
    def get_ratemaps(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
    ) -> RateMap | list[RateMap]: ...

    def get_ratemaps(
        self,
        obs_id: str | None = None,
        inst: str | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
    ) -> RateMap | list[RateMap]:
        """
        A method to retrieve XGA RateMap objects. This supports the retrieval of both PSF corrected and non-PSF
        corrected ratemaps, as well as setting the energy limits of the specific ratemap you would like. A
        NoProductAvailableError error will be raised if no matches are found.

        For combined ratemaps, you can pass 'combined' as the obs_id and/or inst parameter.

        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all ratemaps matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-observation combined ratemaps.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all ratemaps matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined ratemaps.
        :param Quantity lo_en: The lower energy limit of the ratemaps you wish to retrieve, the default
            is None (which will retrieve all ratemaps regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the ratemaps you wish to retrieve, the default
            is None (which will retrieve all ratemaps regardless of energy limit).
        :param bool psf_corr: Sets whether you wish to retrieve a PSF corrected ratemap or not.
        :param str psf_model: If the ratemap you want is PSF corrected, this is the PSF model used.
        :param int psf_bins: If the ratemap you want is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the ratemap you want is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the ratemap you want is PSF corrected, this is the number of iterations.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all ratemaps matching the other criteria will be returned.
        :return: An XGA RateMap object (if there is an exact match), or a list of XGA RateMap objects (if there
            were multiple matching products).
        :rtype: Union[RateMap, List[RateMap]]
        """
        # All of this is just to make the static type checker happy - otherwise we would just return the
        #  return from _get_phot_prod
        search_key = "combined_ratemap" if obs_id == "combined" else "ratemap"
        init_matches = self._get_phot_prod(
            search_key, obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope
        )
        init_matches = [init_matches] if not isinstance(init_matches, list) else init_matches

        filt_init_matches = [p for p in init_matches if type(p) is RateMap]
        if len(filt_init_matches) != len(init_matches):
            types_matched_prods = [type(en) for en in init_matches]
            raise TypeError(
                f"Expected a list of RateMap objects, instead there are {set(types_matched_prods)} entries."
            )

        return filt_init_matches[0] if len(filt_init_matches) == 1 else filt_init_matches

    # @overload signatures allow Mypy to infer that get_combined_images returns a single Image (rather than
    #  Image | list[Image]) when lo_en and hi_en are explicitly provided
    @overload
    def get_combined_images(
        self,
        lo_en: Quantity,
        hi_en: Quantity,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> Image: ...

    @overload
    def get_combined_images(
        self,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> Image | list[Image]: ...

    def get_combined_images(
        self,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> Image | list[Image]:
        """
        Convenience method to retrieve combined (multi-observation and/or multi-instrument) XGA Image objects.
        This is equivalent to calling get_images() with obs_id='combined' and/or inst='combined'.

        For eROSITA, the obs_id and inst parameters control which combination type is retrieved:
        - obs_id='combined', inst='combined': Multi-obs + multi-inst
        - obs_id='combined', inst='tm1' (or specific): Multi-obs + single inst
        - obs_id=specific, inst='combined': Single obs + multi-inst
        - obs_id=None, inst=None: All combined ObsID images for 'real' instruments (e.g. tm1, tm2, etc.)

        :param Quantity lo_en: The lower energy limit of the image you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the image you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param bool psf_corr: Sets whether you wish to retrieve a PSF corrected image or not.
        :param str psf_model: If the image you want is PSF corrected, this is the PSF model used.
        :param int psf_bins: If the image you want is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the image you want is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the image you want is PSF corrected, this is the number of iterations.
        :param str telescope: Optionally, a specific telescope to search for combined images can be supplied. The
            default is None, which means all combined images matching the other criteria will be returned.
        :param str obs_id: The obs_id to search for. Default is 'combined' for multi-observation images.
        :param str inst: Optionally, a specific instrument to search for. The default is 'combined', which
            retrieves multi-instrument combined images, pass None to fetch all combined-obs, 'real' inst
            images, or pass a specific instrument name for single-instrument combined obs.
        :return: An XGA Image object (if there is an exact match), or a list of XGA Image objects (if there
            were multiple matching products).
        :rtype: Union[Image, List[Image]]
        """
        return self.get_images(
            obs_id=obs_id,
            inst=inst,
            lo_en=lo_en,
            hi_en=hi_en,
            psf_corr=psf_corr,
            psf_model=psf_model,
            psf_bins=psf_bins,
            psf_algo=psf_algo,
            psf_iter=psf_iter,
            telescope=telescope,
        )

    def get_combined_expmaps(
        self,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> ExpMap | list[ExpMap]:
        """
        Convenience method to retrieve combined (multi-observation and/or multi-instrument) XGA ExpMap objects.
        This is equivalent to calling get_expmaps() with obs_id='combined' and/or inst='combined'.

        :param Quantity lo_en: The lower energy limit of the exposure maps you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the exposure maps you wish to retrieve, the default
            is None (which will retrieve all images regardless of energy limit).
        :param str telescope: Optionally, a specific telescope to search for combined exposure maps can be
            supplied. The default is None, which means all combined exposure maps matching the other criteria
            will be returned.
        :param str obs_id: The obs_id to search for. Default is 'combined' for multi-observation exposure maps.
        :param str inst: Optionally, a specific instrument to search for. The default is 'combined', which
            retrieves multi-instrument combined exposure maps, pass None to fetch all combined-obs, 'real' inst
            exposure maps, or pass a specific instrument name for single-instrument combined obs.
        :return: An XGA ExpMap object (if there is an exact match), or a list of XGA ExpMap objects (if there
            were multiple matching products).
        :rtype: Union[ExpMap, List[ExpMap]]
        """
        return self.get_expmaps(obs_id=obs_id, inst=inst, lo_en=lo_en, hi_en=hi_en, telescope=telescope)

    # @overload signatures allow Mypy to infer that get_combined_ratemaps returns a single RateMap (rather than
    #  RateMap | list[RateMap]) when lo_en and hi_en are explicitly provided
    @overload
    def get_combined_ratemaps(
        self,
        lo_en: Quantity,
        hi_en: Quantity,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> RateMap: ...

    @overload
    def get_combined_ratemaps(
        self,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> RateMap | list[RateMap]: ...

    def get_combined_ratemaps(
        self,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        psf_corr: bool = False,
        psf_model: str | None = "ELLBETA",
        psf_bins: int | None = 4,
        psf_algo: str | None = "rl",
        psf_iter: int | None = 15,
        telescope: str | None = None,
        obs_id: str = "combined",
        inst: str = "combined",
    ) -> RateMap | list[RateMap]:
        """
        Convenience method to retrieve combined (multi-observation and/or multi-instrument) XGA RateMap objects.
        This is equivalent to calling get_ratemaps() with obs_id='combined' and/or inst='combined'.

        :param Quantity lo_en: The lower energy limit of the ratemaps you wish to retrieve, the default
            is None (which will retrieve all ratemaps regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the ratemaps you wish to retrieve, the default
            is None (which will retrieve all ratemaps regardless of energy limit).
        :param bool psf_corr: Sets whether you wish to retrieve a PSF corrected ratemap or not.
        :param str psf_model: If the ratemap you want is PSF corrected, this is the PSF model used.
        :param int psf_bins: If the ratemap you want is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the ratemap you want is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the ratemap you want is PSF corrected, this is the number of iterations.
        :param str telescope: Optionally, a specific telescope to search for combined ratemaps can be supplied. The
            default is None, which means all combined ratemaps matching the other criteria will be returned.
        :param str obs_id: The obs_id to search for. Default is 'combined' for multi-observation ratemaps.
        :param str inst: Optionally, a specific instrument to search for. The default is 'combined', which
            retrieves multi-instrument combined rate maps, pass None to fetch all combined-obs, 'real' inst
            rate maps, or pass a specific instrument name for single-instrument combined obs.
        :return: An XGA RateMap object (if there is an exact match), or a list of XGA RateMap objects (if there
            were multiple matching products).
        :rtype: Union[RateMap, List[RateMap]]
        """
        return self.get_ratemaps(
            obs_id=obs_id,
            inst=inst,
            lo_en=lo_en,
            hi_en=hi_en,
            psf_corr=psf_corr,
            psf_model=psf_model,
            psf_bins=psf_bins,
            psf_algo=psf_algo,
            psf_iter=psf_iter,
            telescope=telescope,
        )

    # @overload signatures allow Mypy to infer that get_spectra returns a single Spectrum (rather than
    #  Spectrum | list[Spectrum]) when outer_radius, obs_id, and inst are all explicitly provided
    @overload
    def get_spectra(
        self,
        outer_radius: str | Quantity,
        obs_id: str,
        inst: str,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum: ...

    @overload
    def get_spectra(
        self,
        outer_radius: str | Quantity,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum | list[Spectrum]: ...

    def get_spectra(
        self,
        outer_radius: str | Quantity,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum | list[Spectrum]:
        """
        A useful method that wraps the get_products function to allow you to easily retrieve XGA Spectrum objects.
        Simply pass the desired ObsID/instrument, and the same settings you used to generate the spectrum, and the
        spectra(um) will be provided to you. If no match is found then a NoProductAvailableError will be raised.

        For combined spectra (multi-observation or multi-instrument), you can pass 'combined' as the obs_id and/or
        inst parameter. This provides explicit control over which combination type to retrieve for eROSITA:
        - obs_id='227093', inst='combined': Single obs + all instruments (Scenario 1)
        - obs_id='combined', inst='tm1': All obs + single instrument (Scenario 2)
        - obs_id='combined', inst='combined': All obs + all instruments (Scenario 3)

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectrum (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
            'region' is chosen (to use the regions in region files), then any inner radius will be ignored.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-observation combined spectra.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined spectra.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectrum (for instance 'r500' would be acceptable for a GalaxyCluster, or Quantity(300, 'kpc')). By
            default this is zero arcseconds, resulting in a circular spectrum.
        :param bool group_spec: Was the spectrum you wish to retrieve grouped?
        :param int min_counts: If the spectrum you wish to retrieve was grouped on minimum counts, what was
            the minimum number of counts?
        :param float min_sn: If the spectrum you wish to retrieve was grouped on minimum signal to noise, what was
            the minimum signal to noise.
        :param float over_sample: If the spectrum you wish to retrieve was over sampled, what was the level of
            over sampling used?
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all spectra matching the other criteria will be returned.
        :return: An XGA Spectrum object (if there is an exact match), or a list of XGA Spectrum objects (if there
            were multiple matching products).
        :rtype: Union[Spectrum, List[Spectrum]]
        """
        matched_prods = self._get_spec_prod(
            outer_radius, obs_id, inst, inner_radius, group_spec, min_counts, min_sn, over_sample, telescope
        )

        return matched_prods

    # @overload signatures allow Mypy to infer that get_combined_spectra returns a single Spectrum (rather than
    #  Spectrum | list[Spectrum]) when outer_radius and inst are explicitly provided
    @overload
    def get_combined_spectra(
        self,
        outer_radius: str | Quantity,
        inst: str,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum: ...

    @overload
    def get_combined_spectra(
        self,
        outer_radius: str | Quantity,
        inst: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum | list[Spectrum]: ...

    def get_combined_spectra(
        self,
        outer_radius: str | Quantity,
        inst: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        telescope: str | None = None,
    ) -> Spectrum | list[Spectrum]:
        """
        Convenience method to retrieve combined (multi-observation) spectra. This is equivalent to calling
        get_spectra() with obs_id='combined'. Combined spectra are those generated by merging multiple observations.

        For eROSITA, the inst parameter controls which combination type is retrieved:
        - inst='combined': Multi-obs + multi-inst (all TMs across all observations)
        - inst='tm1' (or specific): Multi-obs + single inst (one TM across all observations)
        - inst=None: All multi-obs spectra (returns both types if they exist)

        For XMM/Chandra: Not currently implemented - raises NotImplementedError.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectrum (for instance 'r200' would be acceptable for a GalaxyCluster, or Quantity(1000, 'kpc')). If
            'region' is chosen (to use the regions in region files), then any inner radius will be ignored.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all combined spectra matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined spectra, or a specific instrument name to retrieve single-instrument combined.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectrum (for instance 'r500' would be acceptable for a GalaxyCluster, or Quantity(300, 'kpc')). By
            default this is zero arcseconds, resulting in a circular spectrum.
        :param bool group_spec: Was the spectrum you wish to retrieve grouped?
        :param int min_counts: If the spectrum you wish to retrieve was grouped on minimum counts, what was
            the minimum number of counts?
        :param float min_sn: If the spectrum you wish to retrieve was grouped on minimum signal to noise, what was
            the minimum signal to noise.
        :param float over_sample: If the spectrum you wish to retrieve was over sampled, what was the level of
            over sampling used?
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all combined spectra matching the other criteria will be returned.
        :return: An XGA Spectrum object (if there is an exact match), or a list of XGA Spectrum objects (if there
            were multiple matching products).
        :rtype: Union[Spectrum, List[Spectrum]]
        """
        if telescope in ["xmm", "chandra"]:
            raise NotImplementedError(f"Combined spectra are not implemented for {telescope} observations.")

        matched_prods = self._get_spec_prod(
            outer_radius, "combined", inst, inner_radius, group_spec, min_counts, min_sn, over_sample, telescope
        )

        return matched_prods

    # @overload signatures allow Mypy to infer that get_annular_spectra returns a single AnnularSpectra (rather than
    #  AnnularSpectra | list[AnnularSpectra]) when either radii or set_id is explicitly provided
    @overload
    def get_annular_spectra(
        self,
        radii: Quantity,
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        set_id: int | None = None,
        telescope: str | None = None,
    ) -> AnnularSpectra: ...

    @overload
    def get_annular_spectra(
        self,
        radii: None = None,
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        *,
        set_id: int,
        telescope: str | None = None,
    ) -> AnnularSpectra: ...

    @overload
    def get_annular_spectra(
        self,
        radii: Quantity | None = None,
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        set_id: int | None = None,
        telescope: str | None = None,
    ) -> AnnularSpectra | list[AnnularSpectra]: ...

    def get_annular_spectra(
        self,
        radii: Quantity | None = None,
        group_spec: bool = True,
        min_counts: int | None = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        set_id: int | None = None,
        telescope: str | None = None,
    ) -> AnnularSpectra | list[AnnularSpectra]:
        """
        Another useful method that wraps the get_products function, though this one gets you AnnularSpectra.
        Pass the radii used to generate the annuli, and the same settings you used to generate the spectrum
        in spectrum_set, and the AnnularSpectra will be returned (if it exists). If no match is found then
        a NoProductAvailableError will be raised. This method has an additional way of looking for a matching
        spectrum, if the set ID is known then that can be passed by the user and used to find an exact match.

        :param Quantity radii: The annulus boundary radii that were used to generate the annular spectra set
            that you wish to retrieve. By default this is None, which means the method will return annular
            spectra with any radii.
        :param bool group_spec: Was the spectrum set you wish to retrieve grouped?
        :param int min_counts: If the spectrum set you wish to retrieve was grouped on minimum counts, what was
            the minimum number of counts?
        :param float min_sn: If the spectrum set you wish to retrieve was grouped on minimum signal to
            noise, what was the minimum signal to noise.
        :param float over_sample: If the spectrum set you wish to retrieve was over sampled, what was the level of
            over sampling used?
        :param int set_id: The unique identifier of the annular spectrum set. Passing a value for this parameter
            will override any other information that you have given this method.
        :param str telescope: Optionally, a specific telescope to search for annular spectra can be supplied. The
            default is None, which means all annular spectra matching the other criteria will be returned.
        :return: An XGA AnnularSpectra object if there is an exact match.
        :rtype: AnnularSpectra
        """
        # Fetch all the annular spectra for the specified telescope
        # TODO THIS MAY HAVE TO BE ALTERED FOR COMBINED AND NON-COMBINED ANNULAR SPECTRA AT SOME POINT
        init_matched_prods = self.get_products("combined_annular_spectrum", telescope=telescope)

        # This makes the static type checker happy
        filt_matched_prods = [p for p in init_matched_prods if isinstance(p, AnnularSpectra)]
        if len(filt_matched_prods) != len(init_matched_prods):
            types_matched_prods = [type(en) for en in init_matched_prods]
            raise TypeError(
                f"Expected a list of AnnularSpectra objects, instead there are {set(types_matched_prods)} entries."
            )

        # These set identifiers are unique to a single AnnularSpectra, so if we can't find any matched products
        #  here we're going to throw an error
        if set_id is not None:
            set_id = int(set_id)
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if m_prod.set_ident == set_id]

            # In this case there are no matching annular spectra
            if len(filt_matched_prods) == 0:
                # Sort out the message to show
                if telescope is not None:
                    mess = f"AnnularSpectra object with setID {set_id} for telescope {telescope} cannot be found."
                else:
                    mess = f"AnnularSpectra object with setID {set_id} cannot be found."
                raise NoProductAvailableError(mess)

            # If multiple matches are found for a single set ID, then something is badly wrong with some
            #  aspect of product retrieval, and we want the user to report it to us
            elif len(filt_matched_prods) != 1:
                raise XGADeveloperError(
                    f"Multiple AnnularSpectra objects with setID {set_id} found - please report this to the developers."
                )
            # If we get here, then a single match was found for the input set ID, which is as it should be
            else:
                return filt_matched_prods[0]

        # If we get here, then the search for AnnularSpectra isn't as simple as just using a set identifier
        # Like in _get_spec_prod, we'll match radii first to whittle down the possibilities - IF THE USER
        #  SPECIFIED RADII
        if radii is not None:
            # Makes sure the radii are in degrees, as this is the base distance unit used in XGA
            radii = self.convert_radius(radii, "deg")

            # First we'll check which annular spectra have the same number of radii as those that have
            #  been passed in by the user
            filt_matched_prods = [m_prod for m_prod in filt_matched_prods if len(m_prod.radii) == len(radii)]
            # Then look for actual radii matches - we use the allclose() method here to check that the
            #  radii of the spectra are all within a very small tolerance of the passed radii. This is
            #  to head off problems we've had with float precision, the last digit of the float gets flipped
            #  and then exact comparisons no longer work
            filt_matched_prods = [
                m_prod
                for m_prod in filt_matched_prods
                if np.allclose(radii, m_prod.radii, rtol=0, atol=RAD_MATCH_PRECISION)
            ]

        # And we need to check to find that annular spectra have the right central coordinates for the
        #  current state of the source
        filt_matched_prods = [
            m_prod for m_prod in filt_matched_prods if (m_prod.central_coord == self.default_coord).all()
        ]

        # Spectra can be grouped either by minimum signal-to-noise or by minimum counts (not both simultaneously);
        #  when min_sn is specified, clear min_counts to None so it matches how AnnularSpectra stores grouping settings,
        #  and cast the non-None grouping parameters to their expected numeric types
        if min_sn is not None:
            min_counts = None
        over_sample = int(over_sample) if over_sample is not None else None
        min_counts = int(min_counts) if min_counts is not None else None
        min_sn = float(min_sn) if min_sn is not None else None

        # Separating the matching steps can also give us the opportunity to say exactly where matching failed
        #  in the future. Now we check for matches to the spectrum generation settings - in a for loop this time
        #  because we have to distinguish between searching for grouped and ungrouped spectra
        final_matched_prods = []
        for m_prod in filt_matched_prods:
            # If the current spectrum doesn't match user specified grouping (or not) boolean, we move on
            if not group_spec == m_prod.grouped:
                continue
            # Getting here means that the grouped status of the current spectrum matches the user
            #  specification, and then if they aren't grouped we don't need to do the other comparisons
            elif not group_spec:
                final_matched_prods.append(m_prod)
                continue

            # If we're here then we have to compare this spectrum's grouping settings to those passed by
            #  the user
            if min_counts == m_prod.min_counts and min_sn == m_prod.min_sn and over_sample == m_prod.over_sample:
                final_matched_prods.append(m_prod)

        if len(final_matched_prods) == 0:
            raise NoProductAvailableError("No matching AnnularSpectra can be found.")
        elif len(final_matched_prods) == 1:
            return final_matched_prods[0]
        else:
            return final_matched_prods

    def get_profiles(
        self,
        profile_type: str,
        obs_id: str | None = None,
        inst: str | None = None,
        central_coord: Quantity | None = None,
        radii: Quantity | None = None,
        annuli_bound_radii: Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
        spec_model: str | None = None,
        spec_fit_conf: str | dict | None = None,
    ) -> BaseProfile1D | list[BaseProfile1D]:
        """
        This is the generic get method for XGA profile objects stored in this source. You still must remember
        the profile type value to use it, but once entered it will return a list of all matching profiles (or a
        single object if only one match is found).

        :param str profile_type: The string profile type of the profile(s) you wish to retrieve.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-observation combined profiles.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned. Pass 'combined' to retrieve
            multi-instrument combined profiles.
        :param Quantity central_coord: The central coordinate of the profile you wish to retrieve, the default
            is None which means the method will use the default coordinate of this source.
        :param Quantity radii: The central radii of the profile points, it is not likely that this option will be
            used often as you likely won't know the radial values a priori.
        :param Quantity annuli_bound_radii: The radial boundaries of the annuli of the profile you wish to
            retrieve, the inner and outer radii of the annuli (the centres of which can instead be passed to
            the 'radii' argument). The default is None, in which no matching on annuli radii will be performed.
        :param Quantity lo_en: The lower energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed hi_en must be too.
        :param Quantity hi_en: The higher energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed lo_en must be too.
        :param str telescope: Optionally, a specific telescope to search for can be supplied. The default is None,
            which means all profiles matching the other criteria will be returned.
        :param str spec_model: The name of the spectral model from which the profile originates.
        :param str/dict spec_fit_conf: Only relevant to profiles that were generated from annular spectra, this
            uniquely identifies the configuration (start parameters, abundance tables, settings, etc.) of the
            spectral model fit to measure the properties used in this profile. Either a dictionary with keys being
            the names of parameters passed to the spectrum fitting function and values being the changed values (only
            values changed-from-default need be included) or a full string representation of the fit configuration.
        :return: An XGA profile object (if there is an exact match), or a list of XGA profile objects (if there
            were multiple matching products).
        :rtype: Union[BaseProfile1D, List[BaseProfile1D]]
        """
        if profile_type.startswith("combined_"):
            profile_type = profile_type.replace("combined_", "")

        # Combined profiles in the storage dictionary have the 'combined_' prefix when obs_id equals 'combined'
        if obs_id == "combined":
            search_key = "combined_" + profile_type + "_profile"
        else:
            search_key = profile_type + "_profile"

        init_matched_prods = self._get_prof_prod(
            search_key,
            obs_id,
            inst,
            central_coord,
            radii,
            annuli_bound_radii,
            lo_en,
            hi_en,
            telescope,
            spec_model,
            spec_fit_conf,
        )
        init_matched_prods = [init_matched_prods] if not isinstance(init_matched_prods, list) else init_matched_prods

        # This makes the static type checker happy
        filt_matched_prods = [p for p in init_matched_prods if isinstance(p, BaseProfile1D)]
        if len(filt_matched_prods) != len(init_matched_prods):
            types_matched_prods = [type(en) for en in init_matched_prods]
            raise TypeError(
                f"Expected a list of objects subclassed from the BaseProfile1D class, instead "
                f"there are {set(types_matched_prods)} entries."
            )

        if len(filt_matched_prods) == 0:
            raise NoProductAvailableError(f"Cannot find any {profile_type} profiles matching your input.")
        elif len(filt_matched_prods) == 1:
            return filt_matched_prods[0]
        else:
            return filt_matched_prods

    def get_combined_profiles(
        self,
        profile_type: str,
        inst: str | None = "combined",
        central_coord: Quantity | None = None,
        radii: Quantity | None = None,
        annuli_bound_radii: Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | None = None,
        spec_model: str | None = None,
        spec_fit_conf: str | dict | None = None,
    ) -> BaseProfile1D | list[BaseProfile1D]:
        """
        Convenience method to retrieve combined (multi-observation and/or multi-instrument) XGA profile objects.
        This is equivalent to calling get_profiles() with obs_id='combined' and/or inst='combined'.

        :param str profile_type: The string profile type of the profile(s) you wish to retrieve.
        :param str inst: Optionally, a specific instrument to search for. The default is 'combined', which retrieves
            multi-instrument combined profiles; pass None to fetch all combined-obs, 'real' inst profiles, or pass
            a specific instrument name for single-instrument combined-obs profiles.
        :param Quantity central_coord: The central coordinate of the profile you wish to retrieve, the default
            is None which means the method will use the default coordinate of this source.
        :param Quantity radii: The central radii of the profile points, it is not likely that this option will be
            used often as you likely won't know the radial values a priori.
        :param Quantity annuli_bound_radii: The radial boundaries of the annuli of the profile you wish to
            retrieve, the inner and outer radii of the annuli (the centres of which can instead be passed to
            the 'radii' argument). The default is None, in which no matching on annuli radii will be performed.
        :param Quantity lo_en: The lower energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed hi_en must be too.
        :param Quantity hi_en: The higher energy bound of the profile you wish to retrieve (if applicable), default
            is None, and if this argument is passed lo_en must be too.
        :param str telescope: Optionally, a specific telescope to search for combined profiles can be supplied. The
            default is None, which means all combined profiles matching the other criteria will be returned.
        :param str spec_model: The name of the spectral model from which the profile originates.
        :param str/dict spec_fit_conf: Only relevant to profiles that were generated from annular spectra, this
            uniquely identifies the configuration (start parameters, abundance tables, settings, etc.) of the
            spectral model fit to measure the properties used in this profile. Either a dictionary with keys being
            the names of parameters passed to the spectrum fitting function and values being the changed values (only
            values changed-from-default need be included) or a full string representation of the fit configuration.
        :return: An XGA profile object (if there is an exact match), or a list of XGA profile objects (if there
            were multiple matching products).
        :rtype: Union[BaseProfile1D, List[BaseProfile1D]]
        """
        return self.get_profiles(
            profile_type,
            obs_id="combined",
            inst=inst,
            central_coord=central_coord,
            radii=radii,
            annuli_bound_radii=annuli_bound_radii,
            lo_en=lo_en,
            hi_en=hi_en,
            telescope=telescope,
            spec_model=spec_model,
            spec_fit_conf=spec_fit_conf,
        )

    # @overload signatures allow Mypy to infer that get_lightcurves returns a single LightCurve (rather than
    #  LightCurve | list[LightCurve]) when outer_radius, obs_id, and inst are all explicitly provided
    @overload
    def get_lightcurves(
        self,
        outer_radius: str | Quantity,
        obs_id: str,
        inst: str,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str | None = "default",
        telescope: str | None = None,
    ) -> LightCurve: ...

    @overload
    def get_lightcurves(
        self,
        outer_radius: str | Quantity | None = None,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str | None = "default",
        telescope: str | None = None,
    ) -> LightCurve | list[LightCurve]: ...

    def get_lightcurves(
        self,
        outer_radius: str | Quantity | None = None,
        obs_id: str | None = None,
        inst: str | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str | None = "default",
        telescope: str | None = None,
    ) -> LightCurve | list[LightCurve]:
        """
        A method to retrieve XGA LightCurve objects.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(100, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param str obs_id: Optionally, a specific obs_id to search for can be supplied. The default is None,
            which means all lightcurves matching the other criteria will be returned.
        :param str inst: Optionally, a specific instrument to search for can be supplied. The default is None,
            which means all lightcurves matching the other criteria will be returned.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(0, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param Quantity lo_en: The lower energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity time_bin_size: The time bin size used to generate the desired lightcurve. The default value
            is None, in which case all lightcurves matching other criteria will be retrieved.
        :param dict/str pattern: Event selection patterns used to create lightcurves of interest. The default value is
            'default' which uses the default values for generating lightcurves for different instruments, or you
            can pass a dictionary with patterns in; e.g. {'pn': '<=4', 'mos': '<=12'}. You can also pass None, which
            means all light curves matching other search terms will be returned.
        :param str telescope: Optionally, a specific telescope to search for lightcurves can be supplied. The
            default is None, which means all lightcurves matching the other criteria will be returned.
        :return: An XGA LightCurve object (if there is an exact match), or a list of XGA LightCurve objects (if there
            were multiple matching products).
        :rtype: Union[LightCurve, List[LightCurve]]
        """
        from xga.generate.common import check_pattern

        if telescope is None and pattern == "default" and len(self.telescopes) != 1:
            warn(
                "Can't use the 'default' pattern argument value when 'telescope' is None and there is "
                "more than  one telescope associated with the source - this is because different telescopes use "
                "different  pattern styles. The 'pattern' argument value has been set to None.",
                stacklevel=2,
            )
            pattern = None
        elif telescope is None and pattern == "default" and len(self.telescopes) == 1:
            telescope = self.telescopes[0]

        # This is where we set up the search string for the patterns specified by the user.
        if pattern is None:
            patt_search: str | dict = "_pattern"
        elif isinstance(pattern, str) and pattern == "default" and telescope is not None:
            # Using a separate variable name for the default pattern dictionary to make Mypy happy
            default_patterns = {
                "xmm": {"pn": "<=4", "mos": "<=12"},
                "erosita": {"tm": "15", "combined": "15"},
                "erass": {"tm": "15", "combined": "15"},
            }
            patt_search = {
                inst: "_pattern" + check_pattern(patt, telescope)[1]
                for inst, patt in default_patterns[telescope].items()
            }
        elif isinstance(pattern, dict):
            if (
                "mos1" in list(pattern.keys())
                or "mos2" in list(pattern.keys())
                or any([f"tm{tm_i}" in list(pattern.keys()) for tm_i in range(1, 8)])
            ):
                raise ValueError(
                    "Specific MOS/TM instruments do not need to be specified for 'pattern'; i.e. there "
                    "should be one entry for 'mos' or 'tm'."
                )
            pattern = {inst: patt.replace(" ", "") for inst, patt in pattern.items()}
            patt_search = {inst: "_pattern" + check_pattern(patt, telescope)[1] for inst, patt in pattern.items()}
        else:
            raise TypeError(
                "The 'pattern' argument must be either 'default', or a dictionary where the keys are "
                "instrument names and values are string patterns."
            )

        # Just makes the search easier down the line
        if isinstance(patt_search, dict) and "mos" in patt_search:
            patt_search.update({"mos1": patt_search["mos"], "mos2": patt_search["mos"]})

        if isinstance(patt_search, dict) and "tm" in patt_search:
            patt_search.update({f"tm{tm_i}": patt_search["tm"] for tm_i in range(1, 8)})

        some_lcs = self._get_lc_prod(outer_radius, obs_id, inst, inner_radius, lo_en, hi_en, time_bin_size, telescope)
        init_some_lcs = [some_lcs] if not isinstance(some_lcs, list) else some_lcs

        # This makes the static type checker happy
        filt_some_lcs = [p for p in init_some_lcs if isinstance(p, LightCurve)]
        if len(filt_some_lcs) != len(init_some_lcs):
            types_matched_prods = [type(en) for en in init_some_lcs]
            raise TypeError(
                f"Expected a list of objects subclassed from the LightCurve class, instead "
                f"there are {set(types_matched_prods)} entries."
            )

        matched_prods = []
        for lc in filt_some_lcs:
            if isinstance(patt_search, str):
                rel_patt_search = patt_search
            elif lc.instrument in patt_search:
                rel_patt_search = patt_search[lc.instrument]
            else:
                continue

            if rel_patt_search in lc.storage_key:
                matched_prods.append(lc)

        if len(matched_prods) == 0:
            raise NoProductAvailableError("Cannot find any lightcurves matching your input.")
        elif len(matched_prods) == 1:
            return matched_prods[0]
        else:
            return matched_prods

    # @overload signatures allow Mypy to infer that get_combined_lightcurves returns a single LightCurve (rather than
    #  LightCurve | list[LightCurve]) when outer_radius is explicitly provided
    @overload
    def get_combined_lightcurves(
        self,
        outer_radius: str | Quantity,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str = "default",
        telescope: str | None = None,
        inst: str = "combined",
    ) -> LightCurve: ...

    @overload
    def get_combined_lightcurves(
        self,
        outer_radius: str | Quantity | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str = "default",
        telescope: str | None = None,
        inst: str = "combined",
    ) -> LightCurve | list[LightCurve]: ...

    def get_combined_lightcurves(
        self,
        outer_radius: str | Quantity | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str = "default",
        telescope: str | None = None,
        inst: str = "combined",
    ) -> LightCurve | list[LightCurve]:
        """
        A method to retrieve XGA LightCurve objects that were generated by merging data from multiple
        observations. This method is a wrapper around get_lightcurves, but with obs_id='combined'
        as the default.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(100, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the lightcurve (for instance 'point' would be acceptable for a PointSource, or Quantity(0, 'kpc')).
            Default is None, meaning all lightcurves will be retrieved.
        :param Quantity lo_en: The lower energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the lightcurves you wish to retrieve, the default
            is None (which will retrieve all lightcurves regardless of energy limit).
        :param Quantity time_bin_size: The time bin size used to generate the desired lightcurve. The default value
            is None, in which case all lightcurves matching other criteria will be retrieved.
        :param dict pattern: Event selection patterns used to create lightcurves of interest. The default
            is 'default' which uses the default values for generating lightcurves for different instruments, or you
            can pass a dictionary with patterns in; e.g. {'pn': '<=4', 'mos': '<=12'}. You can also pass None, which
            means all light curves matching other search terms will be returned.
        :param str telescope: Optionally, a specific telescope to search for lightcurves can be supplied. The
            default is None, which means all lightcurves matching the other criteria will be returned.
        :param str inst: The instrument to search for. For multi-instrument combined lightcurves, pass 'combined'.
            Default is 'combined'.
        :return: An XGA LightCurve object (if there is an exact match), or a list of XGA LightCurve objects (if there
            were multiple matching products).
        :rtype: Union[LightCurve, List[LightCurve]]
        """
        return self.get_lightcurves(
            outer_radius, "combined", inst, inner_radius, lo_en, hi_en, time_bin_size, pattern, telescope
        )

    def get_aggregate_lightcurves(
        self,
        outer_radius: str | Quantity | None = None,
        inner_radius: str | Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        time_bin_size: Quantity | None = None,
        pattern: dict | str = "default",
        telescope: str | None = None,
        inst: str | None = None,
    ) -> AggregateLightCurve | list[AggregateLightCurve]:
        """
        A method to retrieve XGA AggregateLightCurve objects (i.e. lightcurves for this object that were generated at
        the same time and have been packaged together).

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the aggregate lightcurve (for instance 'point' would be acceptable for a PointSource, or
            Quantity(100, 'kpc')). Default is None, meaning all aggregate lightcurves will be retrieved.
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the aggregate lightcurve (for instance 'point' would be acceptable for a PointSource, or
            Quantity(0, 'kpc')). Default is None, meaning all aggregate lightcurves will be retrieved.
        :param Quantity lo_en: The lower energy limit of the aggregate lightcurves you wish to retrieve, the default
            is None (which will retrieve all aggregate lightcurves regardless of energy limit).
        :param Quantity hi_en: The upper energy limit of the aggregate lightcurves you wish to retrieve, the default
            is None (which will retrieve all aggregate lightcurves regardless of energy limit).
        :param Quantity time_bin_size: The time bin size used to generate the desired aggregate lightcurve. The
            default value is None, in which case all aggregate lightcurves matching other criteria will be retrieved.
        :param dict pattern: Event selection patterns used to create aggregate lightcurves of interest. The default
            is 'default' which uses the default values for generating lightcurves for different instruments, or you
            can pass a dictionary with patterns in; e.g. {'pn': '<=4', 'mos': '<=12'}. You can also pass None, which
            means all aggregate  light curves matching other search terms will be returned.
        :param str telescope: Optionally, a specific telescope to search for lightcurves can be supplied. The
            default is None, which means all lightcurves matching the other criteria will be returned.
        :return: An XGA AggregateLightCurve object (if there is an exact match), or a list of XGA AggregateLightCurve
            objects (if there were multiple matching products).
        :rtype: Union[AggregateLightCurve, List[AggregateLightCurve]]
        """
        from ..generate.common import check_pattern

        some_lcs = self._get_lc_prod(outer_radius, "combined", inst, inner_radius, lo_en, hi_en, time_bin_size)
        init_some_lcs = [some_lcs] if not isinstance(some_lcs, list) else some_lcs

        # This makes the static type checker happy
        filt_some_lcs = [p for p in init_some_lcs if isinstance(p, AggregateLightCurve)]
        if len(filt_some_lcs) != len(init_some_lcs):
            types_matched_prods = [type(en) for en in init_some_lcs]
            raise TypeError(
                f"Expected a list of objects subclassed from the AggregateLightCurve class, instead "
                f"there are {set(types_matched_prods)} entries."
            )

        # TODO SO THIS IS THE LAST GET METHOD THAT NEEDS CONVERTING TO SUPPORT DIFFERENT TELESCOPES - HOWEVER THAT IS
        #  COMPLICATED BY THE FACT THAT WE DON'T CURRENTLY AUTO-CREATE AGGREGATE LIGHTCURVES, AND THEY MIGHT BE THE
        #  ONE THING THAT IS ALREADY ALLOWED TO BE MULTI-TELESCOPE
        if telescope == "xmm":
            # TODO This is XMM specific because of the patterns currently
            # This is where we set up the search string for the patterns specified by the user.
            if pattern is None:
                patt_search = "pattern"
            elif isinstance(pattern, str):
                pattern = {"pn": "<=4", "mos": "<=12"}
                patt_search = {inst: f"_{inst}pattern" + check_pattern(patt)[1] for inst, patt in pattern.items()}
            elif isinstance(pattern, dict):
                if "mos1" in list(pattern.keys()) or "mos2" in list(pattern.keys()):
                    raise ValueError(
                        "Specific MOS instruments do not need to be specified for 'pattern'; i.e. there "
                        "should be one entry for 'mos'."
                    )
                pattern = {inst: patt.replace(" ", "") for inst, patt in pattern.items()}
                patt_search = {inst: f"_{inst}pattern" + check_pattern(patt)[1] for inst, patt in pattern.items()}
            else:
                raise TypeError(
                    "The 'pattern' argument must be either 'default', or a dictionary where the keys are "
                    "instrument names and values are string patterns."
                )

            matched_prods = []
            for lc in filt_some_lcs:
                if isinstance(patt_search, str):
                    rel_patt_search = [patt_search]
                else:
                    rel_patt_search = [patt for i, patt in patt_search.items()]

                if all([rps in lc.storage_key for rps in rel_patt_search]):
                    matched_prods.append(lc)
        else:
            matched_prods = filt_some_lcs

        if len(matched_prods) == 0:
            raise NoProductAvailableError("Cannot find any lightcurves matching your input.")
        elif len(matched_prods) == 1:
            return matched_prods[0]
        else:
            return matched_prods

    def get_att_file(self, obs_id: str, telescope: str, inst: str | None = None) -> str:
        """
        Fetches the path to the attitude file for an observation associated with this source.

        :param str obs_id: The ObsID to fetch the attitude file for.
        :param str telescope: The telescope to fetch the attitude file for.
        :param str inst: The instrument to fetch an attitude file for (though most missions do not have
            separate attitude files for different instruments).
        :return: The path to the attitude file.
        :rtype: str
        """
        att_files = self.get_products("attitude", obs_id, telescope=telescope, inst=inst)

        filt_att_files = [p for p in att_files if type(p) is MissionAttitude]
        if len(filt_att_files) != len(att_files):
            types_matched_prods = [type(en) for en in att_files]
            raise TypeError(
                f"Expected a list of MissionAttitude instances, instead there are {set(types_matched_prods)} entries."
            )

        # Perform some checks on the number of attitude files being returned
        if len(filt_att_files) > 1 and inst is None:
            raise ValueError(
                f"Multiple attitude files have been identified for {telescope}-{obs_id}, you may need to "
                "specify an instrument in the argument of this function."
            )
        elif len(filt_att_files) > 1:
            raise ValueError(
                f"Multiple attitude files have been identified for {telescope}-{obs_id}-{inst}, please "
                "contact the developer."
            )
        elif len(filt_att_files) == 0:
            raise NoProductAvailableError(
                f"No attitude file has been identified for {telescope}-{obs_id}-{inst}, the "
                f"{obs_id} dataset is incomplete and may need to be excluded from analysis"
            )

        # Now just return the path to the attitude file, so we're compatible with the behaviour of this method
        return filt_att_files[0].path

    def source_back_regions(
        self,
        reg_type: str,
        telescope: str,
        obs_id: str | None = None,
        central_coord: Quantity | SkyCoord | None = None,
    ) -> tuple[SkyRegion, SkyRegion]:
        """
        A method to retrieve source region and background region objects for a given source type with a
        given central coordinate.

        :param str reg_type: The type of region which we wish to get from the source.
        :param str telescope: The telescope that the region is associated with - this needs to be supplied to
            retrieve an image to convert source regions between pixel and sky coordinates.
        :param str obs_id: The ObsID that the region is associated with (if appropriate).
        :param Quantity central_coord: The central coordinate of the region.
        :return: The method returns both the source region and the associated background region.
        :rtype: Tuple[SkyRegion, SkyRegion]
        """
        if central_coord is None:
            central_coord = self._default_coord

        if isinstance(central_coord, Quantity):
            centre = SkyCoord(*central_coord.to("deg"))
        elif isinstance(central_coord, SkyCoord):
            centre = central_coord
        else:
            raise TypeError("The 'central_coord' argument must be of type Quantity or SkyCoord.")

        # In case combined gets passed as the ObsID at any point
        if obs_id == "combined":
            obs_id = None

        # The search radius won't be used by the user, just peak finding solutions
        allowed_rtype = ["r2500", "r500", "r200", "custom", "search", "point"]
        if type(self) is BaseSource:
            raise TypeError("BaseSource class does not have the necessary information to select a source region.")
        elif telescope not in self.telescopes:
            raise NotAssociatedError(f"The telescope {telescope} is not associated with {self.name}.")
        elif obs_id is not None and obs_id not in self.obs_ids[telescope]:
            raise NotAssociatedError(f"The ObsID {telescope}-{obs_id} is not associated with {self.name}.")
        elif reg_type not in allowed_rtype:
            raise ValueError("The only allowed region types are {}".format(", ".join(allowed_rtype)))
        elif reg_type in ["r2500", "r500", "r200"] and reg_type not in self._radii:
            raise ValueError(f"There is no {reg_type} associated with {self.name}")
        elif reg_type in self._radii:
            # We know for certain that the radius will be in degrees, but it has to be converted to degrees
            #  before being stored in the radii attribute
            radius = self._radii[reg_type]
            src_reg = CircleSkyRegion(centre, radius.to("deg"))
        elif reg_type not in self._radii:
            raise ValueError(f"{reg_type} is a valid region type, but is not associated with this source.")
        else:
            raise XGADeveloperError("A scenario has not been covered in the source_back_regions if-else statement.")

        # Here is where we initialise the background regions, first in pixel coords, then converting to ra-dec.
        # TODO Verify that just using the first image is okay
        # For telescopes where we have combined instrument data by default, we have to make sure we look for it
        if not COMBINED_INSTS[telescope]:
            poss_ims = self.get_images(obs_id, telescope=telescope)
        else:
            poss_ims = self.get_images(obs_id, telescope=telescope, inst="combined")
        im = poss_ims[0] if isinstance(poss_ims, list) else poss_ims
        src_pix_reg = src_reg.to_pixel(im.radec_wcs)
        # TODO Try and remember why I had to convert to pixel regions to make it work
        if isinstance(src_reg, EllipseSkyRegion):
            # Here we multiply the inner width/height by 1.05 (to just slightly clear the source region),
            #  and the outer width/height by 1.5 (standard for XCS) - default values
            # Ideally this would be an annulus region, but they are bugged in regions v0.4, so we must bodge
            in_reg = EllipsePixelRegion(
                src_pix_reg.center,
                src_pix_reg.width * self._back_inn_factor,
                src_pix_reg.height * self._back_inn_factor,
                src_pix_reg.angle,
            )
            out_reg = EllipsePixelRegion(
                src_pix_reg.center,
                src_pix_reg.width * self._back_out_factor,
                src_pix_reg.height * self._back_out_factor,
                src_pix_reg.angle,
            )
            bck_reg = out_reg.symmetric_difference(in_reg)
        elif isinstance(src_reg, CircleSkyRegion):
            in_reg = CirclePixelRegion(src_pix_reg.center, src_pix_reg.radius * self._back_inn_factor)
            out_reg = CirclePixelRegion(src_pix_reg.center, src_pix_reg.radius * self._back_out_factor)
            bck_reg = out_reg.symmetric_difference(in_reg)

        bck_reg = bck_reg.to_sky(im.radec_wcs)

        return src_reg, bck_reg

    def within_region(self, region: SkyRegion, telescope: str) -> Annotated[NDArray[np.object_], SkyRegion] | None:
        """
        This method finds contaminating sources (detected by the specified telescope) that lie within the user
        supplied region.

        :param SkyRegion region: The region in which we wish to search for interloper sources (for instance
            a source region or background region).
        :param str telescope: The telescope whose regions we should search.
        :return: A list of regions that lie within the user supplied region.
        :rtype: List[SkyRegion]
        """
        # For telescopes where we have combined instrument data by default, we have to make sure we look for it
        if not COMBINED_INSTS[telescope]:
            poss_ims = self.get_images(telescope=telescope)
        else:
            poss_ims = self.get_images(telescope=telescope, inst="combined")
        im = poss_ims[0] if isinstance(poss_ims, list) else poss_ims

        inter_regs = self.interloper_regions[telescope]
        crossover = np.array(
            [region.intersection(r).to_pixel(im.radec_wcs).to_mask().data.sum() != 0 for r in inter_regs]
        )

        # TODO Should this really return None?
        if crossover.sum() != 0:
            reg_within = np.array(inter_regs)[crossover]
        else:
            reg_within = None

        return reg_within  # type: ignore[no-any-return]

    def get_interloper_regions(self, telescope: str, flattened: bool = False) -> list | dict:
        """
        This get method provides a way to access the regions that have been designated as interlopers (i.e.
        not the source region that a particular Source has been designated to investigate) for all observations.
        They can either be retrieved in a dictionary with ObsIDs as the keys, or a flattened single list with no
        ObsID context.

        :param str telescope: The telescope for which we wish to retrieve regions.
        :param bool flattened: If true then the regions are returned as a single list of region objects. Otherwise
            they are returned as a dictionary with ObsIDs as keys. Default is False.
        :return: Either a list of region objects, or a dictionary with ObsIDs as keys.
        :rtype: Union[List,Dict]
        """
        if type(self) is BaseSource:
            raise TypeError("BaseSource objects don't have enough information to know which sources are interlopers.")
        elif telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")

        # If flattened then a list is returned rather than the original dictionary with
        if not flattened:
            return deepcopy(self._other_regions[telescope])
        else:
            # Iterate through the ObsIDs in the dictionary and add the resulting lists together
            flat_ret_reg = []
            for o in self._other_regions[telescope]:
                flat_ret_reg += deepcopy(self._other_regions[telescope][o])

            return flat_ret_reg

    def get_source_mask(
        self,
        reg_type: str,
        telescope: str,
        obs_id: str | None = None,
        central_coord: Quantity | SkyCoord | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Method to retrieve source and background masks for the given region type.

        :param str reg_type: The type of region for which to retrieve the mask.
        :param str telescope: The telescope for which to retrieve the mask.
        :param str obs_id: The ObsID that the mask is associated with (if appropriate).
        :param Quantity central_coord: The central coordinate of the region.
        :return: The source and background masks for the requested ObsID (or the combined image if no ObsID).
        :rtype: Tuple[np.ndarray, np.ndarray]
        """
        if obs_id == "combined":
            obs_id = None

        if central_coord is None:
            central_coord = self._default_coord

        # Don't need to do a bunch of checks, because the method I call to make the
        #  mask does all the checks anyway
        src_reg, bck_reg = self.source_back_regions(reg_type, telescope, obs_id, central_coord)

        # I assume that if no ObsID is supplied, then the user wishes to have a mask for the combined data
        if obs_id is None:
            # comb_images = self.get_products("combined_image", telescope=telescope)
            comb_images = self.get_combined_images(telescope=telescope)
            comb_images = [comb_images] if not isinstance(comb_images, list) else comb_images
            if len(comb_images) != 0:
                mask_image = comb_images[0]
            else:
                raise NoProductAvailableError("There are no combined products available to generate a mask for.")
        else:
            # Just grab the first instrument that comes out the get method, the masks should be the same.
            # mask_image = self.get_products("image", obs_id, telescope=telescope)[0]
            # For telescopes where we have combined instrument data by default, we have to make sure we look for it
            if not COMBINED_INSTS[telescope]:
                mask_images = self.get_images(obs_id=obs_id, telescope=telescope)
            else:
                mask_images = self.get_images(obs_id=obs_id, telescope=telescope, inst="combined")
            mask_image = mask_images[0] if isinstance(mask_images, list) else mask_images

        mask = src_reg.to_pixel(mask_image.radec_wcs).to_mask().to_image(mask_image.shape)
        back_mask = bck_reg.to_pixel(mask_image.radec_wcs).to_mask().to_image(mask_image.shape)

        # If the masks are None, then they are set to an array of zeros
        if mask is None:
            mask = np.zeros(mask_image.shape)
        if back_mask is None:
            back_mask = np.zeros(mask_image.shape)

        return mask, back_mask

    def get_interloper_mask(
        self, telescope: str, obs_id: str | None = None, region_distance: Quantity | None = None
    ) -> ndarray:
        """
        Returns a mask for a given ObsID (or combined data if no ObsID given) that will remove any sources
        that have not been identified as the source of interest.

        :param str telescope: The telescope for which to retrieve the mask.
        :param str obs_id: The ObsID that the mask is associated with (if appropriate).
        :param Quantity region_distance: The distance from the central coordinate within which contaminating regions
            will be included in this mask. Introduced as a counter to the very large numbers of regions associated
            with eROSITA observations. Default is None, in which case all contaminating regions will be included in
            the mask.
        :return: A numpy array of 0s and 1s which acts as a mask to remove interloper sources.
        :rtype: ndarray
        """
        # TODO I HAVE MADE IT SO THAT INTERLOPER MASKS ARE GENERATED ON DEMAND, RATHER THAN JUST AS A SOURCE
        #  IS DECLARED. I HOPE THAT THIS WILL MAKE THE DECLARATION OF SOURCES WITH EROSITA DATA CONSIDERABLY FASTER.
        #  HOWEVER I STILL HAVE NOT MADE USE OF THE NEW REGION DISTANCE FEATURE ANYWHERE YET, SO THE NEXT JOB IS TO
        #  SET A MAXIMUM DISTANCE FOR MASK GENERATION (FOR EROSITA ONLY AT THE MOMENT MAYBE?) THAT WILL SPEED UP THE
        #  PROCESS OF GENERATING THE MASK WHEN IT IS ACTUALLY NEEDED

        # If ObsID is None then we take it that the user wants the combined mask for the specified telescope (combined
        #  as in all contaminating regions from all ObsIDs for that telescope removed). As such we change the value
        #  of the variable here, making the rest of the function a little neater
        if obs_id is None:
            obs_id = "combined"

        # We check that the user hasn't requested a telescope or ObsID that just isn't associated with this source
        if telescope not in self.telescopes:
            raise NotAssociatedError(
                "Telescope {t} is not associated with {s}; only {a} are available.".format(
                    t=telescope, s=self.name, a=", ".join(self.telescopes)
                )
            )
        elif obs_id is not None and obs_id != "combined" and obs_id not in self.obs_ids[telescope]:
            raise NotAssociatedError(
                "ObsID {o} is not associated with {s}; only {a} are available".format(
                    o=obs_id, s=self.name, a=", ".join(self.obs_ids[telescope])
                )
            )

        # Check whether an acceptable 'region_distance' argument has been passed.
        if region_distance is not None and (
            not region_distance.unit.is_equivalent("deg") and not region_distance.unit.is_equivalent("kpc")
        ):
            raise UnitConversionError(
                "The 'region_distance' argument must be supplied in units that are convertible to degrees or kpc."
            )
        elif region_distance is not None:
            region_distance = self.convert_radius(region_distance, "deg").value
            # The reg_dist_key will be used to store the mask generated for this distance, so that if it is asked for
            #  again we won't have to regenerate it
            reg_dist_key = region_distance
        elif region_distance is None:
            # The reg_dist_key value of 'all' will supersede all others, if it exists then that is what will be used
            reg_dist_key = "all"

        # Check that we aren't a BaseSource, as that won't have any contaminating regions defined
        if self is BaseSource:
            raise TypeError("BaseSource objects don't have enough information to know which sources are interlopers.")

        # Here we get to the business of retrieving or generating/storing masks
        # The first case we deal with is where the requested mask doesn't exist, and nor does an 'all' mask, which
        #  is essentially a master interloper mask where no maximum inclusion distance (set by region_distance) was
        #  specified. We will always use the master mask if it exists, but we'll generate the one specified by the
        #  region distance in this case
        if (
            reg_dist_key not in self._interloper_masks[telescope][obs_id]
            and "all" not in self._interloper_masks[telescope][obs_id]
        ):
            # Grab an image based on whether the ObsID is combined or specific
            if obs_id == "combined":
                try:
                    im = self.get_combined_images(telescope=telescope)
                except NoProductAvailableError as err:
                    if len(self.obs_ids[telescope]) == 1:
                        raise NoProductAvailableError(
                            f"No multi-observation combined image is available for {self.name} "
                            f"({PRETTY_TELESCOPE_NAMES[telescope]}) because only a single ObsID "
                            f"({self.obs_ids[telescope][0]}) is associated; please specify "
                            f"obs_id='{self.obs_ids[telescope][0]}'."
                        ) from err
                    raise NoProductAvailableError(
                        f"No combined image is available for {self.name} ({PRETTY_TELESCOPE_NAMES[telescope]}) to "
                        f"generate a combined interloper mask; please generate combined images first or specify an "
                        f"obs_id (available: {', '.join(self.obs_ids[telescope])})."
                    ) from err
            elif not COMBINED_INSTS[telescope]:
                im = self.get_images(obs_id, telescope=telescope)
            else:
                im = self.get_images(obs_id, telescope=telescope, inst="combined")

            if isinstance(im, list):
                im = im[0]

            # Generate the mask as instructed, with the specified region_distance (which could well be None, which
            #  would result in a 'master mask'
            mask = self._generate_interloper_mask(im, region_distance)
            # Then we store the generated mask for later, in case the same one is requested
            self._interloper_masks[telescope][obs_id][reg_dist_key] = mask

        # If a master mask is present, we'll just use that one
        elif "all" in self._interloper_masks[telescope][obs_id]:
            mask = self._interloper_masks[telescope][obs_id]["all"]
        # And failing that, the specific mask that has been requested (specified by the region_distance argument)
        #  must already exist, so we grab that and serve it to the user.
        else:
            mask = self._interloper_masks[telescope][obs_id][reg_dist_key]

        return mask

    def get_mask(
        self,
        reg_type: str,
        telescope: str,
        obs_id: str | None = None,
        central_coord: Quantity | SkyCoord | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Method to retrieve source and background masks for the given region type, WITH INTERLOPERS REMOVED.

        :param str reg_type: The type of region for which to retrieve the interloper corrected mask.
        :param str telescope: The telescope for which to retrieve the mask.
        :param str obs_id: The ObsID that the mask is associated with (if appropriate).
        :param Quantity central_coord: The central coordinate of the region.
        :return: The source and background masks for the requested ObsID (or the combined image if no ObsID).
        :rtype: Tuple[np.ndarray, np.ndarray]
        """
        # Grabs the source masks without interlopers removed
        src_mask, bck_mask = self.get_source_mask(reg_type, telescope, obs_id, central_coord)
        # Grabs the interloper mask
        interloper_mask = self.get_interloper_mask(telescope, obs_id)

        # Multiplies the uncorrected source and background masks with the interloper masks to correct
        #  for interloper sources
        total_src_mask = src_mask * interloper_mask
        total_bck_mask = bck_mask * interloper_mask

        return total_src_mask, total_bck_mask

    def get_custom_mask(
        self,
        outer_rad: Quantity,
        telescope: str,
        inner_rad: Quantity = Quantity(0, "arcsec"),
        obs_id: str | None = None,
        central_coord: Quantity | None = None,
        remove_interlopers: bool = True,
    ) -> np.ndarray:
        """
        A simple, but powerful method, to generate mask a mask within a custom radius for a given ObsID.

        :param Quantity outer_rad: The outer radius of the mask.
        :param str telescope: The telescope for which to retrieve the mask.
        :param Quantity inner_rad: The inner radius of the mask, the default is zero arcseconds.
        :param str obs_id: The ObsID for which to generate the mask, default is None which will return a mask
            generated from a combined image.
        :param Quantity central_coord: The central coordinates of the mask, the default is None which
            will use the default coordinates of the source.
        :param bool remove_interlopers: Whether an interloper mask should be combined with the custom mask to
            remove interloper point sources.
        :return: A numpy array containing the desired mask.
        :rtype: np.ndarray
        """
        if central_coord is None:
            central_coord = self._default_coord

        if obs_id is None:
            # Doesn't matter which combined images, just need the size and coord conversion powers
            im = self.get_combined_images(telescope=telescope)
        elif not COMBINED_INSTS[telescope]:
            # Again so long as the image matches the ObsID passed in by the user I don't care what instrument
            #  its from
            im = self.get_images(obs_id=obs_id, telescope=telescope)
        else:
            im = self.get_images(obs_id=obs_id, telescope=telescope, inst="combined")

        # If it's not an instance of Image that means a list of Images has been returned, and as I only want
        #  the WCS information and the shape of the image I don't care which one we use
        if not isinstance(im, Image):
            im = im[0]

        # Convert the inner and outer radii to degrees, so they can be easily converted to pixels
        outer_rad = self.convert_radius(outer_rad, "deg")
        inner_rad = self.convert_radius(inner_rad, "deg")
        pix_to_deg = pix_deg_scale(central_coord, im.radec_wcs)

        # Making sure the inner and outer radii are whole integer numbers, as they are now in pixel units
        outer_rad = np.array([int(np.ceil(outer_rad / pix_to_deg).value)])
        inner_rad = np.array([int(np.floor(inner_rad / pix_to_deg).value)])
        # Convert the chosen central coordinates to pixels
        pix_centre = im.coord_conv(central_coord, "pix")

        # Generate our custom mask
        custom_mask = annular_mask(pix_centre, inner_rad, outer_rad, im.shape)

        # And applying an interloper mask if the user wants that.
        if remove_interlopers:
            interloper_mask = self.get_interloper_mask(telescope, obs_id)
            custom_mask = custom_mask * interloper_mask
        return custom_mask

    def get_snr(
        self,
        outer_radius: Quantity | str,
        telescope: str,
        central_coord: Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        obs_id: str | None = None,
        inst: str | None = None,
        psf_corr: bool = False,
        psf_model: str | None = None,
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
        allow_negative: bool = False,
        exp_corr: bool = True,
    ) -> np.float64:
        """
        This takes a region type and central coordinate and calculates the signal-to-noise ratio.
        The background region is constructed using the back_inn_rad_factor and back_out_rad_factor
        values, the defaults of which are 1.05*radius and 1.5*radius respectively.

        :param Quantity/str outer_radius: The radius that SNR should be calculated within, this can either be a
            named radius such as r500, or an astropy Quantity.
        :param str telescope: The telescope which, when combined with the ObsID, we wish to calculate the
            signal-to-noise for.
        :param Quantity central_coord: The central coordinate of the region.
        :param Quantity lo_en: The lower energy bound of the ratemap to use to calculate the SNR. Default is None,
            in which case the lower energy bound for peak finding will be used (default is 0.5keV).
        :param Quantity hi_en: The upper energy bound of the ratemap to use to calculate the SNR. Default is None,
            in which case the upper energy bound for peak finding will be used (default is 2.0keV).
        :param str obs_id: An ObsID of a specific ratemap to use for the SNR calculation. Default is None, which
            means the combined ratemap will be used. Please note that inst must also be set to use this option.
        :param str inst: The instrument of a specific ratemap to use for the SNR calculation. Default is None, which
            means the combined ratemap will be used.
        :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
        :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used. If None is
            passed (the default), then 'ELLBETA' is used for XMM, but for other telescopes an error will be raised
            as PSF correction is not yet implemented.
        :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
        :param bool allow_negative: Should pixels in the background subtracted count map be allowed to go below
            zero, which results in a lower signal-to-noise (and can result in a negative signal-to-noise).
        :param bool exp_corr: Should signal to noises be measured with exposure time correction, default is True. I
            recommend that this be true for combined observations, as exposure time could change quite dramatically
            across the combined product.
        :return: The signal-to-noise ratio.
        :rtype: float
        """
        # Checking if the user passed any energy limits of their own
        if lo_en is None:
            lo_en = self._peak_lo_en
        if hi_en is None:
            hi_en = self._peak_hi_en

        # If psf_corr is True but psf_model is None, we need to set a default based on the telescope
        if psf_corr and psf_model is None:
            if telescope == "xmm":
                psf_model = "ELLBETA"
            else:
                raise NotImplementedError(
                    f"PSF correction is not yet implemented for {PRETTY_TELESCOPE_NAMES[telescope]}."
                )

        # Parsing the ObsID and instrument options, see if they want to use a specific ratemap
        if obs_id is None and inst is None:
            # Here the user hasn't set ObsID or instrument, so we use the combined data
            rt = self.get_combined_ratemaps(
                lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )

        elif obs_id is not None and inst is not None:
            # Both ObsID and instrument have been set by the user
            rt = self.get_ratemaps(
                obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )
        else:
            raise ValueError(
                f"If you wish to use a specific ratemap for {self.name}'s signal to noise calculation, please "
                "pass both 'obs_id' and 'inst'."
            )

        if isinstance(outer_radius, str):
            # Grabs the interloper removed source and background region masks. If the ObsID is None the get_mask
            #  method understands that means it should return the mask for the combined data
            src_mask, bck_mask = self.get_mask(outer_radius, telescope, obs_id, central_coord)
        else:
            # Here we have the case where the user has passed a custom outer radius, so we need to generate a
            #  custom mask for it
            src_mask = self.get_custom_mask(outer_radius, telescope, obs_id=obs_id, central_coord=central_coord)
            bck_mask = self.get_custom_mask(
                outer_radius * self._back_out_factor,
                telescope,
                outer_radius * self._back_inn_factor,
                obs_id=obs_id,
                central_coord=central_coord,
            )

        # To appease the type checker, and as a safety check
        if isinstance(rt, list) and len(rt) == 1:
            final_rt = rt[0]
        elif isinstance(rt, list) and len(rt) != 1:
            raise MultipleMatchError(
                "Multiple RateMap products have been retrieved based on your input, contact the developers."
            )
        elif isinstance(rt, RateMap):
            final_rt = rt
        else:
            raise XGADeveloperError("A non-RateMap product has been returned as a RateMap in the get_snr method.")

        # We use the ratemap's built in signal-to-noise calculation method
        sn = final_rt.signal_to_noise(src_mask, bck_mask, exp_corr, allow_negative)

        return sn

    def get_counts(
        self,
        outer_radius: Quantity | str,
        telescope: str,
        central_coord: Quantity | None = None,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        obs_id: str | None = None,
        inst: str | None = None,
        psf_corr: bool = False,
        psf_model: str | None = None,
        psf_bins: int = 4,
        psf_algo: str = "rl",
        psf_iter: int = 15,
    ) -> Quantity:
        """
        This takes a region type and central coordinate and calculates the background subtracted X-ray counts.
        The background region is constructed using the back_inn_rad_factor and back_out_rad_factor
        values, the defaults of which are 1.05*radius and 1.5*radius respectively.

        :param Quantity/str outer_radius: The radius that counts should be calculated within, this can either be a
            named radius such as r500, or an astropy Quantity.
        :param str telescope: The telescope which, when combined with the ObsID, we wish to calculate the
            counts for.
        :param Quantity central_coord: The central coordinate of the region.
        :param Quantity lo_en: The lower energy bound of the ratemap to use to calculate the counts. Default is None,
            in which case the lower energy bound for peak finding will be used (default is 0.5keV).
        :param Quantity hi_en: The upper energy bound of the ratemap to use to calculate the counts. Default is None,
            in which case the upper energy bound for peak finding will be used (default is 2.0keV).
        :param str obs_id: An ObsID of a specific ratemap to use for the counts calculation. Default is None, which
            means the combined ratemap will be used. Please note that inst must also be set to use this option.
        :param str inst: The instrument of a specific ratemap to use for the counts calculation. Default is None, which
            means the combined ratemap will be used.
        :param bool psf_corr: Sets whether you wish to use a PSF corrected ratemap or not.
        :param str psf_model: If the ratemap you want to use is PSF corrected, this is the PSF model used. If None is
            passed (the default), then 'ELLBETA' is used for XMM, but for other telescopes an error will be raised
            as PSF correction is not yet implemented.
        :param int psf_bins: If the ratemap you want to use is PSF corrected, this is the number of PSFs per
            side in the PSF grid.
        :param str psf_algo: If the ratemap you want to use is PSF corrected, this is the algorithm used.
        :param int psf_iter: If the ratemap you want to use is PSF corrected, this is the number of iterations.
        :return: The background subtracted counts.
        :rtype: Quantity
        """
        # Checking if the user passed any energy limits of their own
        if lo_en is None:
            lo_en = self._peak_lo_en
        if hi_en is None:
            hi_en = self._peak_hi_en

        # If psf_corr is True but psf_model is None, we need to set a default based on the telescope
        if psf_corr and psf_model is None:
            if telescope == "xmm":
                psf_model = "ELLBETA"
            else:
                raise NotImplementedError(
                    f"PSF correction is not yet implemented for {PRETTY_TELESCOPE_NAMES[telescope]}."
                )

        # Parsing the ObsID and instrument options, see if they want to use a specific ratemap
        if all([obs_id is None, inst is None]):
            # Here the user hasn't set ObsID or instrument, so we use the combined data
            rt = self.get_combined_ratemaps(
                lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )

        elif all([obs_id is not None, inst is not None]):
            # Both ObsID and instrument have been set by the user
            rt = self.get_ratemaps(
                obs_id, inst, lo_en, hi_en, psf_corr, psf_model, psf_bins, psf_algo, psf_iter, telescope=telescope
            )
        else:
            raise ValueError(
                f"If you wish to use a specific ratemap for {self.name}'s count calculation, please "
                " pass both 'obs_id' and 'inst'."
            )

        if isinstance(outer_radius, str):
            # Grabs the interloper removed source and background region masks. If the ObsID is None the get_mask
            #  method understands that means it should return the mask for the combined data
            src_mask, bck_mask = self.get_mask(outer_radius, telescope, obs_id, central_coord)
        else:
            # Here we have the case where the user has passed a custom outer radius, so we need to generate a
            #  custom mask for it
            src_mask = self.get_custom_mask(outer_radius, telescope, obs_id=obs_id, central_coord=central_coord)
            bck_mask = self.get_custom_mask(
                outer_radius * self._back_out_factor,
                telescope,
                outer_radius * self._back_inn_factor,
                obs_id=obs_id,
                central_coord=central_coord,
            )

        # To appease the type checker, and as a safety check
        if isinstance(rt, list) and len(rt) == 1:
            final_rt = rt[0]
        elif isinstance(rt, list) and len(rt) != 1:
            raise MultipleMatchError(
                "Multiple RateMap products have been retrieved based on your input, contact the developers."
            )
        elif isinstance(rt, RateMap):
            final_rt = rt
        else:
            raise XGADeveloperError("A non-RateMap product has been returned as a RateMap in the get_counts method.")

        # We use the ratemap's built in background subtracted counts calculation method
        cnts = final_rt.background_subtracted_counts(src_mask, bck_mask)

        return cnts

    def regions_within_radii(
        self,
        inner_radius: Quantity,
        outer_radius: Quantity,
        telescope: str,
        deg_central_coord: Quantity,
        regions_to_search: np.ndarray | list | None = None,
    ) -> Annotated[NDArray[np.object_], SkyRegion]:
        """
        This function finds and returns any interloper regions (by default) that have any part of their boundary
        within the specified radii, centered on the specified central coordinate. Users may also pass their own
        array of regions to check.

        :param Quantity inner_radius: The inner radius of the area to search for interlopers in.
        :param Quantity outer_radius: The outer radius of the area to search for interlopers in.
        :param str telescope: The telescope for which we wish to retrieve regions within the specified radii.
        :param Quantity deg_central_coord: The central coordinate (IN DEGREES) of the area to search for
            interlopers in.
        :param np.ndarray/list regions_to_search: An optional parameter that allows the user to pass a specific
            list of regions to check. Default is None, in which case the interloper_regions internal list
            will be used.
        :return: A numpy array of the interloper regions (or user passed regions) within the specified area.
        :rtype: np.ndarray
        """

        def perimeter_points(
            reg_cen_x: float, reg_cen_y: float, reg_major_rad: float, reg_minor_rad: float, rotation: float
        ) -> np.ndarray:
            """
            An internal function to generate thirty x-y positions on the boundary of a particular region.

            :param float reg_cen_x: The x position of the centre of the region, in degrees.
            :param float reg_cen_y: The y position of the centre of the region, in degrees
            :param float reg_major_rad: The semi-major axis of the region, in degrees.
            :param float reg_minor_rad: The semi-minor axis of the region, in degrees.
            :param float rotation: The rotation of the region, in radians.
            :return: An array of thirty x-y coordinates on the boundary of the region.
            :rtype: np.ndarray
            """
            # Just the numpy array of angles (in radians) to find the x-y points of
            angs = np.linspace(0, 2 * np.pi, 30)

            # This is just the parametric equation of an ellipse - I only include the displacement to the
            #  central coordinates of the region AFTER it has been rotated
            x = reg_major_rad * np.cos(angs)
            y = reg_minor_rad * np.sin(angs)

            # Sets of the rotation matrix
            rot_mat = np.array([[np.cos(rotation), -1 * np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])

            # Just rotates the edge coordinates to match the known rotation of this particular region
            edge_coords = (rot_mat @ np.vstack([x, y])).T

            # Now I re-centre the region
            edge_coords[:, 0] += reg_cen_x
            edge_coords[:, 1] += reg_cen_y

            return edge_coords

        if deg_central_coord.unit != deg:
            raise UnitConversionError(
                "The central coordinate ('deg_central_coord') must be in degrees for this function."
            )

        if telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")

        # If no custom regions array was passed, we use the internal array of interloper regions
        if regions_to_search is None:
            regions_to_search = self.interloper_regions[telescope].copy()

        inner_radius = self.convert_radius(inner_radius, "deg")
        outer_radius = self.convert_radius(outer_radius, "deg")

        # Then we can check to make sure that the outer radius is larger than the inner radius
        if inner_radius >= outer_radius:
            raise ValueError("The 'inner_radius' argument cannot be larger than or equal to 'outer_radius'.".format())

        # I think my last attempt at this type of function was made really slow by something to with the regions
        #  module, so I'm going to try and move away from that here
        # This is horrible I know, but it basically generates points on the boundary of each interloper, and then
        #  calculates their distance from the central coordinate. So you end up with an Nx30 (because 30 is
        #  how many points I generate) and N is the number of potential interlopers
        int_dists = np.array(
            [
                np.sqrt(
                    np.sum(
                        (
                            perimeter_points(
                                r.center.ra.value,
                                r.center.dec.value,
                                r.width.to("deg").value / 2,
                                r.height.to("deg").value / 2,
                                r.angle.to("rad").value,
                            )
                            - deg_central_coord.value
                        )
                        ** 2,
                        axis=1,
                    )
                )
                for r in regions_to_search
            ]
        )

        # Finds which of the possible interlopers have any part of their boundary within the annulus in consideration
        int_within = np.unique(np.where((int_dists < outer_radius.value) & (int_dists > inner_radius.value))[0])

        return np.array(regions_to_search)[int_within]  # type: ignore[no-any-return]

    @no_type_check
    def get_annular_sas_region(
        self,
        inner_radius: Quantity,
        outer_radius: Quantity,
        obs_id: str,
        inst: str,
        output_unit: UnitBase | str = xmm_sky,
        rot_angle: Quantity = Quantity(0, "deg"),
        interloper_regions: np.ndarray | None = None,
        central_coord: Quantity | None = None,
    ) -> str:
        """
        A method to generate a SAS region string for an arbitrary circular or elliptical annular region, with
        interloper sources removed.

        :param Quantity inner_radius: The inner radius/radii of the region you wish to generate in SAS, if the
            quantity has multiple elements then an elliptical region will be generated, with the first element
            being the inner radius on the semi-major axis, and the second on the semi-minor axis.
        :param Quantity outer_radius: The inner outer_radius/radii of the region you wish to generate in SAS, if the
            quantity has multiple elements then an elliptical region will be generated, with the first element
            being the outer radius on the semi-major axis, and the second on the semi-minor axis.
        :param str obs_id: The ObsID of the observation you wish to generate the SAS region for.
        :param str inst: The instrument of the observation you to generate the SAS region for.
        :param UnitBase/str output_unit: The output unit for this SAS region, either xmm_sky or xmm_det.
        :param np.ndarray interloper_regions: The interloper regions to remove from the source region,
            default is None, in which case the function will run self.regions_within_radii.
        :param Quantity rot_angle: The rotation angle of the source region, default is zero degrees.
        :param Quantity central_coord: The coordinate on which to centre the source region, default is
            None in which case the function will use the default_coord of the source object.
        :return: A string for use in a SAS routine that describes the source region, and the regions
            to cut out of it.
        :rtype: str
        """
        # TODO Again this doesn't really belong in the BaseSource class - it is SAS specific so should be moved, but
        #  not right now!
        if central_coord is None:
            central_coord = self._default_coord

        # These checks/conversions are already done by the evselect_spectrum command, but I don't
        #  mind doing them again
        inner_radius = self.convert_radius(inner_radius, "deg")
        outer_radius = self.convert_radius(outer_radius, "deg")

        # Then we can check to make sure that the outer radius is larger than the inner radius
        if inner_radius.isscalar and inner_radius >= outer_radius:
            raise ValueError(
                f"A SAS circular region for {self.name} cannot have an inner_radius larger than or equal to its "
                "outer_radius"
            )
        elif not inner_radius.isscalar and (inner_radius[0] >= outer_radius[0] or inner_radius[1] >= outer_radius[1]):
            raise ValueError(
                f"A SAS elliptical region for {self.name} cannot have inner radii larger than or equal to its "
                "outer radii"
            )

        if output_unit == xmm_det:
            c_str = "DETX,DETY"
            raise NotImplementedError(
                "This coordinate system is not yet supported, and isn't a priority. Please "
                "submit an issue on https://github.com/DavidT3/XGA/issues if you particularly "
                "want this."
            )
        elif output_unit == xmm_sky:
            c_str = "X,Y"
        else:
            raise NotImplementedError(
                "Only detector and sky coordinates are currently supported for generating SAS region strings."
            )

        # We need a matching image to perform the coordinate conversion we require
        rel_ims = self.get_images(obs_id, inst, telescope="xmm")
        rel_im = rel_ims[0] if isinstance(rel_ims, list) else rel_ims

        # We can set our own offset value when we call this function, but I don't think I need to
        sky_to_deg = sky_deg_scale(rel_im, central_coord).value

        # We need our chosen central coordinates in the right units of course
        xmm_central_coord = rel_im.coord_conv(central_coord, output_unit)
        # And just to make sure the central coordinates are in degrees
        deg_central_coord = rel_im.coord_conv(central_coord, deg)

        # If the user doesn't pass any regions, then we have to find them ourselves. I decided to allow this
        #  so that within_radii can just be called once externally for a set of ObsID-instrument combinations,
        #  like in evselect_spectrum for instance.
        if interloper_regions is None and inner_radius.isscalar:
            interloper_regions = self.regions_within_radii(inner_radius, outer_radius, "xmm", deg_central_coord)
        elif interloper_regions is None and not inner_radius.isscalar:
            interloper_regions = self.regions_within_radii(
                min(inner_radius), max(outer_radius), "xmm", deg_central_coord
            )

        # So now we convert our interloper regions into their SAS equivalents
        sas_interloper = [self._interloper_sas_string(i, rel_im, output_unit) for i in interloper_regions]

        if inner_radius.isscalar and inner_radius.value != 0:
            # And we need to define a SAS string for the actual region of interest
            sas_source_area = "(({t}) IN annulus({cx},{cy},{ri},{ro}))"
            sas_source_area = sas_source_area.format(
                t=c_str,
                cx=xmm_central_coord[0].round(4).value,
                cy=xmm_central_coord[1].round(4).value,
                ri=(inner_radius.value / sky_to_deg).round(4),
                ro=(outer_radius.value / sky_to_deg).round(4),
            )
        # If the inner radius is zero then we write a circle region, because it seems that's a LOT faster in SAS
        elif inner_radius.isscalar and inner_radius.value == 0:
            sas_source_area = "(({t}) IN circle({cx},{cy},{r}))"
            sas_source_area = sas_source_area.format(
                t=c_str,
                cx=xmm_central_coord[0].round(4).value,
                cy=xmm_central_coord[1].round(4).value,
                r=(outer_radius.value / sky_to_deg).round(4),
            )
        elif not inner_radius.isscalar and inner_radius[0].value != 0:
            sas_source_area = "(({t}) IN elliptannulus({cx},{cy},{wi},{hi},{wo},{ho},{rot},{rot}))"
            sas_source_area = sas_source_area.format(
                t=c_str,
                cx=xmm_central_coord[0].round(4).value,
                cy=xmm_central_coord[1].round(4).value,
                wi=(inner_radius[0].value / sky_to_deg).round(4),
                hi=(inner_radius[1].value / sky_to_deg).round(4),
                wo=(outer_radius[0].value / sky_to_deg).round(4),
                ho=(outer_radius[1].value / sky_to_deg).round(4),
                rot=rot_angle.to("deg").round(4).value,
            )
        elif not inner_radius.isscalar and inner_radius[0].value == 0:
            sas_source_area = "(({t}) IN ellipse({cx},{cy},{w},{h},{rot}))"
            sas_source_area = sas_source_area.format(
                t=c_str,
                cx=xmm_central_coord[0].round(4).value,
                cy=xmm_central_coord[1].round(4).value,
                w=(outer_radius[0].value / sky_to_deg).round(4),
                h=(outer_radius[1].value / sky_to_deg).round(4),
                rot=rot_angle.to("deg").round(4).value,
            )

        # Combining the source region with the regions we need to cut out
        if len(sas_interloper) == 0:
            final_src = sas_source_area
        else:
            final_src = sas_source_area + " &&! " + " &&! ".join(sas_interloper)

        return final_src

    @no_type_check  # Remove this when we move away from fitsio completely and the tab_line argument changes type
    def add_fit_data(
        self, model: str, tab_line: np.void, lums: dict, spec_storage_key: str, telescope: str, fit_conf: str
    ) -> None:
        """
        A method that stores fit results and global information for a set of spectra in a source object.
        Any variable parameters in the fit are stored in an internal dictionary structure, as are any luminosities
        calculated. Other parameters of interest are store in other internal attributes. This probably shouldn't
        ever be used by the user, just other parts of XGA, hence why I've asked for a spec_storage_key to be passed
        in rather than all the spectrum configuration options individually.

        This method should not need to be directly called by the user - only by other XGA functions.

        :param str model: The XSPEC definition of the model used to perform the fit. e.g. constant*tbabs*apec
        :param tab_line: The table line with the fit data.
        :param dict lums: The various luminosities measured during the fit.
        :param str spec_storage_key: The storage key of any spectrum that was used in this particular fit. The
            ObsID and instrument used don't matter, as the storage key will be the same and is based off of the
            settings when the spectra were generated.
        :param str telescope: The telescope for which the spectra that have been fit were generated.
        :param str fit_conf: In order to be able to store results for different fit configurations (e.g. different
            starting pars, abundance tables, all that), we need to have a key that identifies the configuration. We
            do not expect the user to be adding fit data, so this will be a key generated by the fit function.
        """
        # Just headers that will always be present in tab_line that are not fit parameters
        not_par = [
            "MODEL",
            "TOTAL_EXPOSURE",
            "TOTAL_COUNT_RATE",
            "TOTAL_COUNT_RATE_ERR",
            "NUM_UNLINKED_THAWED_VARS",
            "FIT_STATISTIC",
            "TEST_STATISTIC",
            "DOF",
        ]

        if telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")

        # Various global values of interest - setting up the dictionary storage structure
        self._total_exp[telescope][spec_storage_key] = float(tab_line["TOTAL_EXPOSURE"])
        self._total_count_rate.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._test_stat.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._fit_stat.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._dof.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._fit_results.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._luminosities.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})
        self._abs_luminosities.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, {})

        # Now we start actually storing things
        self._total_count_rate[telescope][spec_storage_key][model][fit_conf] = [
            float(tab_line["TOTAL_COUNT_RATE"]),
            float(tab_line["TOTAL_COUNT_RATE_ERR"]),
        ]
        self._test_stat[telescope][spec_storage_key][model][fit_conf] = float(tab_line["TEST_STATISTIC"])
        self._fit_stat[telescope][spec_storage_key][model][fit_conf] = float(tab_line["FIT_STATISTIC"])
        self._dof[telescope][spec_storage_key][model][fit_conf] = float(tab_line["DOF"])

        # The parameters available will obviously be dynamic, so have to find out what they are and then
        #  for each result find the +- errors
        par_headers = [n for n in tab_line.dtype.names if n not in not_par]
        mod_res = {}
        for par in par_headers:
            # The parameter name and the parameter index used by XSPEC are separated by |
            par_info = par.split("|")
            par_name = par_info[0]

            # The parameter index can also have an - or + after it if the entry in question is an uncertainty
            if par_info[1][-1] == "-":
                ident = par_info[1][:-1]
                pos = 1
            elif par_info[1][-1] == "+":
                ident = par_info[1][:-1]
                pos = 2
            else:
                ident = par_info[1]
                pos = 0

            # Sets up the dictionary structure for the results
            if par_name not in mod_res:
                mod_res[par_name] = {ident: [0, 0, 0]}
            elif ident not in mod_res[par_name]:
                mod_res[par_name][ident] = [0, 0, 0]

            mod_res[par_name][ident][pos] = float(tab_line[par])

        # Storing the fit results - we know the correct nested dictionary structure already exists
        #  because we set it up at the top of this method.
        self._fit_results[telescope][spec_storage_key][model][fit_conf] = mod_res

        # And now storing the luminosity results - same deal as _fit_results, we know the structure
        #  exists already. Also do the same for absorbed luminosities.
        self._luminosities[telescope][spec_storage_key][model][fit_conf] = lums
        # self._abs_luminosities[telescope][spec_storage_key][model][fit_conf] = abs_lums

    def add_fit_failure(self, model: str, spec_storage_key: str, telescope: str, fit_conf: str) -> None:
        """
        A method that keeps a record of when a model fit to a set of spectra, with particular spectrum generation
        and fit configuration, was not successful. It is helpful to keep track of these in order to avoid wasting
        compute time re-running previously failed fits.

        :param str model: The XSPEC definition of the model used to perform the fit. e.g. constant*tbabs*apec
        :param str spec_storage_key: The storage key of any spectrum that was used in this particular fit. The
            ObsID and instrument used don't matter, as the storage key will be the same and is based off of the
            settings when the spectra were generated.
        :param str telescope: The telescope for which the spectra that have been fit were generated.
        :param str fit_conf: In order to be able to store results for different fit configurations (e.g. different
            starting pars, abundance tables, all that), we need to have a key that identifies the configuration. We
            do not expect the user to be adding fit data, so this will be a key generated by the fit function.
        """
        if telescope not in self.telescopes:
            raise NotAssociatedError(f"The {telescope} telescope is not associated with {self.name}.")

        # Make sure that the _failed_fits attribute has the structure we want (top level keys spectrum storage
        #  identifiers, lower level keys model names, values lists of fit configurations
        self._failed_fits.setdefault(telescope, {}).setdefault(spec_storage_key, {}).setdefault(model, [])
        # Then we add the failed fit configuration to the storage structure
        self._failed_fits[telescope][spec_storage_key][model].append(fit_conf)

    # @overload signatures allow Mypy to narrow the return type of get_results to dict[str, np.ndarray | Quantity]
    #  when par is None, Quantity when par is specified with with_units=True, and np.ndarray when par is specified
    #  with with_units=False
    @overload
    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        par: None = None,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
        with_units: bool = False,
    ) -> dict[str, np.ndarray | Quantity]: ...

    @overload
    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        par: str = ...,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
        *,
        with_units: Literal[True],
    ) -> Quantity: ...

    @overload
    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None,
        inner_radius: str | Quantity,
        par: str,
        group_spec: bool,
        min_counts: int,
        min_sn: float | None,
        over_sample: float | None,
        stacked_spectra: bool,
        fit_conf: str | dict | None,
        with_units: Literal[True],
    ) -> Quantity: ...

    @overload
    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        par: str = ...,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
        with_units: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        par: str | None = None,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
        with_units: bool = False,
    ) -> dict | np.ndarray | Quantity: ...

    def get_results(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        par: str | None = None,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
        with_units: bool = False,
    ) -> dict | np.ndarray | Quantity:
        """
        Important method that will retrieve fit results from the source object. Either for a specific
        parameter of a given region-model combination or for all of them. If a specific parameter is requested,
        all matching values from the fit will be returned in an N row, 3 column numpy array (column 0 is the value,
        column 1 is err-, and column 2 is err+), or an equivalent Astropy Quantity if ``with_units=True``. If no
        parameter is specified, the return will be a dictionary of such numpy arrays (or Quantities), with the
        keys corresponding to parameter names.

        If no model name is supplied, but only one model was fit to the spectrum of interest, then that model
        will be automatically selected - this behavior also applies to the fit configuration (fit_conf) parameter; if
        a model was only fit with one fit configuration then that will be automatically selected.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r200' would be acceptable
            for a GalaxyCluster, or Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in
            region files), then any inner radius will be ignored.
        :param str telescope: The telescope for which to retrieve spectral fit results.
        :param str model: The name of the fitted model that you're requesting the results
            from (e.g. constant*tbabs*apec).
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r500' would be acceptable
            for a GalaxyCluster, or Quantity(300, 'kpc')). By default, this is zero arcseconds, resulting in a
            circular spectrum.
        :param str par: The name of the parameter you want a result for.
        :param bool group_spec: Whether the spectra fitted for the desired result were grouped.
        :param float min_counts: The minimum counts per channel, if the spectra that were fitted for the
            desired result were grouped by minimum counts.
        :param float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted for the
            desired result were grouped by minimum signal-to-noise.
        :param float over_sample: The level of oversampling applied on the spectra that were fitted.
        :param bool stacked_spectra: Specify whether to retrieve the result from a stacked spectrum or from
            simultaneously fitted spectra. By default this method will retrieve the result from
            the simultaneous fit.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the
            spectrum fitting function and values being the changed values (only values changed-from-default need
            be included) or a full string representation of the fit configuration that is being requested.
        :param bool with_units: Whether the returned parameter array(s) should be converted to Astropy Quantity
            objects with their corresponding XSPEC model parameter units attached. Default is False.
        :return: The requested result value, and uncertainties.
        :rtype: Union[dict, np.ndarray, Quantity]
        """
        # Have to check that the passed telescope is associated with this source
        if telescope not in self._fit_results:
            raise TelescopeNotAssociatedError(
                f"The telescope {telescope} is not associated with {self.name} (only "
                f"{self.telescopes}) so no fit results can be retrieved."
            )

        # First, I want to retrieve the spectra that were fitted to produce the result they're looking for,
        #  because then I can just grab the storage key from one of them
        if telescope in ["erosita", "erass"] and (len(self.obs_ids[telescope]) > 1):
            # For erosita with multiple observations, we need combined-obs spectra to avoid duplicated events
            # The inst parameter controls whether we want multi-instrument (stacked) or per-instrument
            if stacked_spectra:
                # Multi-obs + multi-inst combined (obs_id='combined', inst='combined')
                search_inst = "combined"
            else:
                # Multi-obs + individual insts (obs_id='combined', inst=<specific>)
                # Leaving inst=None returns all per-instrument combined-obs spectra
                search_inst = None

            specs = self.get_spectra(
                outer_radius,
                obs_id="combined",
                inst=search_inst,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
            )
        else:
            # Single observation (or non-eROSITA): use regular spectra
            # For multi-instrument stacking, inst='combined' retrieves Scenario 1 products
            # search_inst = 'combined' if stacked_spectra else None
            # This part of the if-else will be for missions with no implemented spectrum
            #  stacking method I think, so search_inst must be None.
            search_inst = None

            specs = self.get_spectra(
                outer_radius,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
                inst=search_inst,
            )

        # I just take the first spectrum in the list because the storage key will be the same for all of them
        if isinstance(specs, list):
            # This goes through the selected spectra and just finds the one with
            storage_key = specs[0].storage_key
        else:
            storage_key = specs.storage_key

        model, fit_conf = self._get_fit_checks(storage_key, telescope, model, par, fit_conf)

        par_units: dict[str, Unit] = {}
        if with_units:
            from ..xspec.fit.models import validate_and_parse_model

            # Parse the fitted model expression against model.dat to obtain the ordered parameter metadata and
            #  Astropy Unit objects for each component parameter
            _, flat_pars, _ = validate_and_parse_model(model, norm_scale=False)
            raw_name_units: dict[str, set[Unit]] = {}
            # Map each disambiguated parameter key (e.g. 'kT', 'kT_1') to its unit, and also collect the set of
            #  units associated with each raw undisambiguated parameter name (e.g. 'kT')
            for p in flat_pars:
                par_units[p["par_key"]] = p["unit"]
                raw_name_units.setdefault(p["par_name"], set()).add(p["unit"])
            # When a parameter name appears multiple times in a multi-component model (e.g. 'kT' in 'apec+apec'),
            #  XGA's result ingestion stores the values under their raw parameter name ('kT') keyed by XSPEC parameter
            #  index. As long as all occurrences of that raw parameter name share a single unambiguous physical unit,
            #  we also register that unit under the raw name so get_results(..., with_units=True) attaches it properly
            for raw_name, unit_set in raw_name_units.items():
                if len(unit_set) == 1:
                    par_units[raw_name] = next(iter(unit_set))

        # Read out into variable for readabilities sake
        fit_data = self._fit_results[telescope][storage_key][model][fit_conf]
        proc_data: dict[str, np.ndarray | Quantity] = {}  # Where the output will live
        for p_key in fit_data:
            # Used to shape the numpy array the data is transferred into
            num_entries = len(fit_data[p_key])
            # 'Empty' new array to write out the results into, done like this because results are stored
            #  in nested dictionaries with their XSPEC parameter number as an extra key
            new_data = np.zeros((num_entries, 3))

            # If a parameter is unlinked in a fit with multiple spectra (like normalisation for instance),
            #  there can be N entries for the same parameter, writing them out in order to a numpy array
            for incr, par_index in enumerate(fit_data[p_key]):
                new_data[incr, :] = fit_data[p_key][par_index]

            # Just makes the output a little nicer if there is only one entry. The result is annotated
            #  as a plain ndarray because it is either a 1D row (new_data[0]) or the whole 2D array
            if new_data.shape[0] == 1:
                out_arr: np.ndarray = new_data[0]
            else:
                out_arr = new_data

            if with_units:
                par_unit = par_units.get(p_key, Unit(""))
                proc_data[p_key] = Quantity(out_arr, par_unit)
            else:
                proc_data[p_key] = out_arr

        # If no specific parameter was requested, the user gets all of them
        if par is None:
            return proc_data
        else:
            return proc_data[par]

    def get_fit_statistic(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
    ) -> float:
        """
        Method that will retrieve fit statistic from the specified spectrum object. If no model name is supplied, but
        only one model has been fit to the spectrum of interest, then that model will be automatically selected - this
        behavior also applies to the fit configuration (fit_conf) parameter; if a model was only fit with one fit
        configuration then that will be automatically selected.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r200' would be acceptable
            for a GalaxyCluster, or Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in
            region files), then any inner radius will be ignored.
        :param str telescope: The telescope for which to retrieve spectral fit results.
        :param str model: The name of the fitted model that you're requesting the results
            from (e.g. constant*tbabs*apec).
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r500' would be acceptable
            for a GalaxyCluster, or Quantity(300, 'kpc')). By default this is zero arcseconds, resulting in a
            circular spectrum.
        :param bool group_spec: Whether the spectra that were fitted for the desired result were grouped.
        :param float min_counts: The minimum counts per channel, if the spectra that were fitted for the
            desired result were grouped by minimum counts.
        :param float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted for the
            desired result were grouped by minimum signal-to-noise.
        :param float over_sample: The level of oversampling applied on the spectra that were fitted.
        :param bool stacked_spectra: Specify whether to retrieve the result from a stacked spectrum or from
            simultaneously fitted spectra. By default this method will retrieve the result from
            the simultaneous fit.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the
            spectrum fitting function and values being the changed values (only values changed-from-default need
            be included) or a full string representation of the fit configuration that is being requested.
        :return: The requested fit statistic.
        :rtype: float
        """
        # Have to check that the passed telescope is associated with this source
        if telescope not in self._fit_results:
            raise TelescopeNotAssociatedError(
                f"The telescope {telescope} is not associated with {self.name} (only "
                f"{self.telescopes}) so no fit results can be retrieved."
            )

        # First, I want to retrieve the spectra that were fitted to produce the result they're looking for,
        #  because then I can just grab the storage key from one of them
        if telescope in ["erosita", "erass"] and (len(self.obs_ids[telescope]) > 1):
            # For erosita with multiple observations, we need combined-obs spectra to avoid duplicated events
            # The inst parameter controls whether we want multi-instrument (stacked) or per-instrument
            if stacked_spectra:
                # Multi-obs + multi-inst combined (obs_id='combined', inst='combined')
                search_inst = "combined"
            else:
                # Multi-obs + individual insts (obs_id='combined', inst=<specific>)
                # Leaving inst=None returns all per-instrument combined-obs spectra
                search_inst = None

            specs = self.get_spectra(
                outer_radius,
                obs_id="combined",
                inst=search_inst,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                telescope=telescope,
            )
        else:
            # Single observation (or non-eROSITA): use regular spectra
            # For multi-instrument stacking, inst='combined' retrieves Scenario 1 products
            # search_inst = 'combined' if stacked_spectra else None
            # This part of the if-else will be for missions with no implemented spectrum
            #  stacking method I think, so search_inst must be None.
            search_inst = None

            specs = self.get_spectra(
                outer_radius,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
                inst=search_inst,
            )

        # I just take the first spectrum in the list because the storage key will be the same for all of them
        if isinstance(specs, list):
            # This goes through the selected spectra and just finds the one with
            storage_key = specs[0].storage_key
        else:
            storage_key = specs.storage_key

        model, fit_conf = self._get_fit_checks(storage_key, telescope, model, None, fit_conf)

        return self._fit_stat[telescope][storage_key][model][fit_conf]  # type: ignore[no-any-return]

    def get_test_statistic(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
    ) -> float:
        """
        Method that will retrieve test statistic from the specified spectrum object. If no model name is supplied, but
        only one model has been fit to the spectrum of interest, then that model will be automatically selected - this
        behavior also applies to the fit configuration (fit_conf) parameter; if a model was only fit with one fit
        configuration then that will be automatically selected.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r200' would be acceptable
            for a GalaxyCluster, or Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in
            region files), then any inner radius will be ignored.
        :param str telescope: The telescope for which to retrieve spectral fit results.
        :param str model: The name of the fitted model that you're requesting the results
            from (e.g. constant*tbabs*apec).
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r500' would be acceptable
            for a GalaxyCluster, or Quantity(300, 'kpc')). By default this is zero arcseconds, resulting in a
            circular spectrum.
        :param bool group_spec: Whether the spectra that were fitted for the desired result were grouped.
        :param float min_counts: The minimum counts per channel, if the spectra that were fitted for the
            desired result were grouped by minimum counts.
        :param float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted for the
            desired result were grouped by minimum signal-to-noise.
        :param float over_sample: The level of oversampling applied on the spectra that were fitted.
        :param bool stacked_spectra: Specify whether to retrieve the result from a stacked spectrum or from
            simultaneously fitted spectra. By default this method will retrieve the result from
            the simultaneous fit.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the
            spectrum fitting function and values being the changed values (only values changed-from-default need
            be included) or a full string representation of the fit configuration that is being requested.
        :return: The requested fit statistic.
        :rtype: float
        """
        # Have to check that the passed telescope is associated with this source
        if telescope not in self._fit_results:
            raise TelescopeNotAssociatedError(
                f"The telescope {telescope} is not associated with {self.name} (only "
                f"{self.telescopes}) so no fit results can be retrieved."
            )

        # First, I want to retrieve the spectra that were fitted to produce the result they're looking for,
        #  because then I can just grab the storage key from one of them
        if telescope in ["erosita", "erass"] and (len(self.obs_ids[telescope]) > 1):
            # For erosita with multiple observations, we need combined-obs spectra to avoid duplicated events
            # The inst parameter controls whether we want multi-instrument (stacked) or per-instrument
            if stacked_spectra:
                # Multi-obs + multi-inst combined (obs_id='combined', inst='combined')
                search_inst = "combined"
            else:
                # Multi-obs + individual insts (obs_id='combined', inst=<specific>)
                # Leaving inst=None returns all per-instrument combined-obs spectra
                search_inst = None

            specs = self.get_spectra(
                outer_radius,
                obs_id="combined",
                inst=search_inst,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                telescope=telescope,
            )
        else:
            # Single observation (or non-eROSITA): use regular spectra
            # For multi-instrument stacking, inst='combined' retrieves Scenario 1 products
            # search_inst = 'combined' if stacked_spectra else None
            # This part of the if-else will be for missions with no implemented spectrum
            #  stacking method I think, so search_inst must be None.
            search_inst = None

            specs = self.get_spectra(
                outer_radius,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
                inst=search_inst,
            )

        # I just take the first spectrum in the list because the storage key will be the same for all of them
        if isinstance(specs, list):
            # This goes through the selected spectra and just finds the one with
            storage_key = specs[0].storage_key
        else:
            storage_key = specs.storage_key

        model, fit_conf = self._get_fit_checks(storage_key, telescope, model, None, fit_conf)
        return self._test_stat[telescope][storage_key][model][fit_conf]  # type: ignore[no-any-return]

    def get_fit_dof(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str | None = None,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
    ) -> int:
        """
        Method that will retrieve DOF from the specified spectrum object. If no model name is supplied, but
        only one model has been fit to the spectrum of interest, then that model will be automatically selected - this
        behavior also applies to the fit configuration (fit_conf) parameter; if a model was only fit with one fit
        configuration then that will be automatically selected.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r200' would be acceptable
            for a GalaxyCluster, or Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in
            region files), then any inner radius will be ignored.
        :param str telescope: The telescope for which to retrieve spectral fit results.
        :param str model: The name of the fitted model that you're requesting the results
            from (e.g. constant*tbabs*apec).
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r500' would be acceptable
            for a GalaxyCluster, or Quantity(300, 'kpc')). By default this is zero arcseconds, resulting in a
            circular spectrum.
        :param bool group_spec: Whether the spectra that were fitted for the desired result were grouped.
        :param float min_counts: The minimum counts per channel, if the spectra that were fitted for the
            desired result were grouped by minimum counts.
        :param float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted for the
            desired result were grouped by minimum signal-to-noise.
        :param float over_sample: The level of oversampling applied on the spectra that were fitted.
        :param bool stacked_spectra: Specify whether to retrieve the result from a stacked spectrum or from
            simultaneously fitted spectra. By default this method will retrieve the result from
            the simultaneous fit.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the
            spectrum fitting function and values being the changed values (only values changed-from-default need
            be included) or a full string representation of the fit configuration that is being requested.
        :return: The requested fit statistic.
        :rtype: float
        """
        # Have to check that the passed telescope is associated with this source
        if telescope not in self._fit_results:
            raise TelescopeNotAssociatedError(
                f"The telescope {telescope} is not associated with {self.name} (only "
                f"{self.telescopes}) so no fit results can be retrieved."
            )

        # First, I want to retrieve the spectra that were fitted to produce the result they're looking for,
        #  because then I can just grab the storage key from one of them
        if telescope in ["erosita", "erass"] and (len(self.obs_ids[telescope]) > 1):
            # For erosita with multiple observations, we need combined-obs spectra to avoid duplicated events
            # The inst parameter controls whether we want multi-instrument (stacked) or per-instrument
            if stacked_spectra:
                # Multi-obs + multi-inst combined (obs_id='combined', inst='combined')
                search_inst = "combined"
            else:
                # Multi-obs + individual insts (obs_id='combined', inst=<specific>)
                # Leaving inst=None returns all per-instrument combined-obs spectra
                search_inst = None

            specs = self.get_spectra(
                outer_radius,
                obs_id="combined",
                inst=search_inst,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                telescope=telescope,
            )
        else:
            # Single observation (or non-eROSITA): use regular spectra
            # For multi-instrument stacking, inst='combined' retrieves Scenario 1 products
            # search_inst = 'combined' if stacked_spectra else None
            # This part of the if-else will be for missions with no implemented spectrum
            #  stacking method I think, so search_inst must be None.
            search_inst = None

            specs = self.get_spectra(
                outer_radius,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
                inst=search_inst,
            )

        # I just take the first spectrum in the list because the storage key will be the same for all of them
        if isinstance(specs, list):
            # This goes through the selected spectra and just finds the one with
            storage_key = specs[0].storage_key
        else:
            storage_key = specs.storage_key

        model, fit_conf = self._get_fit_checks(storage_key, telescope, model, None, fit_conf)

        return self._dof[telescope][storage_key][model][fit_conf]  # type: ignore[no-any-return]

    # @overload signatures allow Mypy to distinguish between returning a dict[str, Quantity] of all energy-band
    #  luminosities (when lo_en or hi_en is None) and a single Quantity (when both lo_en and hi_en are supplied)
    @overload
    def get_luminosities(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str,
        inner_radius: str | Quantity = ...,
        lo_en: None = None,
        hi_en: Quantity | None = ...,
        group_spec: bool = ...,
        min_counts: int = ...,
        min_sn: float | None = ...,
        over_sample: float | None = ...,
        stacked_spectra: bool = ...,
        fit_conf: str | dict | None = ...,
    ) -> dict[str, Quantity]: ...

    @overload
    def get_luminosities(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str,
        inner_radius: str | Quantity = ...,
        lo_en: Quantity | None = ...,
        hi_en: None = None,
        group_spec: bool = ...,
        min_counts: int = ...,
        min_sn: float | None = ...,
        over_sample: float | None = ...,
        stacked_spectra: bool = ...,
        fit_conf: str | dict | None = ...,
    ) -> dict[str, Quantity]: ...

    @overload
    def get_luminosities(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str,
        inner_radius: str | Quantity = ...,
        lo_en: Quantity = ...,
        hi_en: Quantity = ...,
        group_spec: bool = ...,
        min_counts: int = ...,
        min_sn: float | None = ...,
        over_sample: float | None = ...,
        stacked_spectra: bool = ...,
        fit_conf: str | dict | None = ...,
    ) -> Quantity: ...

    def get_luminosities(
        self,
        outer_radius: str | Quantity,
        telescope: str,
        model: str,
        inner_radius: str | Quantity = Quantity(0, "arcsec"),
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        group_spec: bool = True,
        min_counts: int = 5,
        min_sn: float | None = None,
        over_sample: float | None = None,
        stacked_spectra: bool = False,
        fit_conf: str | dict | None = None,
    ) -> dict | Quantity:
        """
        Get method for luminosities calculated from model fits to spectra associated with this source.
        Either for given energy limits (that must have been specified when the fit was first performed), or
        for all luminosities associated with that model. Luminosities are returned as a 3 column numpy array;
        the 0th column is the value, the 1st column is the err-, and the 2nd is err+.

        If no model name is supplied, but only one model was fit to the spectrum of interest, then that model
        will be automatically selected - this behavior also applies to the fit configuration (fit_conf) parameter; if
        a model was only fit with one fit configuration then that will be automatically selected.

        :param str/Quantity outer_radius: The name or value of the outer radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r200' would be acceptable
            for a GalaxyCluster, or Quantity(1000, 'kpc')). If 'region' is chosen (to use the regions in
            region files), then any inner radius will be ignored.
        :param str telescope: The telescope for which to retrieve spectral fit luminosities.
        :param str model: The name of the fitted model that you're requesting the luminosities
            from (e.g. constant*tbabs*apec).
        :param str/Quantity inner_radius: The name or value of the inner radius that was used for the generation of
            the spectra which were fitted to produce the desired result (for instance 'r500' would be acceptable
            for a GalaxyCluster, or Quantity(300, 'kpc')). By default this is zero arcseconds, resulting in a
            circular spectrum.
        :param Quantity lo_en: The lower energy limit for the desired luminosity measurement.
        :param Quantity hi_en: The upper energy limit for the desired luminosity measurement.
        :param bool group_spec: Whether the spectra that were fitted for the desired result were grouped.
        :param float min_counts: The minimum counts per channel, if the spectra that were fitted for the
            desired result were grouped by minimum counts.
        :param float min_sn: The minimum signal-to-noise per channel, if the spectra that were fitted for the
            desired result were grouped by minimum signal-to-noise.
        :param float over_sample: The level of oversampling applied on the spectra that were fitted.
        :param bool stacked_spectra: Specify whether to retrieve the result from a stacked spectrum or from
            a simultaneously fitted spectra. By default this method will retrieve the result from
            the simultaneous fit.
        :param str/dict fit_conf: Either a dictionary with keys being the names of parameters passed to the
            spectrum fitting function and values being the changed values (only values changed-from-default need
            be included) or a full string representation of the fit configuration that is being requested.
        :return: The requested luminosity value, and uncertainties.
        :rtype: Union[dict, Quantity]
        """
        # First, check if the passed telescope is actually associated with this source
        if telescope not in self.telescopes:
            raise TelescopeNotAssociatedError(
                f"No {telescope} data is associated with {self.name}, only {self.telescopes}."
            )

        # Have to check that the passed telescope is associated with this source - the len_xspec_fits
        #  variable is used later on for further validity checks
        try:
            len(self._luminosities[telescope])
        except KeyError as err:
            raise TelescopeNotAssociatedError(
                f"The telescope {telescope} is not associated with {self.name} (only "
                f"{self.telescopes}) so no luminosities can be retrieved."
            ) from err

        # Correctly determine which spectra were used for the fit based on the telescope and stacking preference
        if telescope in ["erosita", "erass"] and (len(self.obs_ids[telescope]) > 1):
            # For eROSITA/eRASS with multiple observations, we check for combined-observation spectra
            if stacked_spectra:
                # Multi-obs + multi-inst combined
                search_inst = "combined"
            else:
                # Multi-obs + individual instruments
                search_inst = None

            specs = self.get_spectra(
                outer_radius,
                obs_id="combined",
                inst=search_inst,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
            )
        else:
            #
            search_inst = None

            specs = self.get_spectra(
                outer_radius,
                inner_radius=inner_radius,
                group_spec=group_spec,
                min_counts=min_counts,
                min_sn=min_sn,
                over_sample=over_sample,
                telescope=telescope,
                inst=search_inst,
            )

        # # First I want to retrieve the spectra that were fitted to produce the result they're looking for,
        # #  because then I can just grab the storage key from one of them
        # specs = self.get_spectra(outer_radius, None, None, inner_radius, group_spec, min_counts, min_sn, over_sample,
        #                          telescope=telescope)

        # I just take the first spectrum in the list because the storage key will be the same for all of them
        if isinstance(specs, list):
            storage_key = specs[0].storage_key
        else:
            storage_key = specs.storage_key

        model, fit_conf = self._get_fit_checks(storage_key, telescope, model, None, fit_conf)

        # Checking the input energy limits are valid, and assembles the key to look for lums in those energy
        #  bounds. If the limits are none then so is the energy key
        if lo_en is not None and hi_en is not None and lo_en > hi_en:
            raise ValueError("The low energy limit cannot be greater than the high energy limit")
        elif lo_en is not None and hi_en is not None:
            en_key = "bound_{l}-{u}".format(l=lo_en.to("keV").value, u=hi_en.to("keV").value)
        else:
            en_key = None

        # Checks the energy band actually exists
        # (the lo_en is not None and hi_en is not None check is redundant because they can't be None if en_key
        #  is not None, but the static type checker isn't clever enough to figure that out).
        if (
            en_key is not None
            and lo_en is not None
            and hi_en is not None
            and en_key not in self._luminosities[telescope][storage_key][model][fit_conf]
        ):
            av_bands = ", ".join(
                [en.split("_")[-1] + "keV" for en in self._luminosities[telescope][storage_key][model][fit_conf].keys()]
            )
            raise ParameterNotAssociatedError(
                "{l}-{u}keV was not an energy band for the fit with {m}; available energy bands are {b}".format(
                    l=lo_en.to("keV").value, u=hi_en.to("keV").value, m=model, b=av_bands
                )
            )

        # If no limits specified,the user gets all the luminosities, otherwise they get the one they asked for
        if en_key is None:
            parsed_lums = {}
            for lum_key in self._luminosities[telescope][storage_key][model][fit_conf]:
                lum_value = self._luminosities[telescope][storage_key][model][fit_conf][lum_key]
                parsed_lum = Quantity([lum.value for lum in lum_value], lum_value[0].unit)
                parsed_lums[lum_key] = parsed_lum
            return parsed_lums
        else:
            lum_value = self._luminosities[telescope][storage_key][model][fit_conf][en_key]
            parsed_lum = Quantity([lum.value for lum in lum_value], lum_value[0].unit)
            return parsed_lum

    def convert_radius(self, radius: Quantity, out_unit: Unit | str = "deg") -> Quantity:
        """
        A simple method to convert radii between different distance units, it automatically checks whether
        the requested conversion is possible, given available information. For instance it would fail if you
        requested a conversion from arcseconds to a proper distance if no redshift information were available.

        :param Quantity radius: The radius to convert to a new unit.
        :param Unit/str out_unit: The unit to convert the input radius to.
        :return: The converted radius
        :rtype: Quantity
        """
        # If a string representation was passed, we make it an astropy unit
        if isinstance(out_unit, str):
            out_unit = Unit(out_unit)

        if out_unit.is_equivalent("kpc") and self._redshift is None:
            raise UnitConversionError(f"You cannot convert to {out_unit.to_string()} without redshift information.")

        if radius.unit.is_equivalent("deg") and out_unit.is_equivalent("deg"):
            out_rad = radius.to(out_unit)
        elif radius.unit.is_equivalent("deg") and out_unit.is_equivalent("kpc"):
            out_rad = ang_to_rad(radius, self._redshift, self._cosmo).to(out_unit)  # type: ignore[arg-type]
        elif radius.unit.is_equivalent("kpc") and out_unit.is_equivalent("kpc"):
            out_rad = radius.to(out_unit)
        elif radius.unit.is_equivalent("kpc") and out_unit.is_equivalent("deg"):
            out_rad = rad_to_ang(radius, self._redshift, self._cosmo).to(out_unit)  # type: ignore[arg-type]
        else:
            raise UnitConversionError(f"Cannot understand {out_unit.to_string()} as a distance unit.")

        return out_rad

    def get_radius(self, rad_name: str, out_unit: Unit | str = "deg") -> Quantity:
        """
        Allows a radius associated with this source to be retrieved in specified distance units. Note
        that physical distance units such as kiloparsecs may only be used if the source has
        redshift information.

        :param str rad_name: The name of the desired radius, r200 for instance.
        :param Unit/str out_unit: An astropy unit, either a Unit instance or a string
            representation. Default is degrees.
        :return: The desired radius in the desired units.
        :rtype: Quantity
        """
        # In case somebody types in R500 rather than r500 for instance.
        rad_name = rad_name.lower()
        if rad_name not in self._radii:
            raise ValueError(f"There is no {rad_name} radius associated with this object.")

        out_rad = self.convert_radius(self._radii[rad_name], out_unit)

        return out_rad

    def disassociate_obs(self, to_remove: dict | str | list) -> None:
        """
        Method that uses the supplied dictionary to safely remove data from the source. This data will no longer
        be used in any analyses, and would typically be removed because it is of poor quality, or doesn't contribute
        enough to justify its presence.

        These are examples of the different formats that 'to_remove' can take:

        {'telescope1': {'obsid1': ['inst1', 'inst2', 'inst3'], 'obsid2': ['inst2', 'inst3']},
         'telescope2': {'obsidN': ['inst1', 'inst2', 'inst3'], 'obsidM': ['inst2', 'inst3']}}

        OR

        {'telescope1': ['obsid1', 'obsid2']}

        OR

        {'telescope1': 'obsid1'}

        OR

        ['telescope1', 'telescope2']

        OR

        'telescope1'

        :param dict/str/list to_remove: Either a dictionary of observations to remove, (in the style of
            the source.instruments dictionary with the top level keys being telescopes, the mid-level keys being
            ObsIDs, and the lower levels being instrument names), or a similar dictionary with telescope names as
            keys and values of a list/single ObsID, or a single/list of telescope name(s) to remove all data
            related to that telescope.
        """
        # Users can pass just a telescope string, but we then need to convert it to the form
        #  that the rest of the function requires. Using a separate variable name to make Mypy happy
        final_to_remove: dict[str, dict[str, list[str]]] = {}
        if isinstance(to_remove, str):
            # I check that this is a valid telescope - and here I just throw an error if not because it isn't like
            #  there are anymore to check that might be okay
            if to_remove in self.telescopes:
                final_to_remove = {to_remove: deepcopy(self.instruments[to_remove])}
            else:
                raise NotAssociatedError(f"{to_remove} is not a telescope associated with {self.name}.")
        # Here is where they have just passed a list of telescopes, and we need to fill in the blanks with
        #  the ObsIDs instruments currently loaded for those ObsIDs
        elif isinstance(to_remove, list):
            for tel in to_remove:
                if tel in self.telescopes:
                    final_to_remove[tel] = deepcopy(self.instruments[tel])
                else:
                    warn_text = f"{tel} is not a telescope associated with {self.name} and is being skipped."
                    if not self._samp_member:
                        warn(warn_text, stacklevel=2)
                    else:
                        self._supp_warn.append(warn_text)

        # In this instance the value is a dictionary, and I have created a disgusting nested set of if statements
        #  and for loops to ensure that the user hasn't passed anything daft
        elif isinstance(to_remove, dict):
            # Iterating through the top level keys (telescopes) and values (could be string ObsIDs, lists of string,
            #  ObsIDs, or dictionaries with ObsIDs as keys and single string instruments or lists of strings as values
            for tel, val in to_remove.items():
                # I've tried to be quite forgiving and just issue warnings rather than errors if something incorrect
                #  has been passed - in this case the current top level key isn't actually a valid telescope for this
                #  source
                if tel not in self.telescopes:
                    warn_text = f"{tel} is not a telescope associated with {self.name} and is being skipped."
                    if not self._samp_member:
                        warn(warn_text, stacklevel=2)
                    else:
                        self._supp_warn.append(warn_text)
                    continue

                # If we get here we set up the to_remove dictionary that will be constructed
                final_to_remove[tel] = {}

                # If the current value is a string then we infer that it's just an ObsID, so we check it is valid
                #  and add the instruments that are associated with it to our final_to_remove dict
                if isinstance(val, str):
                    if val not in self.obs_ids[tel]:
                        warn_text = (
                            f"{val} is not an ObsID associated with {tel} for {self.name}, and is being skipped."
                        )
                        if not self._samp_member:
                            warn(warn_text, stacklevel=2)
                        else:
                            self._supp_warn.append(warn_text)
                        continue

                    final_to_remove[tel][val] = deepcopy(self.instruments[tel][val])

                # This should only be a list of ObsIDs at this level, so we assume it is and check them against the
                #  loaded ObsIDs, giving a warning if they are not valid
                elif isinstance(val, (list, np.ndarray)):
                    for v_oi in val:
                        if v_oi not in self.obs_ids[tel]:
                            warn_text = (
                                f"{v_oi} is not an ObsID associated with {tel} for {self.name}, and is being skipped."
                            )
                            if not self._samp_member:
                                warn(warn_text, stacklevel=2)
                            else:
                                self._supp_warn.append(warn_text)
                            continue

                        # At this point we add all the instruments associated with the current ObsID to the removal
                        #  dictionary
                        final_to_remove[tel][v_oi] = deepcopy(self.instruments[tel][v_oi])

                # If we note that the value is a dictionary, the only thing it should be is a dictionary with ObsIDs
                #  as keys and single instruments, or a list of instruments, as a value
                elif isinstance(val, dict):
                    # So we iterate through the dictionary
                    for v_oi, insts in val.items():
                        # Check that the key is an ObsID, skipping if not
                        if v_oi not in self.obs_ids[tel]:
                            warn_text = (
                                f"{v_oi} is not an ObsID associated with {tel} for {self.name}, and is being skipped."
                            )
                            if not self._samp_member:
                                warn(warn_text, stacklevel=2)
                            else:
                                self._supp_warn.append(warn_text)

                        # Then if the value is a string it should be a single instrument, we check it is valid for
                        #  the current ObsID
                        if isinstance(insts, str):
                            if insts.lower() not in self.instruments[tel][v_oi]:
                                warn_text = (
                                    f"{insts.lower()} is not an instrument associated with {tel}-{v_oi} for "
                                    f"{self.name}, and is being skipped."
                                )
                                if not self._samp_member:
                                    warn(warn_text, stacklevel=2)
                                else:
                                    self._supp_warn.append(warn_text)
                                continue

                            # If it is then it is added to the removal dictionary
                            final_to_remove[tel][v_oi] = [insts.lower()]

                        # This should only be a list of instruments, so we check them and add them to the removal
                        #  dictionary if they are valid
                        elif isinstance(insts, (list, np.ndarray)):
                            final_inst_list = []
                            for inst in insts:
                                if inst.lower() not in self.instruments[tel][v_oi] and inst != "combined":
                                    warn_text = (
                                        f"{inst.lower()} is not an instrument associated with {tel}-{v_oi} "
                                        f"for {self.name}, and is being skipped."
                                    )
                                    if not self._samp_member:
                                        warn(warn_text, stacklevel=2)
                                    else:
                                        self._supp_warn.append(warn_text)
                                    continue

                                final_inst_list.append(inst.lower())
                            # Check to make sure our list of instruments actually has something in it
                            if len(final_inst_list) != 0:
                                final_to_remove[tel][v_oi] = final_inst_list

            # Keep a clean copy of the constructed dictionary
            final_to_remove = deepcopy(final_to_remove)

        # Sets the attribute that tells us whether any data has been removed
        if not self._disassociated:
            self._disassociated = True

        # We want to store knowledge of what data has been removed, if there hasn't been anything taken away yet
        #  then we can just set it equal to the final_to_remove dictionary
        if len(self._disassociated_obs) == 0:
            self._disassociated_obs = final_to_remove
        # Otherwise we have to add the data to the existing dictionary structure
        else:
            for tel in final_to_remove:
                # In this case we can just set the entry for that telescope to the current contents of final_to_remove
                #  for the current telescope
                if tel not in self._disassociated_obs:
                    self._disassociated_obs[tel] = final_to_remove[tel]
                # Otherwise we have to be a little more careful as you can't just add dictionaries together
                else:
                    # Cycling through the ObsIDs for the current telescope
                    for o in final_to_remove[tel]:
                        # If this ObsID isn't in the disassociated dictionary yet, we can just set that entry to
                        #  the final_to_remove entry
                        if o not in self._disassociated_obs[tel]:
                            self._disassociated_obs[tel] = final_to_remove[tel][o]
                        # However if there is an entry for this ObsID we need to add the lists together
                        else:
                            self._disassociated_obs[tel][o] += final_to_remove[tel][o]

        for tel in final_to_remove:
            # If we're disassociating certain observations, odds on the combined products are no longer valid
            if "combined" in self._products[tel]:
                del self._products[tel]["combined"]
                self._products[tel]["combined"] = {}
                if "combined" in self._interloper_masks[tel]:
                    del self._interloper_masks[tel]["combined"]
                    self._interloper_masks[tel]["combined"] = {}
                self._fit_results[tel] = {}
                self._test_stat[tel] = {}
                self._fit_stat[tel] = {}
                self._dof[tel] = {}
                self._total_count_rate[tel] = {}
                self._total_exp[tel] = {}
                self._luminosities[tel] = {}
                self._failed_fits[tel] = {}

            # This will be set to True if a whole ObsID of this telescope is removed, not just some instruments
            #  associated with an ObsID - later on in this method that will trigger the reset of interloper regions
            #  (which are based on all ObsID's regions for a particular telescope), and the reset of the interloper
            #  masks based on those regions
            whole_obsid_dis = False
            for o in final_to_remove[tel]:
                for i in final_to_remove[tel][o]:
                    # Because of irritating missions like eROSITA where the event lists are distributed pre-combined
                    #  I have this flag which identifies those missions, we can't necessarily delete
                    #  instrument-specific products, though they MIGHT be there
                    if not COMBINED_INSTS[tel] and i in self._products[tel][o]:
                        del self._products[tel][o][i]
                        del self._obs[tel][o][self._obs[tel][o].index(i)]
                    # This is a little out of place, as the top level is iterating through instruments and so am I,
                    #  but in theory the only 'i' for a 'combined inst' mission should be 'combined' - I am just
                    #  removing the knowledge of all individual instruments here.
                    elif COMBINED_INSTS[tel]:
                        self._obs[tel][o] = []

                if len(self._obs[tel][o]) == 0:
                    # We now set the variable that describes whether a whole ObsID has been removed to True
                    whole_obsid_dis = True

                    del self._products[tel][o]
                    del self._detected[tel][o]
                    del self._initial_regions[tel][o]
                    del self._initial_region_matches[tel][o]
                    del self._regions[tel][o]
                    del self._other_regions[tel][o]
                    del self._alt_match_regions[tel][o]
                    # These are made on demand, so need to check if its actually present first
                    if o in self._interloper_masks[tel]:
                        del self._interloper_masks[tel][o]
                    if self._peaks is not None and tel in self._peaks:
                        del self._peaks[tel][o]

                    if o in self._obs[tel]:
                        del self._obs[tel][o]

                    if o in self._obs_sep[tel]:
                        del self._obs_sep[tel][o]

                if len(self._obs[tel]) == 0:
                    del self._products[tel]
                    del self._detected[tel]
                    del self._initial_regions[tel]
                    del self._initial_region_matches[tel]
                    del self._regions[tel]
                    del self._other_regions[tel]
                    del self._alt_match_regions[tel]
                    # These are made on demand, so need to check if its actually present first
                    if tel in self._interloper_masks:
                        del self._interloper_masks[tel]
                    if self._peaks is not None and tel in self._peaks:
                        del self._peaks[tel]

                    del self._obs[tel]
                    if tel in self._obs_sep:
                        del self._obs_sep[tel]

                    warn_text = f"All {tel} observations have been disassociated from {self.name}."
                    if not self._samp_member:
                        warn(warn_text, stacklevel=2)
                    else:
                        self._supp_warn.append(warn_text)

            if whole_obsid_dis and tel in self._other_regions:
                # We have to wipe the interloper masks that already exist, as they would have been created with
                #  other ObsID's regions
                self._interloper_masks[tel] = {o: {} for o in self.obs_ids[tel] + ["combined"]}
            elif whole_obsid_dis and tel not in self._other_regions:
                if tel in self._interloper_masks:
                    del self._interloper_masks[tel]

        if len(self._obs) == 0:
            raise NoValidObservationsError(f"No observations remain associated with {self.name} after cleaning")

        # We attempt to load in matching XGA products if that was the behaviour set by load_products on init
        if self._load_products:
            self._existing_xga_products(self._load_fits, self._load_spectra, self._load_profiles)

    def obs_check(self, reg_type: str, threshold_fraction: float = 0.5) -> dict:
        """
        This method uses exposure maps and region masks to determine which telescope/ObsID/instrument combinations
        are not contributing to the analysis. It calculates the area intersection of the mask and exposure
        maps, and if (for a given Telescope-ObsID-Instrument) the ratio of that area to the full area of the region
        calculated is less than the threshold fraction, that telescope-ObsID-instrument will be included in the
        returned rejection dictionary.

        :param str reg_type: The region type for which to calculate the area intersection.
        :param float threshold_fraction: Intersection area/ full region area ratios below this value will mean an
            ObsID-Instrument is rejected.
        :return: A dictionary of telescope keys on the top level, then ObsID keys a level down, with a list of
            instruments as the values, that should be rejected according to the criteria supplied to this method.
        :rtype: Dict
        """
        area: dict[str, dict[str, dict]] = {t: {o: {} for o in self.obs_ids[t]} for t in self.obs_ids}
        full_area: dict[str, dict] = {t: {} for t in self.obs_ids}

        reject_dict = {}

        # TODO This will need a redo once the functions to generate exposure maps are implemented for other telescopes
        # TODO Also just double check I've implemented this right
        for tel in self.telescopes:
            if tel not in ["xmm", "erosita", "erass", "chandra"]:
                warn(
                    "The features required for observation checking are not implemented for telescopes "
                    "other than XMM and eROSITA - though it is a priority.",
                    stacklevel=2,
                )
                continue
            else:
                # We step through the telescopes we've incorporated so far - calling their exposure map
                #  generating functions. This ensures that relevant exposure maps exist for the
                #  'how much of region is on detector' checking we'll do after.
                # The particular exposure maps generated will vary depending on the telescope;
                #  - For XMM we make and use individual exposure maps generated for each instrument of each observation.
                #  - eROSITA has combined instrument, individual obs, exposure maps generated and used (as the
                #    the TMs are well co-aligned, and it saves a lot of time).
                if tel == "xmm":
                    # Combined
                    from xga.generate.sas import eexpmap

                    eexpmap(self, self._peak_lo_en, self._peak_hi_en)
                elif tel == "erosita" or tel == "erass":
                    from xga.generate.esass import expmap

                    expmap(self, self._peak_lo_en, self._peak_hi_en)
                elif tel == "chandra":
                    from xga.generate.ciao import chandra_image_expmap

                    chandra_image_expmap(self, self._peak_lo_en, self._peak_hi_en)

                for o in self.obs_ids[tel]:
                    # For some telescopes, eROSITA for instance, we want to judge the coverage using
                    #  the individual ObsID, combined instrument, exposure maps. For eROSITA this
                    #  is because the TMs are well co-aligned, and it saves a great deal of time as
                    #  we don't have to read in one exposure map per TM.
                    if tel not in ["erass", "erosita"]:
                        # Exposure maps of the peak finding energy range for this ObsID
                        exp_maps = self.get_expmaps(o, lo_en=self._peak_lo_en, hi_en=self._peak_hi_en, telescope=tel)
                    else:
                        exp_maps = self.get_expmaps(o, "combined", self._peak_lo_en, self._peak_hi_en, tel)

                    # Just making sure that the exp_maps variable can be iterated over
                    if not isinstance(exp_maps, list):
                        exp_maps = [exp_maps]
                    m = self.get_source_mask(reg_type, tel, o, central_coord=self._default_coord)[0]
                    full_area[tel][o] = m.sum()

                    for ex in exp_maps:
                        # Grabs exposure map data, then alters it so anything that isn't zero is a one. We
                        #  use the int8 datatype because we're about to convert the array to zeroes
                        #  and ones and saving as much memory as possible is important for eROSITA
                        ex_data = ex.data.copy()
                        ex_data[ex_data > 0] = 1
                        # Probably won't really make a difference as we're deleting this array soon, but still
                        #  trying to save memory!
                        ex_data = ex_data.astype("int8")
                        # We do this because it then becomes very easy to calculate the intersection area of the mask
                        #  with the XMM chips. Just mask the modified expmap, then sum.
                        area[tel][o][ex.instrument] = (ex_data * m).sum()

                        # Desperately trying to make sure I don't get memory allocation errors, particularly with
                        #  eROSITA with their memory-hogging images/exposure maps
                        del ex_data
                        # Trying to make sure it is gone from memory
                        # gc.collect()
                        ex.unload(unload_data=True, unload_header=False)

                if max(list(full_area[tel].values())) == 0:
                    # Everything has to be rejected in this case
                    reject_dict[tel] = deepcopy(self.instruments[tel])
                else:
                    for o in area[tel]:
                        for i in area[tel][o]:
                            if full_area[tel][o] != 0:
                                frac = area[tel][o][i] / full_area[tel][o]
                            else:
                                frac = 0

                            if frac <= threshold_fraction and tel not in reject_dict:
                                reject_dict[tel] = {o: [i]}
                            elif frac <= threshold_fraction and o not in reject_dict[tel]:
                                reject_dict[tel][o] = [i]
                            elif frac <= threshold_fraction and o in reject_dict[tel]:
                                reject_dict[tel][o].append(i)

        return reject_dict

    def snr_ranking(
        self,
        outer_radius: Quantity | str,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        allow_negative: bool = False,
        telescope: str | list[str] | None = None,
        stacked_inst: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        This method generates a list of ObsID-Instrument pairs, ordered by the signal-to-noise measured for the
        given region, with element zero being the lowest SNR, and element N being the highest.

        :param Quantity/str outer_radius: The radius that SNR should be calculated within, this can either be a
            named radius such as r500, or an astropy Quantity.
        :param Quantity lo_en: The lower energy bound of the ratemap to use to calculate the SNR. Default is None,
            in which case the lower energy bound for peak finding will be used (default is 0.5keV).
        :param Quantity hi_en: The upper energy bound of the ratemap to use to calculate the SNR. Default is None,
            in which case the upper energy bound for peak finding will be used (default is 2.0keV).
        :param bool allow_negative: Should pixels in the background subtracted count map be allowed to go below
            zero, which results in a lower signal-to-noise (and can result in a negative signal-to-noise).
        :param str/List[str] telescope: The telescopes to calculate signal-to-noise rankings for. Default is
            None, meaning all associated telescopes will be used.
        :param bool stacked_inst: If True, then SNR-ranking will be performed at an ObsID level, using stacked
            instrument data for each ObsID (if available). Default is False.
        :return: Two dictionaries; the first contains ObsID-instrument information (as an Nx2 array) sorted by
            ascending signal-to-noise, the second contains the signal-to-noise values. The top level keys of the
            dictionaries are telescopes names.
        :rtype: Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]
        """
        # The user may have specified the telescope(s), or they may have left it as None. If None then we use all
        #  telescopes associated with this source
        if telescope is None:
            telescope = self.telescopes
        # Catches the possibility of a single string name being passed and turns into a list with one element, as
        #  we wish to be able to iterate through it
        elif isinstance(telescope, str):
            telescope = [telescope]

        # Checking if the user passed any energy limits of their own - the get_snr method we call would actually
        #  have done this itself, but it is nice to have the actual values in here for an informative error
        #  message
        if lo_en is None:
            lo_en = self._peak_lo_en
        if hi_en is None:
            hi_en = self._peak_hi_en

        obs_inst_dict = {}
        snrs_dict = {}
        for tel in telescope:
            try:
                # Set up some lists for the ObsID-Instrument combos and their SNRs respectively
                obs_inst = []
                snrs = []
                # We loop through the ObsIDs associated with this source and the instruments associated
                #  with those ObsIDs
                for obs_id in self.instruments[tel]:
                    # If the stacked instrument argument is NOT true, then this is every instrument available for
                    #  the current ObsID. Otherwise, it's just 'combined' (i.e. the stack of all instruments
                    #  for the current ObsID)
                    rel_insts = self.instruments[tel][obs_id] if not stacked_inst else ["combined"]
                    for inst in rel_insts:
                        # Use our handy get_snr method to calculate the SNRs we want, then add that and the
                        #  ObsID-inst combo into their respective lists
                        snrs.append(
                            self.get_snr(
                                outer_radius,
                                telescope=tel,
                                central_coord=self.default_coord,
                                lo_en=lo_en,
                                hi_en=hi_en,
                                obs_id=obs_id,
                                inst=inst,
                                allow_negative=allow_negative,
                            )
                        )
                        obs_inst.append([obs_id, inst])

                # Make our storage lists into arrays, easier to work with that way. The arrays are kept in
                #  separate variables so the list types inferred from the append loops above are not
                #  overwritten, which would leave the re-ordering below indexing a list with an array
                obs_inst_arr = np.array(obs_inst)
                snrs_arr = np.array(snrs)

                # We want to order the output by SNR, with the lowest being first and the highest being last, so we
                #  use a numpy function to output the index order needed to re-order our two arrays
                reorder_snrs = np.argsort(snrs_arr)
                # Then we use that to re-order them
                snrs_arr = snrs_arr[reorder_snrs]
                obs_inst_arr = obs_inst_arr[reorder_snrs]

                obs_inst_dict[tel] = obs_inst_arr
                snrs_dict[tel] = snrs_arr
            except NoProductAvailableError:
                if not stacked_inst:
                    warn(
                        f"Individual ObsID-Instrument {tel} ratemaps have not been generated for {self.name}",
                        stacklevel=2,
                    )
                else:
                    warn(
                        f"Stacked-instrument whole ObsID {tel} ratemaps have not been generated for {self.name}",
                        stacklevel=2,
                    )

        # And return our ordered dictionaries
        return obs_inst_dict, snrs_dict  # type: ignore[return-value]

    def count_ranking(
        self,
        outer_radius: Quantity | str,
        lo_en: Quantity | None = None,
        hi_en: Quantity | None = None,
        telescope: str | list[str] | None = None,
        stacked_inst: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        This method generates a list of ObsID-Instrument pairs, ordered by the counts measured for the
        given region, with element zero being the lowest counts, and element N being the highest. The standard
        behaviour is to do this for all telescopes associated with this source.

        :param Quantity/str outer_radius: The radius that counts should be calculated within, this can either be a
            named radius such as r500, or an astropy Quantity.
        :param Quantity lo_en: The lower energy bound of the ratemap to use to calculate the counts. Default is None,
            in which case the lower energy bound for peak finding will be used (default is 0.5keV).
        :param Quantity hi_en: The upper energy bound of the ratemap to use to calculate the counts. Default is None,
            in which case the upper energy bound for peak finding will be used (default is 2.0keV).
        :param str/List[str] telescope: The telescopes to calculate count rankings for. Default is
            None, meaning all associated telescopes will be used.
        :param bool stacked_inst: If True, then count-ranking will be performed at an ObsID level, using stacked
            instrument data for each ObsID (if available). Default is False.
        :return: Two dictionaries; the first contains ObsID-instrument information (as an Nx2 array) sorted by
            ascending count, the second contains the count values. The top level keys of the
            dictionaries are telescopes names.
        :rtype: Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]
        """
        # The user may have specified the telescope(s), or they may have left it as None. If None then we use all
        #  telescopes associated with this source
        if telescope is None:
            telescope = self.telescopes
        elif isinstance(telescope, str):
            telescope = [telescope]

        # These dictionaries will have telescope name as top level keys, and will store the calculated counts
        #  and the ObsID-inst combos
        obs_inst_dict = {}
        cnts_dict = {}
        for tel in telescope:
            try:
                # Set up some lists for the ObsID-Instrument combos and their SNRs respectively
                obs_inst = []
                cnts = []
                # We loop through the ObsIDs associated with this source and the instruments
                #  associated with those ObsIDs
                for obs_id in self.instruments[tel]:
                    # If the stacked instrument argument is NOT true, then this is every instrument available for
                    #  the current ObsID. Otherwise, it's just 'combined' (i.e. the stack of all instruments
                    #  for the current ObsID)
                    rel_insts = self.instruments[tel][obs_id] if not stacked_inst else ["combined"]
                    # Iterating through the instruments
                    for inst in rel_insts:
                        # Use a built-in source method to calculate the relevant counts, then add that and the
                        #  ObsID-inst combo into their respective lists
                        cnts.append(self.get_counts(outer_radius, tel, self.default_coord, lo_en, hi_en, obs_id, inst))
                        obs_inst.append([obs_id, inst])

                # Make our storage lists into arrays, easier to work with that way. The ObsID-instrument
                #  array is kept in a separate variable so the list type inferred above is not overwritten
                #  by the array conversion, which would leave the re-ordering below indexing a list
                obs_inst_arr = np.array(obs_inst)
                cnts = Quantity(cnts)  # type: ignore[assignment]

                # We want to order the output by counts, with the lowest being first and the highest being last, so we
                #  use a numpy function to output the index order needed to re-order our two arrays
                reorder_cnts = np.argsort(cnts)
                # Then we use that to re-order them
                cnts = cnts[reorder_cnts]
                obs_inst_arr = obs_inst_arr[reorder_cnts]

                obs_inst_dict[tel] = obs_inst_arr
                cnts_dict[tel] = cnts
            except NoProductAvailableError:
                if not stacked_inst:
                    warn(
                        f"Individual ObsID-Instrument {tel} ratemaps have not been generated for {self.name}",
                        stacklevel=2,
                    )
                else:
                    warn(
                        f"Stacked-instrument whole ObsID {tel} ratemaps have not been generated for {self.name}",
                        stacklevel=2,
                    )

        # And return our ordered dictionaries
        return obs_inst_dict, cnts_dict  # type: ignore[return-value]

    def offset(self, off_unit: Unit | str = "arcmin") -> Quantity:
        """
        This method calculates the Haversine separation between the user supplied ra_dec coordinates, and the peak
        coordinates in the requested off_unit. If there is no peak attribute and error will be thrown, and if no
        peak has been calculated then the result will be 0.

        :param Unit/str off_unit: The unit that the offset should be in.
        :return: The offset between ra_dec and peak, in the requested unit.
        :rtype: Quantity
        """
        # Check that the source has a peak attribute to fetch, otherwise throw error
        if not hasattr(self, "peak"):
            raise AttributeError("This source does not have a peak attribute, and so an offset cannot be calculated.")

        # Calculate the Haversine distance between ra_dec and peak
        hav_sep = 2 * np.arcsin(
            np.sqrt(
                (np.sin((self.peak[1] - self.ra_dec[1]) / 2) ** 2)
                + np.cos(self.ra_dec[1]) * np.cos(self.peak[1]) * np.sin((self.peak[0] - self.ra_dec[0]) / 2) ** 2
            )
        )

        # Convert the separation to the requested unit - this will throw an error if the unit is stupid
        conv_sep = self.convert_radius(hav_sep, off_unit)

        # Return the converted separation
        return conv_sep

    def info(self) -> None:
        """This prints a summary of important information related to the source object."""
        print("\n-----------------------------------------------------")
        print(f"Source Name - {self._name}")
        print(f"User Coordinates - ({self._ra_dec[0]}, {self._ra_dec[1]}) degrees")
        if self._use_peak is not None and self._use_peak:
            print(f"X-ray Peak - ({self.peak.value[0]}, {self.peak.value[1]}) degrees")
        print(f"nH - {self.nH}")
        if self._redshift is not None:
            print(f"Redshift - {round(self._redshift, 3)}")

        if self._regions is not None and "custom" in self._radii and hasattr(self, "_custom_region_radius"):
            if self._redshift is not None:
                region_radius = ang_to_rad(self._custom_region_radius, self._redshift, cosmo=self._cosmo)
            else:
                region_radius = self._custom_region_radius.to("deg")
            print(f"Custom Region Radius - {region_radius.round(2)}")
        elif self._regions is not None and "point" in self._radii:
            if self._redshift is not None:
                region_radius = ang_to_rad(self._radii["point"], self._redshift, cosmo=self._cosmo)
            else:
                region_radius = self._radii["point"].to("deg")
            print(f"Point Region Radius - {region_radius.round(2)}")

        if self._r200 is not None:
            print(f"R200 - {self._r200.round(2)}")
        if self._r500 is not None:
            print(f"R500 - {self._r500.round(2)}")
        if self._r2500 is not None:
            print(f"R2500 - {self._r2500.round(2)}")

        # There's probably a neater way of doing the observables - maybe a formatting function?
        if (
            self._richness is not None
            and self._richness_err is not None
            and not isinstance(self._richness_err, (list, tuple, ndarray))
        ):
            print(f"Richness - {round(self._richness, 2)}±{round(self._richness_err, 2)}")
        elif (
            self._richness is not None
            and self._richness_err is not None
            and isinstance(self._richness_err, (list, tuple, ndarray))
        ):
            print(
                f"Richness - {round(self._richness, 2)} -{round(self._richness_err[0], 2)}"
                f"+{round(self._richness_err[1], 2)}"
            )
        elif self._richness is not None and self._richness_err is None:
            print(f"Richness - {round(self._richness, 2)}")

        if (
            self._wl_mass is not None
            and self._wl_mass_err is not None
            and not isinstance(self._wl_mass_err, (list, tuple, ndarray))
        ):
            print(f"Weak Lensing Mass - {self._wl_mass}±{self._richness_err}")
        elif (
            self._wl_mass is not None
            and self._wl_mass_err is not None
            and isinstance(self._wl_mass_err, (list, tuple, ndarray))
        ):
            print(f"Weak Lensing Mass - {self._wl_mass} -{self._wl_mass_err[0]}+{self._wl_mass_err[1]}")
        elif self._wl_mass is not None and self._wl_mass_err is None:
            print(f"Weak Lensing Mass - {self._wl_mass}")

        for tel in self.telescopes:
            pr_tel = PRETTY_TELESCOPE_NAMES[tel]
            print("")
            print("-- " + pr_tel + " --")
            print(f"ObsIDs - {len(self.obs_ids[tel])}")
            for inst in ALLOWED_INST[tel]:
                print(f"{inst.upper()} Observations - {self.num_inst_obs[tel][inst]}")
            # TODO resolve how to supply the separation information now that it isn't as simple as on vs off axis
            print(
                "With initial detection - {}".format(
                    sum(
                        [
                            1
                            for o in self._initial_region_matches[tel]
                            if self._initial_region_matches[tel][o].sum() == 1
                        ]
                    )
                )
            )
            # If a combined exposure map exists, we'll use it to give the user an idea of the total exposure. If there
            #  is only a single observation-instrument combo associated then we will use that, or if the telescope
            #  is a 'combined instruments' telescope (i.e. the data are shipped combined) and there is only one ObsID
            #  then we will use that exposure map (if it exists)
            if len([o + inst for o in self.instruments[tel] for inst in self.instruments[tel][o]]) == 1 or (
                COMBINED_INSTS[tel] and len(self._obs[tel]) == 1
            ):
                # In this case there is only one Obs-ID instrument combo for this telescope, and it isn't one of those
                #  tricksy telescopes that ship data from multiple instrument combined (looking at you eROSITA
                #  calibration data
                try:
                    # It is possible this will return a list, but they should just be different energies, so we'll use
                    #  the first one if there are multiple
                    ex = self.get_expmaps(telescope=tel)
                    if isinstance(ex, list):
                        ex = ex[0]
                    print("Total exposure - {}".format(ex.get_exp(self.ra_dec).to("ks").round(2)))
                except NoProductAvailableError:
                    pass

                try:
                    if not COMBINED_INSTS[tel]:
                        im = self.get_images(
                            self.obs_ids[tel][0],
                            self.instruments[tel][self.obs_ids[tel][0]][0],
                            telescope=tel,
                            lo_en=self.peak_lo_en,
                            hi_en=self.peak_hi_en,
                        )
                    else:
                        im = self.get_images(
                            self.obs_ids[tel][0], telescope=tel, lo_en=self.peak_lo_en, hi_en=self.peak_hi_en
                        )

                    # This is to appease the Mypy static type checker
                    if not isinstance(im, Image):
                        raise TypeError("Expected a single Image instance returned.")

                    if "point" in self._radii:
                        print(
                            "Point {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr(
                                    "point", tel, self._default_coord, obs_id=im.obs_id, inst=im.instrument
                                ).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(),
                            )
                        )
                    if "custom" in self._radii:
                        print(
                            "Custom {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr(
                                    "custom", tel, self._default_coord, obs_id=im.obs_id, inst=im.instrument
                                ).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(),
                            )
                        )
                    if "r2500" in self._radii:
                        print(
                            "R2500 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr(
                                    "r2500", tel, self._default_coord, obs_id=im.obs_id, inst=im.instrument
                                ).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(),
                            )
                        )
                    if "r500" in self._radii:
                        print(
                            "R500 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr(
                                    "r500", tel, self._default_coord, obs_id=im.obs_id, inst=im.instrument
                                ).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(),
                            )
                        )

                    if "r200" in self._radii:
                        print(
                            "R500 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr(
                                    "r200", tel, self._default_coord, obs_id=im.obs_id, inst=im.instrument
                                ).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(),
                            )
                        )
                except NoProductAvailableError:
                    pass

            else:
                try:
                    ex = self.get_combined_expmaps(telescope=tel)
                    if isinstance(ex, list):
                        ex = ex[0]
                    print("Total exposure - {}".format(ex.get_exp(self.ra_dec).to("ks").round(2)))
                except NoProductAvailableError:
                    pass

                try:
                    if "point" in self._radii:
                        print(
                            "Point {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr("point", tel, self._default_coord).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(2),
                            )
                        )
                    if "custom" in self._radii:
                        print(
                            "Custom {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr("custom", tel, self._default_coord).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(2),
                            )
                        )

                    if "r2500" in self._radii:
                        print(
                            "R2500 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr("r2500", tel, self._default_coord).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(2),
                            )
                        )

                    if "r500" in self._radii:
                        print(
                            "R500 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr("r500", tel, self._default_coord).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(2),
                            )
                        )

                    if "r200" in self._radii:
                        print(
                            "R200 {l}-{u}keV SNR - {s}".format(
                                s=self.get_snr("r200", tel, self._default_coord).round(2),
                                l=self.peak_lo_en.value.round(2),
                                u=self.peak_hi_en.value.round(2),
                            )
                        )

                except NoProductAvailableError:
                    pass

            print("Spectra associated - {}".format(len(self.get_products("spectrum", telescope=tel))))

            if len(self._fit_results[tel]) != 0:
                print("Fitted Models - {}".format(" | ".join(self.all_fitted_models)))

            if "get_temperature" in dir(self):
                try:
                    tx = self.get_temperature("r500", tel, "constant*tbabs*apec").value.round(2)  # type: ignore[attr-defined]
                    # Just average the uncertainty for this
                    print(f"R500 Tx - {tx[0]}±{tx[1:].mean().round(2)}[keV]")
                except (ModelNotAssociatedError, NoProductAvailableError, ValueError):
                    pass

                try:
                    lx = (
                        self.get_luminosities(
                            "r500", tel, "constant*tbabs*apec", lo_en=Quantity(0.5, "keV"), hi_en=Quantity(2.0, "keV")
                        )
                        .to("10^44 erg/s")
                        .value.round(2)
                    )
                    print(f"R500 0.5-2.0keV Lx - {lx[0]}±{lx[1:].mean().round(2)}[e+44 erg/s]")

                except (ModelNotAssociatedError, NoProductAvailableError, ValueError):
                    pass
        print("-----------------------------------------------------\n")

    def __len__(self) -> int:
        """
        Method to return the length of the products dictionary (which means the number of individual ObsIDs associated
        with this source, across all telescopes), when len() is called on an instance of this class.

        :return: The number of observations, across all telescopes, associated with this source.
        :rtype: int
        """
        return sum([len(self.obs_ids[t]) for t in self.telescopes])


class NullSource(BaseSource):
    """
    A useful, but very limited, source class, which is designed to enable the bulk generation of
    non-source-specific products like images and exposure maps. This source doesn't represent a specific
    astrophysical source, but rather whole sets of ObsIDs (which are not necessarily related). It is
    possible to specify the particular observations to be included, but the default behaviour is to select
    all observations available.

    If large sets of ObsIDs are being included, this can take some time to declare.

    :param List[str]/dict/str obs: The particular observations that are to be included in this NullSource
        declaration. The default is None, in which case all ObsIDs are considered. If a single telescope is
        being considered then a list of ObsIDs may be passed, but if a set of telescopes are being considered
        then a dictionary of lists of ObsIDs, with telescope-name dictionary keys, should be passed.
    :param str/List[str] telescope: The particular telescope(s) that are to be included in this NullSource
        declaration. The default is None, in which case all telescopes are considered. Otherwise, this should
        either be a single telescope name, or a list of telescope names.
    :param bool null_load_products: Controls whether the image and exposure maps that may be specified in the
        configuration file are loaded. This can cause slow-down with very large NullSources, so by default is
        set to False.
    :param bool load_products: This controls whether existing XGA GENERATED products should be loaded on
        declaration of the source. Default is True.
    """

    def __init__(
        self,
        obs: list[str] | dict | str | None = None,
        telescope: str | list[str] | None = None,
        null_load_products: bool = False,
        load_products: bool = True,
    ) -> None:
        """
        A useful, but very limited, source class, which is designed to enable the bulk generation of
        non-source-specific products like images and exposure maps. This source doesn't represent a specific
        astrophysical source, but rather whole sets of ObsIDs (which are not necessarily related). It is
        possible to specify the particular observations to be included, but the default behaviour is to select
        all observations available.

        If large sets of ObsIDs are being included, this can take some time to declare.

        :param List[str]/dict/str obs: The particular observations that are to be included in this NullSource
            declaration. The default is None, in which case all ObsIDs are considered. If a single telescope is
            being considered then a list of ObsIDs may be passed, but if a set of telescopes are being considered
            then a dictionary of lists of ObsIDs, with telescope-name dictionary keys, should be passed.
        :param str/List[str] telescope: The particular telescope(s) that are to be included in this NullSource
            declaration. The default is None, in which case all telescopes are considered. Otherwise, this should
            either be a single telescope name, or a list of telescope names.
        :param bool null_load_products: Controls whether the image and exposure maps that may be specified in the
            configuration file are loaded. This can cause slow-down with very large NullSources, so by default is
            set to False.
        :param bool load_products: This controls whether existing XGA GENERATED products should be loaded on
            declaration of the source. Default is True.
        """
        # Just makes sure that if a single ObsID has been passed, then it is stored in a list - as all other
        #  stages will expect it to be None, a list, or a dictionary
        if isinstance(obs, str):
            obs = [obs]

        super().__init__(
            0,
            0,
            None,
            "AllObservations",
            load_products=load_products,
            telescope=telescope,
            sel_null_obs=obs,
            null_load_products=null_load_products,
        )

        self._ra_dec = np.array([np.nan, np.nan])
        self._nH = Quantity(np.nan, self._nH.unit)
