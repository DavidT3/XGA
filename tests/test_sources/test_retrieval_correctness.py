#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/2/26, 10:43 AM. Copyright (c) The Contributors.

"""Tests for product retrieval correctness across telescopes, observation counts, and combination modes."""

import os
import unittest
import warnings
from typing import TypeVar

import numpy as np
from astropy.units import Quantity

from xga.exceptions import NoProductAvailableError, NotAssociatedError
from xga.generate.esass.phot import combine_phot_prod, evtool_image
from xga.generate.esass.spec import srctool_spectrum
from xga.generate.sas.phot import emosaic, evselect_image
from xga.models.density import KingProfile1D
from xga.models.temperature import SimpleVikhlininTemperature1D
from xga.products.base import BaseProfile1D
from xga.products.lightcurve import LightCurve
from xga.products.phot import ExpMap, Image, RateMap
from xga.products.profile import (
    APECNormalisation1D,
    GasDensity3D,
    GasTemperature3D,
    HydrostaticMass,
    ProjectedGasMetallicity1D,
    ProjectedGasTemperature1D,
    SpecificEntropy,
    SurfaceBrightness1D,
)
from xga.products.spec import AnnularSpectra, Spectrum
from xga.sources import GalaxyCluster

from .. import get_test_source
from ..utils import require_ciao, require_esass, require_sas

# Substring used to detect whether BaseSource._get_phot_prod or BaseSource._get_prof_prod emitted
#  a UserWarning about a missing 'combined_' prefix on an internal search key
_COMBINED_WARN_SUBSTR = "A request for a combined ObsID product"
_P = TypeVar("_P", bound=BaseProfile1D)


def _assert_no_combined_prefix_warnings(
    test_case: unittest.TestCase,
    caught_warnings: list[warnings.WarningMessage],
) -> None:
    """
    Assert that no combined_ prefix warning was emitted during a product retrieval call.

    :param unittest.TestCase test_case: The active unittest.TestCase instance.
    :param list[warnings.WarningMessage] caught_warnings: Recorded warnings from warnings.catch_warnings(record=True).
    """
    # Filter the captured warnings down to any that match the combined_ prefix warning message
    offending = [str(w.message) for w in caught_warnings if _COMBINED_WARN_SUBSTR in str(w.message)]
    test_case.assertEqual(
        len(offending),
        0,
        f"Unexpected combined_ prefix warning(s) emitted: {offending}",
    )


class TestPhotometricRetrieval(unittest.TestCase):
    """Tests for BaseSource image, exposure map, and rate map retrieval methods."""

    @staticmethod
    def _make_phot_triplet(
        obs_id: str,
        inst: str,
        lo_en: Quantity,
        hi_en: Quantity,
        telescope: str,
        tag: str = "test",
    ) -> tuple[Image, ExpMap, RateMap]:
        """Construct a synthetic (Image, ExpMap, RateMap) triplet without requiring files on disk."""
        # Build synthetic Image and ExpMap instances with check_exists=False so no FITS files are required on disk,
        #  and combine them into a RateMap for the same (obs_id, inst) pair
        im = Image(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_{tag}_img.fits",
            obs_id,
            inst,
            "",
            "",
            "fake_cmd",
            lo_en,
            hi_en,
            telescope=telescope,
            check_exists=False,
        )
        ex = ExpMap(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_{tag}_exp.fits",
            obs_id,
            inst,
            "",
            "",
            "fake_cmd",
            lo_en,
            hi_en,
            telescope=telescope,
            check_exists=False,
        )
        rt = RateMap(im, ex)
        return im, ex, rt

    @require_sas
    def test_xmm_real_image_retrieval_specificity(self) -> None:
        """Test that real XMM image retrieval distinguishes between individual instruments and combined."""
        # Retrieve the shared XMM test GalaxyCluster and generate both individual-instrument images
        #  and a mosaic image across all XMM observations and instruments
        src = get_test_source("xmm")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evselect_image(src, lo, hi)
        emosaic(src, "image", lo, hi)

        # Retrieve individual images, the combined image via the convenience wrapper, and the combined image
        #  via get_images with explicit obs_id='combined' and inst='combined', recording any warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            imgs = src.get_images(lo_en=lo, hi_en=hi, telescope="xmm")
            comb_img = src.get_combined_images(lo_en=lo, hi_en=hi, telescope="xmm")
            direct_comb_img = src.get_images(
                obs_id="combined",
                inst="combined",
                lo_en=lo,
                hi_en=hi,
                telescope="xmm",
            )

        # Ensure that get_images with default arguments returns only individual (ObsID, instrument) images
        #  and does not mix in combined products
        if not isinstance(imgs, list):
            imgs = [imgs]
        for im in imgs:
            self.assertNotEqual(im.instrument, "combined")
            self.assertNotEqual(im.obs_id, "combined")

        # Verify that the combined image has obs_id='combined' and instrument='combined', and that both
        #  get_combined_images and get_images('combined', 'combined') return the exact same product
        self.assertIsInstance(comb_img, Image)
        self.assertEqual(comb_img.obs_id, "combined")
        self.assertEqual(comb_img.instrument, "combined")
        self.assertEqual(direct_comb_img, comb_img)
        _assert_no_combined_prefix_warnings(self, caught)

    @require_esass
    def test_erass_multi_tile_real_image_retrieval(self) -> None:
        """Test real eRASS image retrieval when 3 sky tiles are loaded."""
        # Retrieve the shared eRASS test GalaxyCluster (which loads 3 sky tiles via the 2.9 deg search distance)
        src = get_test_source("erass")
        self.assertGreater(len(src.obs_ids["erass"]), 1)

        # Generate per-skytile images (where each sky tile's event list already combines TMs, so inst='combined')
        #  as well as a cross-skytile combined image
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evtool_image(src, lo, hi, combine_obs=False)
        combine_phot_prod(src, "image", lo, hi)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Per-skytile eRASS event lists combine all telescope modules (TMs), so instrument='combined'
            imgs = src.get_images(inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            comb_img = src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass")
            direct_comb_img = src.get_images(
                obs_id="combined",
                inst="combined",
                lo_en=lo,
                hi_en=hi,
                telescope="erass",
            )

        # Verify we get one per-skytile image per associated eRASS sky tile, each with its sky tile ObsID
        #  and instrument='combined'
        self.assertIsInstance(imgs, list)
        assert isinstance(imgs, list)
        self.assertEqual(len(imgs), len(src.obs_ids["erass"]))
        for im in imgs:
            self.assertNotEqual(im.obs_id, "combined")
            self.assertEqual(im.instrument, "combined")

        # Verify the cross-skytile combined image has obs_id='combined' and instrument='combined'
        if isinstance(comb_img, list):
            comb_img = comb_img[0]
        self.assertEqual(comb_img.obs_id, "combined")
        self.assertEqual(comb_img.instrument, "combined")
        self.assertEqual(direct_comb_img, comb_img)
        _assert_no_combined_prefix_warnings(self, caught)

    @require_esass
    def test_erass_single_tile_real_image_retrieval(self) -> None:
        """
        Test real eRASS image retrieval when only 1 sky tile is loaded.

        When len(obs_ids['erass']) == 1, evtool_image(..., combine_obs=True) sets use_combine_obs=False and
        stores the image under (obs_id=single_obs, inst='combined') rather than obs_id='combined'.
        """
        # Create an uncached eRASS source with multi_tile_erass=False so only the single closest sky tile is associated
        src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)
        self.assertEqual(len(src.obs_ids["erass"]), 1)
        single_obs = src.obs_ids["erass"][0]

        # Run evtool_image with combine_obs=True; because there is only 1 sky tile, XGA stores the resulting
        #  image under the single sky tile's ObsID with inst='combined' rather than obs_id='combined'
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evtool_image(src, lo, hi, combine_obs=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tile_img = src.get_images(obs_id=single_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            all_tile_imgs = src.get_images(inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            # Requesting obs_id='combined' via get_combined_images should fail because only 1 sky tile was combined
            with self.assertRaises(NoProductAvailableError):
                src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass")

        self.assertIsInstance(tile_img, Image)
        self.assertEqual(tile_img.obs_id, single_obs)
        self.assertEqual(tile_img.instrument, "combined")
        self.assertEqual(all_tile_imgs, tile_img)
        _assert_no_combined_prefix_warnings(self, caught)

    def test_synthetic_photometric_combination_modes_and_no_warnings(self) -> None:
        """
        Test synthetic Image, ExpMap, and RateMap retrieval across individual and combined ObsID and instrument modes.

        Verifies both multi-tile (3 sky tiles) and single-tile (1 sky tile) eROSITA configurations alongside XMM,
        and asserts that no combined_ prefix warnings are emitted.
        """
        # Instantiate fresh multi-tile and single-tile test sources so synthetic products do not pollute shared fixtures
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        single_ero_src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)

        lo, hi = Quantity(1.1, "keV"), Quantity(2.3, "keV")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Single ObsID and single instrument: (obs, inst)
        xmm_ind = self._make_phot_triplet(xmm_obs, "pn", lo, hi, "xmm", "ind")
        ero_ind = self._make_phot_triplet(ero_obs, "tm1", lo, hi, "erass", "ind")
        # Single ObsID and combined instruments: (obs, "combined")
        xmm_comb_inst = self._make_phot_triplet(xmm_obs, "combined", lo, hi, "xmm", "comb_inst")
        ero_comb_inst = self._make_phot_triplet(ero_obs, "combined", lo, hi, "erass", "comb_inst")
        single_ero_comb_inst = self._make_phot_triplet(single_ero_obs, "combined", lo, hi, "erass", "single_comb_inst")
        # Combined ObsIDs and single instrument: ("combined", inst)
        ero_comb_obs = self._make_phot_triplet("combined", "tm1", lo, hi, "erass", "comb_obs")
        # Combined ObsIDs and combined instruments: ("combined", "combined")
        xmm_comb = self._make_phot_triplet("combined", "combined", lo, hi, "xmm", "comb")
        ero_comb = self._make_phot_triplet("combined", "combined", lo, hi, "erass", "comb")
        single_ero_comb = self._make_phot_triplet("combined", "combined", lo, hi, "erass", "single_comb")

        # Register all synthetic photometric triplets on the respective source instances
        for triplet in (xmm_ind, ero_ind, xmm_comb_inst, ero_comb_inst, ero_comb_obs, xmm_comb, ero_comb):
            for prod in triplet:
                src.update_products(prod, update_inv=False)

        for triplet in (single_ero_comb_inst, single_ero_comb):
            for prod in triplet:
                single_ero_src.update_products(prod, update_inv=False)

        # Verify retrieval across all individual and combined ObsID/instrument modes via both direct get_* calls
        #  and get_combined_* wrappers
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Single ObsID and single instrument retrievals: (obs, inst)
            self.assertEqual(src.get_images(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_ind[0])
            self.assertEqual(src.get_expmaps(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_ind[1])
            self.assertEqual(src.get_ratemaps(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_ind[2])
            self.assertEqual(src.get_images(ero_obs, "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_ind[0])

            # Single ObsID and combined instruments retrievals: (obs, "combined")
            self.assertEqual(src.get_images(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb_inst[0])
            self.assertEqual(
                src.get_expmaps(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb_inst[1]
            )
            self.assertEqual(
                src.get_ratemaps(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb_inst[2]
            )
            self.assertEqual(
                src.get_images(ero_obs, "combined", lo_en=lo, hi_en=hi, telescope="erass"), ero_comb_inst[0]
            )
            self.assertEqual(
                single_ero_src.get_images(single_ero_obs, "combined", lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_comb_inst[0],
            )

            # Combined ObsIDs and single instrument retrievals: ("combined", inst)
            self.assertEqual(src.get_images("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_comb_obs[0])
            self.assertEqual(
                src.get_combined_images(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_comb_obs[0]
            )
            self.assertEqual(src.get_expmaps("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_comb_obs[1])
            self.assertEqual(
                src.get_combined_expmaps(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_comb_obs[1]
            )
            self.assertEqual(
                src.get_ratemaps("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_comb_obs[2]
            )
            self.assertEqual(
                src.get_combined_ratemaps(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_comb_obs[2]
            )

            # Combined ObsIDs and combined instruments retrievals: ("combined", "combined") via get_* and get_combined_*
            self.assertEqual(src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[0])
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[0])
            self.assertEqual(src.get_expmaps("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[1])
            self.assertEqual(src.get_combined_expmaps(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[1])
            self.assertEqual(src.get_ratemaps("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[2])
            self.assertEqual(src.get_combined_ratemaps(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_comb[2])

            self.assertEqual(src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="erass"), ero_comb[0])
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass"), ero_comb[0])
            self.assertEqual(
                single_ero_src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_comb[0],
            )
            self.assertEqual(
                single_ero_src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_comb[0],
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_photometric_retrieval(self) -> None:
        """Test Chandra photometric product retrieval for individual and combined observations."""
        # Set up an uncached Chandra test source and register both individual ACIS and combined photometric triplets
        src = get_test_source("chandra", shared=False, load_fits=False)
        lo, hi = Quantity(0.5, "keV"), Quantity(7.0, "keV")
        chandra_obs = src.obs_ids["chandra"][0]

        ind_triplet = self._make_phot_triplet(chandra_obs, "acis", lo, hi, "chandra", "ind")
        comb_triplet = self._make_phot_triplet("combined", "combined", lo, hi, "chandra", "comb")
        for prod in (*ind_triplet, *comb_triplet):
            src.update_products(prod, update_inv=False)

        # Confirm individual and combined Chandra photometric retrieval without any combined_ prefix warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                src.get_images(chandra_obs, "acis", lo_en=lo, hi_en=hi, telescope="chandra"),
                ind_triplet[0],
            )
            self.assertEqual(
                src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="chandra"),
                comb_triplet[0],
            )
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, telescope="chandra"), comb_triplet[0])
            self.assertEqual(src.get_combined_expmaps(lo_en=lo, hi_en=hi, telescope="chandra"), comb_triplet[1])
            self.assertEqual(src.get_combined_ratemaps(lo_en=lo, hi_en=hi, telescope="chandra"), comb_triplet[2])

        _assert_no_combined_prefix_warnings(self, caught)

    def test_photometric_expected_failures(self) -> None:
        """Test that missing photometric products and unassociated telescopes raise expected exceptions."""
        # Create an XMM-only test source and request non-existent energy bands and unassociated telescopes
        src = get_test_source("xmm", shared=False, load_fits=False)
        lo_missing, hi_missing = Quantity(3.3, "keV"), Quantity(4.4, "keV")

        # Missing energy band requests should raise NoProductAvailableError across all photometric getters
        with self.assertRaises(NoProductAvailableError):
            src.get_images(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_images(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_expmaps(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_expmaps(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_ratemaps(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_ratemaps(lo_en=lo_missing, hi_en=hi_missing, telescope="xmm")

        # Requesting products for telescopes not associated with this source should raise NotAssociatedError
        with self.assertRaises(NotAssociatedError):
            src.get_images(telescope="erass")

        with self.assertRaises(NotAssociatedError):
            src.get_combined_images(telescope="chandra")


class TestSpectralRetrieval(unittest.TestCase):
    """Tests for BaseSource spectrum and annular spectra retrieval methods."""

    @staticmethod
    def _make_synthetic_spectrum(
        src: GalaxyCluster,
        obs_id: str,
        inst: str,
        outer_rad: Quantity,
        inner_rad: Quantity = Quantity(0, "deg"),
        telescope: str = "xmm",
        grouped: bool = True,
        min_counts: int = 5,
        annulus_ident: int | None = None,
        set_ident: int | None = None,
    ) -> Spectrum:
        """Construct a synthetic Spectrum object without requiring files on disk."""
        # Convert the inner and outer extraction radii to degrees so the storage key matches BaseSource expectations
        inn_deg = src.convert_radius(inner_rad, "deg")
        out_deg = src.convert_radius(outer_rad, "deg")

        # Create a synthetic Spectrum with check_exists=False and update_headers=False, and stub out
        #  _update_spec_headers for subsequent property setters (such as s.background in AnnularSpectra.__init__),
        #  so AnnularSpectra can wrap these spectra without attempting to open FITS files on disk
        sp = Spectrum(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_{out_deg.value:.5f}_spec.fits",
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_rmf.fits",
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_arf.fits",
            __file__,
            src.ra_dec,
            inn_deg,
            out_deg,
            obs_id,
            inst,
            grouped,
            min_counts,
            None,
            None,
            "",
            "",
            "",
            False,
            telescope=telescope,
            check_exists=False,
            update_headers=False,
        )
        sp._update_spec_headers = lambda which_spec: None  # type: ignore[method-assign]
        if annulus_ident is not None:
            sp.annulus_ident = annulus_ident
        if set_ident is not None:
            sp.set_ident = set_ident
        return sp

    @require_esass
    def test_erass_multiobs_combined_inst_param(self) -> None:
        """
        Test that inst parameter correctly filters multi-obs combined spectra on real eRASS data.

        Merged from test_combined_products.py; tests obs_id='combined' with inst='tm1' vs inst='combined'.
        """
        # Retrieve the shared multi-mission test GalaxyCluster and verify multiple eRASS sky tiles are associated
        src = get_test_source("all")
        if "erass" not in src.obs_ids or len(src.obs_ids.get("erass", [])) <= 1:
            self.skipTest("Need multi-obs eRASS data for disambiguation test")

        # Generate both cross-skytile per-TM spectra and cross-skytile combined-TM spectra
        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=False, combine_obs=True)
        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=True, combine_obs=True)

        # Retrieve the per-TM combined-ObsID spectrum and the fully combined spectrum, checking for any warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                spec_tm1 = src.get_spectra(
                    Quantity(500, "kpc"),
                    obs_id="combined",
                    inst="tm1",
                    group_spec=True,
                    min_counts=5,
                    telescope="erass",
                )
                self.assertEqual(spec_tm1.obs_id, "combined")
                self.assertEqual(spec_tm1.instrument, "tm1")
            except NoProductAvailableError:
                pass

            spec_comb = src.get_spectra(
                Quantity(500, "kpc"),
                obs_id="combined",
                inst="combined",
                group_spec=True,
                min_counts=5,
                telescope="erass",
            )

        self.assertEqual(spec_comb.obs_id, "combined")
        self.assertEqual(spec_comb.instrument, "combined")
        _assert_no_combined_prefix_warnings(self, caught)

    @require_esass
    def test_get_combined_spectra_wrapper_equivalence(self) -> None:
        """
        Test that get_combined_spectra() wrapper behaves identically to get_spectra(obs_id='combined', ...).

        Merged from test_combined_products.py.
        """
        # Retrieve the shared test GalaxyCluster and generate a combined-ObsID, combined-TM eRASS spectrum
        src = get_test_source("all")
        if "erass" not in src.obs_ids or len(src.obs_ids.get("erass", [])) <= 1:
            self.skipTest("Need multi-obs eRASS data")

        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=True, combine_obs=True)

        # Fetch the combined spectrum both directly via get_spectra(obs_id='combined', ...) and via the
        #  get_combined_spectra convenience wrapper
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spec_direct = src.get_spectra(
                Quantity(500, "kpc"),
                obs_id="combined",
                inst="combined",
                group_spec=True,
                min_counts=5,
                telescope="erass",
            )
            spec_wrapper = src.get_combined_spectra(
                Quantity(500, "kpc"),
                inst="combined",
                group_spec=True,
                min_counts=5,
                telescope="erass",
            )

        # Verify that both calls return the exact same spectrum product and emit no combined_ prefix warnings
        if not isinstance(spec_direct, list):
            self.assertEqual(spec_direct.path, spec_wrapper.path)
        else:
            self.assertEqual(len(spec_direct), len(spec_wrapper))
        _assert_no_combined_prefix_warnings(self, caught)

    def test_synthetic_spectra_combination_modes_single_and_multi_tile(self) -> None:
        """
        Test synthetic Spectrum retrieval across individual and combined ObsID/instrument modes.

        Verifies both XMM and 1-tile / 3-tile eRASS configurations.
        """
        # Create uncached multi-tile and single-tile test sources so synthetic spectra can be registered cleanly
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        single_ero_src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)

        outer_rad = Quantity(420, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Build synthetic spectra covering individual (obs, inst), single-ObsID combined-instrument (obs, 'combined'),
        #  combined-ObsID single-instrument ('combined', inst), and combined-ObsID combined-instrument
        #  ('combined', 'combined')
        sp_xmm_ind = self._make_synthetic_spectrum(src, xmm_obs, "pn", outer_rad, telescope="xmm")
        sp_xmm_comb = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="xmm")
        sp_ero_ind = self._make_synthetic_spectrum(src, ero_obs, "tm1", outer_rad, telescope="erass")
        sp_ero_comb_inst = self._make_synthetic_spectrum(src, ero_obs, "combined", outer_rad, telescope="erass")
        sp_ero_comb_obs = self._make_synthetic_spectrum(src, "combined", "tm1", outer_rad, telescope="erass")
        sp_ero_comb = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="erass")

        # Also build single-ObsID combined-instrument and combined-ObsID combined-instrument synthetic spectra
        #  for the 1-tile eRASS source
        sp_single_comb_inst = self._make_synthetic_spectrum(
            single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"
        )
        sp_single_comb = self._make_synthetic_spectrum(
            single_ero_src, "combined", "combined", outer_rad, telescope="erass"
        )

        # Register the synthetic spectra on their respective sources
        for sp in (sp_xmm_ind, sp_xmm_comb, sp_ero_ind, sp_ero_comb_inst, sp_ero_comb_obs, sp_ero_comb):
            src.update_products(sp, update_inv=False)

        for sp in (sp_single_comb_inst, sp_single_comb):
            single_ero_src.update_products(sp, update_inv=False)

        # Retrieve each spectrum and verify that get_combined_spectra raises NotImplementedError for XMM
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_spectra(outer_rad, obs_id=xmm_obs, inst="pn", telescope="xmm"), sp_xmm_ind)
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="xmm"), sp_xmm_comb
            )
            with self.assertRaises(NotImplementedError):
                src.get_combined_spectra(outer_rad, inst="combined", telescope="xmm")

            self.assertEqual(src.get_spectra(outer_rad, obs_id=ero_obs, inst="tm1", telescope="erass"), sp_ero_ind)
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id=ero_obs, inst="combined", telescope="erass"), sp_ero_comb_inst
            )
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id="combined", inst="tm1", telescope="erass"), sp_ero_comb_obs
            )
            self.assertEqual(src.get_combined_spectra(outer_rad, inst="tm1", telescope="erass"), sp_ero_comb_obs)
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="erass"), sp_ero_comb
            )
            self.assertEqual(src.get_combined_spectra(outer_rad, inst="combined", telescope="erass"), sp_ero_comb)

            # Single-tile eRASS: single-skytile combined-TM vs cross-skytile combined-TM
            self.assertEqual(
                single_ero_src.get_spectra(outer_rad, obs_id=single_ero_obs, inst="combined", telescope="erass"),
                sp_single_comb_inst,
            )
            self.assertEqual(
                single_ero_src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="erass"),
                sp_single_comb,
            )
            self.assertEqual(
                single_ero_src.get_combined_spectra(outer_rad, inst="combined", telescope="erass"),
                sp_single_comb,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_spectra_retrieval(self) -> None:
        """Test Chandra individual and combined spectrum retrieval."""
        # Set up an uncached Chandra source and register individual ACIS and combined synthetic spectra
        src = get_test_source("chandra", shared=False, load_fits=False)
        outer_rad = Quantity(400, "kpc")
        chandra_obs = src.obs_ids["chandra"][0]

        sp_ind = self._make_synthetic_spectrum(src, chandra_obs, "acis", outer_rad, telescope="chandra")
        sp_comb = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="chandra")
        src.update_products(sp_ind, update_inv=False)
        src.update_products(sp_comb, update_inv=False)

        # Verify Chandra spectrum retrieval via get_spectra and confirm get_combined_spectra raises NotImplementedError
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_spectra(outer_rad, obs_id=chandra_obs, inst="acis", telescope="chandra"), sp_ind)
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="chandra"), sp_comb
            )
            with self.assertRaises(NotImplementedError):
                src.get_combined_spectra(outer_rad, inst="combined", telescope="chandra")

        _assert_no_combined_prefix_warnings(self, caught)

    def test_annular_spectra_retrieval(self) -> None:
        """Test AnnularSpectra retrieval for both per-(ObsID, inst) XMM and combined eRASS sets."""
        # Create an uncached XMM + eRASS test source to test both individual-spectrum and combined-spectrum
        #  AnnularSpectra
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        rads = Quantity([0, 200, 500], "kpc")

        # XMM AnnularSpectra spanning all associated (obs_id, inst) pairs
        xmm_specs: list[Spectrum] = []
        for ann_idx in range(len(rads) - 1):
            for obs_id, inst_list in src.instruments["xmm"].items():
                for inst in inst_list:
                    sp = self._make_synthetic_spectrum(
                        src,
                        obs_id,
                        inst,
                        rads[ann_idx + 1],
                        inner_rad=rads[ann_idx],
                        telescope="xmm",
                        annulus_ident=ann_idx,
                        set_ident=11111,
                    )
                    xmm_specs.append(sp)
        xmm_ann = AnnularSpectra(xmm_specs)
        src.update_products(xmm_ann, update_inv=False)

        # eRASS AnnularSpectra stored with obs_id='combined', instrument='combined'
        ero_specs: list[Spectrum] = []
        for ann_idx in range(len(rads) - 1):
            sp = self._make_synthetic_spectrum(
                src,
                "combined",
                "combined",
                rads[ann_idx + 1],
                inner_rad=rads[ann_idx],
                telescope="erass",
                annulus_ident=ann_idx,
                set_ident=22222,
            )
            ero_specs.append(sp)
        ero_ann = AnnularSpectra(ero_specs)
        src.update_products(ero_ann, update_inv=False)

        # Verify retrieval of both XMM and eRASS AnnularSpectra by annular boundary radii and by set_id
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_annular_spectra(radii=rads, telescope="xmm"), xmm_ann)
            self.assertEqual(src.get_annular_spectra(set_id=xmm_ann.set_ident, telescope="xmm"), xmm_ann)
            self.assertEqual(src.get_annular_spectra(radii=rads, telescope="erass"), ero_ann)
            self.assertEqual(src.get_annular_spectra(set_id=ero_ann.set_ident, telescope="erass"), ero_ann)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_spectral_expected_failures(self) -> None:
        """Test that missing spectra/annular spectra and unassociated telescopes raise expected exceptions."""
        # Create an uncached XMM + eRASS source and verify expected exceptions for missing products and telescopes
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=False)

        # Requesting non-existent spectra or annular spectra should raise NoProductAvailableError (or
        #  NotImplementedError when get_combined_spectra is called for a non-eROSITA mission)
        with self.assertRaises(NoProductAvailableError):
            src.get_spectra(Quantity(999, "kpc"), telescope="xmm")

        with self.assertRaises(NotImplementedError):
            src.get_combined_spectra(Quantity(999, "kpc"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_spectra(Quantity(999, "kpc"), telescope="erass")

        with self.assertRaises(NoProductAvailableError):
            src.get_annular_spectra(set_id=999999, telescope="xmm")

        # Requesting spectra or annular spectra for an unassociated telescope should raise NotAssociatedError
        with self.assertRaises(NotAssociatedError):
            src.get_spectra(Quantity(500, "kpc"), telescope="chandra")

        with self.assertRaises(NotAssociatedError):
            src.get_annular_spectra(set_id=11111, telescope="chandra")


class TestLightCurveRetrieval(unittest.TestCase):
    """Tests for BaseSource light curve retrieval methods."""

    @staticmethod
    def _make_synthetic_lightcurve(
        src: GalaxyCluster,
        obs_id: str,
        inst: str,
        outer_rad: Quantity,
        telescope: str = "xmm",
        lo_en: Quantity = Quantity(0.5, "keV"),
        hi_en: Quantity = Quantity(2.0, "keV"),
        time_bin: Quantity = Quantity(50, "s"),
        pattern_expr: str = "<=4",
    ) -> LightCurve:
        """Construct a synthetic LightCurve object without requiring files on disk."""
        # Convert the outer radius to degrees and instantiate a synthetic LightCurve with check_exists=False
        inn_deg = Quantity(0.0, "deg")
        out_deg = src.convert_radius(outer_rad, "deg")
        return LightCurve(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_lc.fits",
            obs_id,
            inst,
            "",
            "",
            "fake_cmd",
            src.ra_dec,
            inn_deg,
            out_deg,
            lo_en,
            hi_en,
            time_bin,
            pattern_expr=pattern_expr,
            region=False,
            is_back_sub=True,
            telescope=telescope,
            check_exists=False,
        )

    def test_synthetic_lightcurve_retrieval_xmm_and_erass(self) -> None:
        """Test LightCurve retrieval across individual and combined modes for XMM and 1-tile / 3-tile eRASS."""
        # Instantiate fresh multi-tile and single-tile test sources for synthetic LightCurve registration
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        single_ero_src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)

        outer_rad = Quantity(333, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        time_bin = Quantity(50, "s")

        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Build synthetic light curves across individual and combined ObsID/instrument modes
        lc_xmm_pn = self._make_synthetic_lightcurve(
            src, xmm_obs, "pn", outer_rad, telescope="xmm", lo_en=lo, hi_en=hi, time_bin=time_bin, pattern_expr="<=4"
        )
        lc_xmm_comb = self._make_synthetic_lightcurve(
            src,
            "combined",
            "combined",
            outer_rad,
            telescope="xmm",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="<=4",
        )
        lc_ero_ind = self._make_synthetic_lightcurve(
            src, ero_obs, "tm1", outer_rad, telescope="erass", lo_en=lo, hi_en=hi, time_bin=time_bin, pattern_expr="15"
        )
        lc_ero_comb_inst = self._make_synthetic_lightcurve(
            src,
            ero_obs,
            "combined",
            outer_rad,
            telescope="erass",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="15",
        )
        lc_ero_comb_obs = self._make_synthetic_lightcurve(
            src,
            "combined",
            "tm1",
            outer_rad,
            telescope="erass",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="15",
        )
        lc_ero_comb = self._make_synthetic_lightcurve(
            src,
            "combined",
            "combined",
            outer_rad,
            telescope="erass",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="15",
        )
        lc_single_comb_inst = self._make_synthetic_lightcurve(
            single_ero_src,
            single_ero_obs,
            "combined",
            outer_rad,
            telescope="erass",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="15",
        )
        lc_single_comb = self._make_synthetic_lightcurve(
            single_ero_src,
            "combined",
            "combined",
            outer_rad,
            telescope="erass",
            lo_en=lo,
            hi_en=hi,
            time_bin=time_bin,
            pattern_expr="15",
        )

        # Register the synthetic light curves on their respective sources
        for lc in (lc_xmm_pn, lc_xmm_comb, lc_ero_ind, lc_ero_comb_inst, lc_ero_comb_obs, lc_ero_comb):
            src.update_products(lc, update_inv=False)

        for lc in (lc_single_comb_inst, lc_single_comb):
            single_ero_src.update_products(lc, update_inv=False)

        # Verify retrieval across all individual and combined ObsID/instrument modes via get_lightcurves
        #  and get_combined_lightcurves
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id=xmm_obs, inst="pn", lo_en=lo, hi_en=hi, telescope="xmm"),
                lc_xmm_pn,
            )
            self.assertEqual(
                src.get_lightcurves(
                    outer_rad,
                    obs_id="combined",
                    inst="combined",
                    lo_en=lo,
                    hi_en=hi,
                    pattern={"combined": "<=4"},
                    telescope="xmm",
                ),
                lc_xmm_comb,
            )
            self.assertEqual(
                src.get_combined_lightcurves(
                    outer_rad, inst="combined", lo_en=lo, hi_en=hi, pattern={"combined": "<=4"}, telescope="xmm"
                ),
                lc_xmm_comb,
            )

            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id=ero_obs, inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_ind,
            )
            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id=ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_comb_inst,
            )
            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id="combined", inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_comb_obs,
            )
            self.assertEqual(
                src.get_combined_lightcurves(outer_rad, inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_comb_obs,
            )
            self.assertEqual(
                src.get_lightcurves(
                    outer_rad, obs_id="combined", inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_ero_comb,
            )
            self.assertEqual(
                src.get_combined_lightcurves(outer_rad, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_comb,
            )

            self.assertEqual(
                single_ero_src.get_lightcurves(
                    outer_rad, obs_id=single_ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_single_comb_inst,
            )
            self.assertEqual(
                single_ero_src.get_combined_lightcurves(
                    outer_rad, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_single_comb,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_lightcurve_retrieval(self) -> None:
        """Test Chandra light curve retrieval for individual and combined observations."""
        # Create an uncached Chandra source and register individual ACIS and combined synthetic light curves
        src = get_test_source("chandra", shared=False, load_fits=False)
        outer_rad = Quantity(500, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(7.0, "keV")
        chandra_obs = src.obs_ids["chandra"][0]

        lc_ind = self._make_synthetic_lightcurve(
            src, chandra_obs, "acis", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi, pattern_expr="<=12"
        )
        lc_comb = self._make_synthetic_lightcurve(
            src, "combined", "combined", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi, pattern_expr="<=12"
        )
        src.update_products(lc_ind, update_inv=False)
        src.update_products(lc_comb, update_inv=False)

        # Verify individual and combined Chandra light curve retrieval without any combined_ prefix warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                src.get_lightcurves(
                    outer_rad, obs_id=chandra_obs, inst="acis", lo_en=lo, hi_en=hi, pattern="<=12", telescope="chandra"
                ),
                lc_ind,
            )
            self.assertEqual(
                src.get_combined_lightcurves(
                    outer_rad, inst="combined", lo_en=lo, hi_en=hi, pattern="<=12", telescope="chandra"
                ),
                lc_comb,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    def test_lightcurve_expected_failures(self) -> None:
        """Test that missing light curves and unassociated telescopes raise expected exceptions."""
        # Create an XMM-only test source and check expected failures for missing products, invalid pattern types,
        #  and unassociated telescopes
        src = get_test_source("xmm", shared=False, load_fits=False)

        with self.assertRaises(NoProductAvailableError):
            src.get_lightcurves(Quantity(500, "kpc"), time_bin_size=Quantity(999, "s"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_lightcurves(Quantity(500, "kpc"), pattern={"combined": "<=4"}, telescope="xmm")

        # For XMM (where multiple instruments have distinct default patterns), passing a bare string pattern
        #  when inst='combined' should raise a TypeError requiring a dictionary
        with self.assertRaises(TypeError):
            src.get_combined_lightcurves(Quantity(500, "kpc"), pattern="<=4", telescope="xmm")

        with self.assertRaises(NotAssociatedError):
            src.get_lightcurves(Quantity(500, "kpc"), telescope="erass")


class TestProfileRetrieval(unittest.TestCase):
    """Tests for BaseSource, ExtendedSource, and GalaxyCluster profile retrieval methods."""

    def setUp(self) -> None:
        """Initialise list of created profile objects so any saved profile files can be cleaned up."""
        self._created_profiles: list[BaseProfile1D] = []

    def tearDown(self) -> None:
        """Remove any temporary profile files saved to disk by BaseSource.update_products."""
        # BaseSource.update_products saves profiles to disk when registering them, so remove those temporary files
        #  after each test completes
        for prof in self._created_profiles:
            if hasattr(prof, "save_path") and os.path.exists(prof.save_path):
                os.remove(prof.save_path)

    def _register_profile(self, src: GalaxyCluster, prof: _P) -> _P:
        """Store a profile on src and track it for cleanup in tearDown."""
        # Record the profile for tearDown cleanup and register it in src._products
        self._created_profiles.append(prof)
        src.update_products(prof, update_inv=False)
        return prof

    def _make_sb_profile(
        self,
        src: GalaxyCluster,
        obs_id: str,
        inst: str,
        outer_rad: Quantity,
        telescope: str = "xmm",
        lo_en: Quantity = Quantity(0.5, "keV"),
        hi_en: Quantity = Quantity(2.0, "keV"),
        pix_step: int = 1,
        min_snr: float | int = 0.0,
    ) -> SurfaceBrightness1D:
        """Construct a synthetic SurfaceBrightness1D profile and its underlying RateMap."""
        # Build synthetic Image, ExpMap, and RateMap instances to serve as the parent RateMap for SurfaceBrightness1D
        im = Image(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_sb_img.fits",
            obs_id,
            inst,
            "",
            "",
            "fake_cmd",
            lo_en,
            hi_en,
            telescope=telescope,
            check_exists=False,
        )
        ex = ExpMap(
            f"/tmp/fake_{telescope}_{obs_id}_{inst}_sb_exp.fits",
            obs_id,
            inst,
            "",
            "",
            "fake_cmd",
            lo_en,
            hi_en,
            telescope=telescope,
            check_exists=False,
        )
        rt = RateMap(im, ex)

        # Define radial bins, uncertainties, angular conversions, and surface brightness values for the synthetic
        #  profile
        rads = Quantity([50, 175, 375], "kpc")
        rads_err = Quantity([50, 75, 125], "kpc")
        deg_rads = src.convert_radius(rads, "deg")
        out_deg = src.convert_radius(outer_rad, "deg")
        vals = Quantity([1e-3, 5e-4, 1e-4], "ct / (s arcmin^2)")
        vals_err = Quantity([1e-4, 5e-5, 1e-5], "ct / (s arcmin^2)")

        return SurfaceBrightness1D(
            rt,
            rads,
            vals,
            src.ra_dec,
            pix_step,
            min_snr,
            out_deg,
            radii_err=rads_err,
            values_err=vals_err,
            background=Quantity(1e-5, "ct / (s arcmin^2)"),
            pixel_bins=np.array([1, 2, 3]),
            back_pixel_bin=np.array([4, 5]),
            ann_areas=Quantity([1.0, 2.0, 3.0], "arcmin^2"),
            deg_radii=deg_rads,
            min_snr_succeeded=True,
            auto_save=False,
            telescope=telescope,
        )

    def test_get_profiles_and_get_combined_profiles_combination_modes(self) -> None:
        """Test BaseSource.get_profiles and get_combined_profiles across individual and combined modes."""
        # Create uncached multi-tile and single-tile test sources for registering synthetic surface brightness profiles
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        single_ero_src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)

        outer_rad = Quantity(500, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Register synthetic surface brightness profiles across individual and combined ObsID/instrument modes
        sb_xmm_ind = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_xmm_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="xmm")
        )
        sb_ero_ind = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "tm1", outer_rad, telescope="erass")
        )
        sb_ero_comb_inst = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_comb_obs = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )

        # Also register single-ObsID combined-instrument and combined-ObsID combined-instrument surface brightness
        #  profiles on the 1-tile eRASS source
        sb_single_comb_inst = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"),
        )
        sb_single_comb = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, "combined", "combined", outer_rad, telescope="erass"),
        )

        # Verify retrieval across all individual and combined ObsID/instrument modes via get_profiles
        #  and get_combined_profiles
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Single ObsID and single instrument: (obs, inst)
            self.assertEqual(src.get_profiles("brightness", obs_id=xmm_obs, inst="pn", telescope="xmm"), sb_xmm_ind)
            self.assertEqual(src.get_profiles("brightness", obs_id=ero_obs, inst="tm1", telescope="erass"), sb_ero_ind)

            # Single ObsID and combined instruments: (obs, "combined")
            self.assertEqual(
                src.get_profiles("brightness", obs_id=ero_obs, inst="combined", telescope="erass"),
                sb_ero_comb_inst,
            )
            self.assertEqual(
                single_ero_src.get_profiles("brightness", obs_id=single_ero_obs, inst="combined", telescope="erass"),
                sb_single_comb_inst,
            )

            # Combined ObsIDs and single instrument: ("combined", inst)
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="tm1", telescope="erass"),
                sb_ero_comb_obs,
            )
            self.assertEqual(src.get_combined_profiles("brightness", inst="tm1", telescope="erass"), sb_ero_comb_obs)

            # Combined ObsIDs and combined instruments: ("combined", "combined")
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="xmm"),
                sb_xmm_comb,
            )
            self.assertEqual(src.get_combined_profiles("brightness", telescope="xmm"), sb_xmm_comb)
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="erass"),
                sb_ero_comb,
            )
            self.assertEqual(src.get_combined_profiles("brightness", telescope="erass"), sb_ero_comb)
            self.assertEqual(
                single_ero_src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="erass"),
                sb_single_comb,
            )
            self.assertEqual(single_ero_src.get_combined_profiles("brightness", telescope="erass"), sb_single_comb)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_get_1d_brightness_profile_combination_modes(self) -> None:
        """Test ExtendedSource.get_1d_brightness_profile across individual and combined ObsID/instrument modes."""
        # Instantiate fresh multi-tile and single-tile test sources for testing get_1d_brightness_profile
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        single_ero_src = get_test_source("erass", shared=False, load_fits=False, multi_tile_erass=False)

        outer_rad = Quantity(500, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Register synthetic surface brightness profiles across individual and combined modes on the test sources
        sb_xmm_ind = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_xmm_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="xmm")
        )
        sb_ero_comb_inst = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_comb_obs = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )
        sb_single_comb_inst = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"),
        )

        # Verify that get_1d_brightness_profile retrieves the expected profile for each combination mode
        #  without warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Single ObsID and single instrument, including explicit obs_id=None, inst=None (individual instruments)
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id=xmm_obs, inst="pn", lo_en=lo, hi_en=hi, telescope="xmm"
                ),
                sb_xmm_ind,
            )
            self.assertEqual(
                src.get_1d_brightness_profile(outer_rad, obs_id=None, inst=None, lo_en=lo, hi_en=hi, telescope="xmm"),
                sb_xmm_ind,
            )

            # Single ObsID and combined instruments: (obs, "combined")
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id=ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_comb_inst,
            )
            self.assertEqual(
                single_ero_src.get_1d_brightness_profile(
                    outer_rad, obs_id=single_ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_single_comb_inst,
            )

            # Combined ObsIDs and single instrument: ("combined", inst)
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id="combined", inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_comb_obs,
            )

            # Combined ObsIDs and combined instruments: ("combined", "combined") and default arguments
            self.assertEqual(
                src.get_1d_brightness_profile(outer_rad, lo_en=lo, hi_en=hi, telescope="xmm"),
                sb_xmm_comb,
            )
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id="combined", inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_comb,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    def test_spec_based_profile_getters(self) -> None:
        """
        Test GalaxyCluster spectral-profile getters (projected/3D temperature, metallicity, APEC normalisation).

        Verifies retrieval by outer_rad, radii, and set_id without combined_ prefix warnings.
        """
        # Set up an uncached XMM + eRASS test source and define annular boundaries and midpoint radii
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        ann_bounds = Quantity([0, 200, 500], "kpc")
        deg_bounds = src.convert_radius(ann_bounds, "deg")
        prof_rads = Quantity([100, 350], "kpc")
        prof_rads_err = Quantity([100, 150], "kpc")

        # Register an eRASS AnnularSpectra set so retrieval by radii or set_id can resolve the associated set
        ero_specs: list[Spectrum] = []
        for ann_idx in range(len(ann_bounds) - 1):
            sp = TestSpectralRetrieval._make_synthetic_spectrum(
                src,
                "combined",
                "combined",
                ann_bounds[ann_idx + 1],
                inner_rad=ann_bounds[ann_idx],
                telescope="erass",
                annulus_ident=ann_idx,
                set_ident=33333,
            )
            ero_specs.append(sp)
        ero_ann = AnnularSpectra(ero_specs)
        src.update_products(ero_ann, update_inv=False)

        # Construct and register synthetic projected temperature, 3D temperature, metallicity, and APEC normalisation
        #  profiles linked to the eRASS AnnularSpectra set
        fit_conf = "default_test_fit_conf"
        spec_mod = "constant*tbabs*apec"
        proj_temp = self._register_profile(
            src,
            ProjectedGasTemperature1D(
                prof_rads,
                Quantity([4.5, 3.8], "keV"),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                prof_rads_err,
                Quantity([0.4, 0.5], "keV"),
                ero_ann.set_ident,
                ero_ann.storage_key,
                deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model=spec_mod,
                fit_conf=fit_conf,
            ),
        )
        temp_3d = self._register_profile(
            src,
            GasTemperature3D(
                prof_rads,
                Quantity([4.8, 3.6], "keV"),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                prof_rads_err,
                Quantity([0.5, 0.6], "keV"),
                ero_ann.set_ident,
                ero_ann.storage_key,
                deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model=spec_mod,
                fit_conf=fit_conf,
            ),
        )
        proj_met = self._register_profile(
            src,
            ProjectedGasMetallicity1D(
                prof_rads,
                Quantity([0.4, 0.3], ""),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                prof_rads_err,
                Quantity([0.05, 0.05], ""),
                ero_ann.set_ident,
                ero_ann.storage_key,
                deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model=spec_mod,
                fit_conf=fit_conf,
            ),
        )
        apec_norm = self._register_profile(
            src,
            APECNormalisation1D(
                prof_rads,
                Quantity([1e-3, 5e-4], "cm^-5"),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                prof_rads_err,
                Quantity([1e-4, 5e-5], "cm^-5"),
                ero_ann.set_ident,
                ero_ann.storage_key,
                deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model=spec_mod,
                fit_conf=fit_conf,
            ),
        )

        # Verify each spectral-profile getter when called with default arguments, annular radii, or set_id
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_proj_temp_profiles(telescope="erass"), proj_temp)
            self.assertEqual(src.get_proj_temp_profiles(ann_bounds, telescope="erass"), proj_temp)
            self.assertEqual(src.get_proj_temp_profiles(set_id=ero_ann.set_ident, telescope="erass"), proj_temp)

            self.assertEqual(src.get_3d_temp_profiles(telescope="erass"), temp_3d)
            self.assertEqual(src.get_3d_temp_profiles(ann_bounds, telescope="erass"), temp_3d)
            self.assertEqual(src.get_3d_temp_profiles(set_id=ero_ann.set_ident, telescope="erass"), temp_3d)

            self.assertEqual(src.get_proj_met_profiles(telescope="erass"), proj_met)
            self.assertEqual(src.get_proj_met_profiles(ann_bounds, telescope="erass"), proj_met)
            self.assertEqual(src.get_proj_met_profiles(set_id=ero_ann.set_ident, telescope="erass"), proj_met)

            self.assertEqual(src.get_apec_norm_profiles(telescope="erass"), apec_norm)
            self.assertEqual(src.get_apec_norm_profiles(ann_bounds, telescope="erass"), apec_norm)
            self.assertEqual(src.get_apec_norm_profiles(set_id=ero_ann.set_ident, telescope="erass"), apec_norm)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_get_density_profiles_sb_and_spec(self) -> None:
        """
        Test GalaxyCluster.get_density_profiles for both surface-brightness and spectral density methods.

        Tests individual and combined ObsID/instrument modes as well as method='spec' retrieval by outer_rad and set_id.
        """
        # Create an uncached XMM + eRASS test source and set up radial bins and synthetic density values
        src = get_test_source(["xmm", "erass"], shared=False, load_fits=False, multi_tile_erass=True)
        outer_rad = Quantity(500, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]

        rads = Quantity([50, 175, 375], "kpc")
        rads_err = Quantity([50, 75, 125], "kpc")
        deg_rads = src.convert_radius(rads, "deg")
        dens_vals = Quantity([1e-2, 5e-3, 1e-3], "1 / cm^3")
        dens_errs = Quantity([1e-3, 5e-4, 1e-4], "1 / cm^3")

        # Register parent surface brightness profiles across individual and combined ObsID/instrument modes
        sb_xmm_ind = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_ero_comb_inst = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_comb_obs = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )

        # Register surface-brightness-based ('onion' deprojection) 3D gas density profiles for each combination mode
        dens_xmm_ind = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                xmm_obs,
                "pn",
                "onion",
                sb_xmm_ind,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="xmm",
            ),
        )
        dens_ero_comb_inst = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                ero_obs,
                "combined",
                "onion",
                sb_ero_comb_inst,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )
        dens_ero_comb_obs = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                "combined",
                "tm1",
                "onion",
                sb_ero_comb_obs,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )
        dens_ero_comb = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                "onion",
                sb_ero_comb,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )

        # Also set up an AnnularSpectra set, an APECNormalisation1D profile, and a spectral-based ('spec') density
        #  profile
        ann_bounds = Quantity([0, 200, 500], "kpc")
        deg_bounds = src.convert_radius(ann_bounds, "deg")
        spec_rads = Quantity([100, 350], "kpc")
        spec_rads_err = Quantity([100, 150], "kpc")

        ero_specs = [
            TestSpectralRetrieval._make_synthetic_spectrum(
                src,
                "combined",
                "combined",
                ann_bounds[i + 1],
                inner_rad=ann_bounds[i],
                telescope="erass",
                annulus_ident=i,
                set_ident=44444,
            )
            for i in range(len(ann_bounds) - 1)
        ]
        ero_ann = AnnularSpectra(ero_specs)
        src.update_products(ero_ann, update_inv=False)

        apec_norm = self._register_profile(
            src,
            APECNormalisation1D(
                spec_rads,
                Quantity([1e-3, 5e-4], "cm^-5"),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                spec_rads_err,
                Quantity([1e-4, 5e-5], "cm^-5"),
                ero_ann.set_ident,
                ero_ann.storage_key,
                deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model="constant*tbabs*apec",
                fit_conf="default_test_fit_conf",
            ),
        )
        dens_spec = self._register_profile(
            src,
            GasDensity3D(
                spec_rads,
                Quantity([8e-3, 2e-3], "1 / cm^3"),
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                "spec",
                apec_norm,
                radii_err=spec_rads_err,
                values_err=Quantity([8e-4, 2e-4], "1 / cm^3"),
                associated_set_id=ero_ann.set_ident,
                set_storage_key=ero_ann.storage_key,
                deg_radii=deg_bounds,
                auto_save=False,
                telescope="erass",
                spec_model="constant*tbabs*apec",
                fit_conf="default_test_fit_conf",
            ),
        )

        # Verify retrieval of both surface-brightness-based and spectral-based density profiles across individual
        #  and combined ObsID/instrument modes
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Single ObsID and single instrument: (obs, inst) and explicit obs_id=None, inst=None
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=xmm_obs, inst="pn", psf_corr=False, telescope="xmm"
                ),
                dens_xmm_ind,
            )
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=None, inst=None, psf_corr=False, telescope="xmm"
                ),
                dens_xmm_ind,
            )

            # Single ObsID and combined instruments: (obs, "combined")
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=ero_obs, inst="combined", psf_corr=False, telescope="erass"
                ),
                dens_ero_comb_inst,
            )

            # Combined ObsIDs and single instrument: ("combined", inst)
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id="combined", inst="tm1", psf_corr=False, telescope="erass"
                ),
                dens_ero_comb_obs,
            )

            # Combined ObsIDs and combined instruments: ("combined", "combined") and default arguments
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id="combined", inst="combined", psf_corr=False, telescope="erass"
                ),
                dens_ero_comb,
            )
            self.assertEqual(
                src.get_density_profiles(outer_rad, method="onion", psf_corr=False, telescope="erass"),
                dens_ero_comb,
            )

            # Spectral density method
            self.assertEqual(
                src.get_density_profiles(radii=ann_bounds, method="spec", telescope="erass"),
                dens_spec,
            )
            self.assertEqual(
                src.get_density_profiles(set_id=ero_ann.set_ident, method="spec", telescope="erass"),
                dens_spec,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    def test_get_entropy_and_hydrostatic_mass_profiles(self) -> None:
        """
        Test GalaxyCluster.get_entropy_profiles and get_hydrostatic_mass_profiles.

        Verifies both unfiltered retrieval and retrieval filtered by temp_prof, dens_prof, model names, and radii.
        """
        # Create an uncached XMM test source and define radial bins for the 3D temperature, density, entropy,
        #  and hydrostatic mass profiles
        src = get_test_source("xmm", shared=False, load_fits=False)
        outer_rad = Quantity(500, "kpc")

        ann_bounds = Quantity([0, 100, 250, 500], "kpc")
        deg_bounds = src.convert_radius(ann_bounds, "deg")
        prof_rads = Quantity([50, 175, 375], "kpc")
        prof_rads_err = Quantity([50, 75, 125], "kpc")
        deg_prof_rads = src.convert_radius(prof_rads, "deg")

        # Construct parametric 1D temperature and density models with synthetic MCMC posterior parameter distributions
        num_samples = 200
        rng = np.random.default_rng(42)

        temp_model = SimpleVikhlininTemperature1D(
            x_unit="kpc",
            y_unit="keV",
            cust_start_pars=[
                Quantity(50.0, "kpc"),
                Quantity(1.0, ""),
                Quantity(3.0, "keV"),
                Quantity(6.0, "keV"),
                Quantity(200.0, "kpc"),
                Quantity(1.0, ""),
            ],
        )
        temp_model.par_dists = [
            Quantity(rng.normal(p.value, max(abs(p.value) * 1e-4, 1e-6), num_samples), p.unit)
            for p in temp_model.model_pars
        ]
        temp_model.success = True
        temp_model.fit_method = "mcmc"

        dens_model = KingProfile1D(
            x_unit="kpc",
            y_unit="1/cm^3",
            cust_start_pars=[
                Quantity(0.5, ""),
                Quantity(150.0, "kpc"),
                Quantity(1e-2, "1/cm^3"),
            ],
        )
        dens_model.par_dists = [
            Quantity(rng.normal(p.value, max(abs(p.value) * 1e-4, 1e-6), num_samples), p.unit)
            for p in dens_model.model_pars
        ]
        dens_model.success = True
        dens_model.fit_method = "mcmc"

        # Build and register the parent GasTemperature3D and GasDensity3D profiles with their fitted parametric models
        temp_3d = GasTemperature3D(
            prof_rads,
            Quantity([5.0, 4.2, 3.2], "keV"),
            src.ra_dec,
            src.name,
            "combined",
            "combined",
            prof_rads_err,
            Quantity([0.3, 0.3, 0.4], "keV"),
            55555,
            "fake_set_key",
            deg_bounds,
            auto_save=False,
            telescope="xmm",
            spec_model="constant*tbabs*apec",
            fit_conf="default_test_fit_conf",
        )
        temp_3d.add_model_fit(temp_model, "mcmc")
        self._register_profile(src, temp_3d)

        sb_comb = self._register_profile(
            src,
            self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="xmm"),
        )
        dens_3d = GasDensity3D(
            prof_rads,
            Quantity([1.2e-2, 4.0e-3, 1.0e-3], "1 / cm^3"),
            src.ra_dec,
            src.name,
            "combined",
            "combined",
            "onion",
            sb_comb,
            radii_err=prof_rads_err,
            values_err=Quantity([1e-3, 4e-4, 1e-4], "1 / cm^3"),
            deg_radii=deg_prof_rads,
            auto_save=False,
            telescope="xmm",
        )
        dens_3d.add_model_fit(dens_model, "mcmc")
        self._register_profile(src, dens_3d)

        # Construct and register SpecificEntropy and HydrostaticMass profiles derived from the 3D temperature and
        #  density
        entropy_prof = self._register_profile(
            src,
            SpecificEntropy(
                temp_3d,
                dens_3d,
                "simple_vikhlinin_temp",
                "king",
                prof_rads,
                prof_rads_err,
                deg_prof_rads,
                fit_method="mcmc",
                num_samples=num_samples,
                show_warn=False,
                progress=False,
                auto_save=False,
                telescope="xmm",
            ),
        )
        mass_prof = self._register_profile(
            src,
            HydrostaticMass(
                temp_3d,
                dens_3d,
                "simple_vikhlinin_temp",
                "king",
                prof_rads,
                prof_rads_err,
                deg_prof_rads,
                fit_method="mcmc",
                num_samples=num_samples,
                show_warn=False,
                progress=False,
                auto_save=False,
                telescope="xmm",
            ),
        )

        # Verify both unfiltered and filtered retrieval of the entropy and hydrostatic mass profiles
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Unfiltered retrievals
            self.assertEqual(src.get_entropy_profiles(telescope="xmm"), entropy_prof)
            self.assertEqual(src.get_hydrostatic_mass_profiles(telescope="xmm"), mass_prof)

            # Filtered retrievals matching the exact stored parameters
            self.assertEqual(
                src.get_entropy_profiles(
                    temp_prof=temp_3d,
                    dens_prof=dens_3d,
                    temp_model_name="simple_vikhlinin_temp",
                    dens_model_name="king",
                    radii=prof_rads,
                    telescope="xmm",
                ),
                entropy_prof,
            )
            self.assertEqual(
                src.get_hydrostatic_mass_profiles(
                    temp_prof=temp_3d,
                    dens_prof=dens_3d,
                    temp_model_name="simple_vikhlinin_temp",
                    dens_model_name="king",
                    radii=prof_rads,
                    telescope="xmm",
                ),
                mass_prof,
            )

            # Mismatched filter arguments should raise NoProductAvailableError
            with self.assertRaises(NoProductAvailableError):
                src.get_entropy_profiles(temp_model_name="vikhlinin_temp", telescope="xmm")

            with self.assertRaises(NoProductAvailableError):
                src.get_hydrostatic_mass_profiles(dens_model_name="double_king", telescope="xmm")

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_profile_retrieval(self) -> None:
        """Test Chandra profile retrieval for individual and combined observations."""
        # Set up an uncached Chandra source and register individual ACIS and combined surface brightness profiles
        src = get_test_source("chandra", shared=False, load_fits=False)
        outer_rad = Quantity(500, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(7.0, "keV")
        chandra_obs = src.obs_ids["chandra"][0]

        sb_ind = self._register_profile(
            src, self._make_sb_profile(src, chandra_obs, "acis", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi)
        )
        sb_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi)
        )

        # Verify Chandra profile retrieval via get_profiles and get_combined_profiles without warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(
                src.get_profiles("brightness", obs_id=chandra_obs, inst="acis", telescope="chandra"),
                sb_ind,
            )
            self.assertEqual(src.get_combined_profiles("brightness", telescope="chandra"), sb_comb)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_profile_expected_failures(self) -> None:
        """Test that invalid profile types, missing profiles, and unassociated telescopes raise expected exceptions."""
        # Create an XMM-only test source with no registered profiles
        src = get_test_source("xmm", shared=False, load_fits=False)

        # Passing an unrecognized profile type should emit a warning naming the profile type and raise
        #  NoProductAvailableError
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(NoProductAvailableError):
                src.get_profiles("nonexistent_profile_kind", telescope="xmm")
        warn_msgs = [str(w.message) for w in caught]
        self.assertTrue(
            any("nonexistent_profile_kind_profile is not a recognized profile type" in m for m in warn_msgs),
            f"Expected unrecognized profile type warning with profile name, got: {warn_msgs}",
        )

        # Requesting missing profiles across all profile getters should raise NoProductAvailableError
        with self.assertRaises(NoProductAvailableError):
            src.get_profiles("brightness", telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_profiles("brightness", telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_1d_brightness_profile(Quantity(500, "kpc"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_density_profiles(Quantity(500, "kpc"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_entropy_profiles(telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_hydrostatic_mass_profiles(telescope="xmm")

        # Requesting profiles for an unassociated telescope should raise NotAssociatedError
        with self.assertRaises(NotAssociatedError):
            src.get_profiles("brightness", telescope="erass")


if __name__ == "__main__":
    unittest.main()
