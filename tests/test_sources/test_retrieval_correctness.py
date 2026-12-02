#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/1/26, 5:14 PM. Copyright (c) The Contributors.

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

from .. import SRC_INFO, get_test_source
from ..utils import require_ciao, require_esass, require_sas

_COMBINED_WARN_SUBSTR = "A request for a combined ObsID product"
_P = TypeVar("_P", bound=BaseProfile1D)


def _make_fresh_cluster(
    telescope: str | list[str] | None = None,
    multi_tile_erass: bool = True,
) -> GalaxyCluster:
    """
    Create an uncached GalaxyCluster test instance without mutating shared test fixtures.

    :param str/list[str]/None telescope: The telescope(s) to associate with the cluster.
    :param bool multi_tile_erass: If True, pass a 3.6 deg eRASS search distance so 3 sky tiles are loaded;
        if False, use the default search distance so only 1 sky tile is loaded.
    :return: A fresh GalaxyCluster instance.
    :rtype: GalaxyCluster
    """
    uses_erass = telescope is None or telescope == "erass" or (isinstance(telescope, list) and "erass" in telescope)
    search_dist = {"erass": Quantity(3.6, "deg")} if (multi_tile_erass and uses_erass) else None
    return GalaxyCluster(
        float(SRC_INFO["ra"]),
        float(SRC_INFO["dec"]),
        float(SRC_INFO["z"]),
        r500=Quantity(500, "kpc"),
        name=str(SRC_INFO["name"]),
        use_peak=False,
        telescope=telescope,
        search_distance=search_dist,
        load_profiles=False,
        load_fits=False,
    )


def _assert_no_combined_prefix_warnings(
    test_case: unittest.TestCase,
    caught_warnings: list[warnings.WarningMessage],
) -> None:
    """
    Assert that no combined_ prefix warning was emitted during a product retrieval call.

    :param unittest.TestCase test_case: The active unittest.TestCase instance.
    :param list[warnings.WarningMessage] caught_warnings: Recorded warnings from warnings.catch_warnings(record=True).
    """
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
        src = get_test_source("xmm")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evselect_image(src, lo, hi)
        emosaic(src, "image", lo, hi)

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

        if not isinstance(imgs, list):
            imgs = [imgs]
        for im in imgs:
            self.assertNotEqual(im.instrument, "combined")
            self.assertNotEqual(im.obs_id, "combined")

        self.assertIsInstance(comb_img, Image)
        self.assertEqual(comb_img.obs_id, "combined")
        self.assertEqual(comb_img.instrument, "combined")
        self.assertEqual(direct_comb_img, comb_img)
        _assert_no_combined_prefix_warnings(self, caught)

    @require_esass
    def test_erass_multi_tile_real_image_retrieval(self) -> None:
        """Test real eRASS image retrieval when 3 sky tiles are loaded."""
        src = get_test_source("erass")
        self.assertGreater(len(src.obs_ids["erass"]), 1)

        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evtool_image(src, lo, hi, combine_obs=False)
        combine_phot_prod(src, "image", lo, hi)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Per-skytile eRASS event lists have instrument='combined' (Quadrant (b))
            imgs = src.get_images(inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            comb_img = src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass")
            direct_comb_img = src.get_images(
                obs_id="combined",
                inst="combined",
                lo_en=lo,
                hi_en=hi,
                telescope="erass",
            )

        self.assertIsInstance(imgs, list)
        assert isinstance(imgs, list)
        self.assertEqual(len(imgs), len(src.obs_ids["erass"]))
        for im in imgs:
            self.assertNotEqual(im.obs_id, "combined")
            self.assertEqual(im.instrument, "combined")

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
        src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)
        self.assertEqual(len(src.obs_ids["erass"]), 1)
        single_obs = src.obs_ids["erass"][0]

        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        evtool_image(src, lo, hi, combine_obs=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tile_img = src.get_images(obs_id=single_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            all_tile_imgs = src.get_images(inst="combined", lo_en=lo, hi_en=hi, telescope="erass")
            with self.assertRaises(NoProductAvailableError):
                src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass")

        self.assertIsInstance(tile_img, Image)
        self.assertEqual(tile_img.obs_id, single_obs)
        self.assertEqual(tile_img.instrument, "combined")
        self.assertEqual(all_tile_imgs, tile_img)
        _assert_no_combined_prefix_warnings(self, caught)

    def test_synthetic_photometric_quadrants_and_no_warnings(self) -> None:
        """
        Test synthetic Image, ExpMap, and RateMap retrieval across all four (obs_id, inst) quadrants.

        Verifies both multi-tile (3 sky tiles) and single-tile (1 sky tile) eROSITA configurations alongside XMM,
        and asserts that no combined_ prefix warnings are emitted.
        """
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        single_ero_src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)

        lo, hi = Quantity(1.1, "keV"), Quantity(2.3, "keV")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        # Quadrant (a): (obs, inst)
        xmm_a = self._make_phot_triplet(xmm_obs, "pn", lo, hi, "xmm", "qa")
        ero_a = self._make_phot_triplet(ero_obs, "tm1", lo, hi, "erass", "qa")
        # Quadrant (b): (obs, "combined")
        xmm_b = self._make_phot_triplet(xmm_obs, "combined", lo, hi, "xmm", "qb")
        ero_b = self._make_phot_triplet(ero_obs, "combined", lo, hi, "erass", "qb")
        single_ero_b = self._make_phot_triplet(single_ero_obs, "combined", lo, hi, "erass", "single_qb")
        # Quadrant (c): ("combined", inst)
        ero_c = self._make_phot_triplet("combined", "tm1", lo, hi, "erass", "qc")
        # Quadrant (d): ("combined", "combined")
        xmm_d = self._make_phot_triplet("combined", "combined", lo, hi, "xmm", "qd")
        ero_d = self._make_phot_triplet("combined", "combined", lo, hi, "erass", "qd")
        single_ero_d = self._make_phot_triplet("combined", "combined", lo, hi, "erass", "single_qd")

        for triplet in (xmm_a, ero_a, xmm_b, ero_b, ero_c, xmm_d, ero_d):
            for prod in triplet:
                src.update_products(prod, update_inv=False)

        for triplet in (single_ero_b, single_ero_d):
            for prod in triplet:
                single_ero_src.update_products(prod, update_inv=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Quadrant (a) retrievals
            self.assertEqual(src.get_images(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_a[0])
            self.assertEqual(src.get_expmaps(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_a[1])
            self.assertEqual(src.get_ratemaps(xmm_obs, "pn", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_a[2])
            self.assertEqual(src.get_images(ero_obs, "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_a[0])

            # Quadrant (b) retrievals: (obs, "combined")
            self.assertEqual(src.get_images(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_b[0])
            self.assertEqual(src.get_expmaps(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_b[1])
            self.assertEqual(src.get_ratemaps(xmm_obs, "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_b[2])
            self.assertEqual(src.get_images(ero_obs, "combined", lo_en=lo, hi_en=hi, telescope="erass"), ero_b[0])
            self.assertEqual(
                single_ero_src.get_images(single_ero_obs, "combined", lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_b[0],
            )

            # Quadrant (c) retrievals: ("combined", inst)
            self.assertEqual(src.get_images("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_c[0])
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_c[0])
            self.assertEqual(src.get_expmaps("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_c[1])
            self.assertEqual(src.get_combined_expmaps(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_c[1])
            self.assertEqual(src.get_ratemaps("combined", "tm1", lo_en=lo, hi_en=hi, telescope="erass"), ero_c[2])
            self.assertEqual(src.get_combined_ratemaps(lo_en=lo, hi_en=hi, inst="tm1", telescope="erass"), ero_c[2])

            # Quadrant (d) retrievals: ("combined", "combined") via both get_* and get_combined_*
            self.assertEqual(src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[0])
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[0])
            self.assertEqual(src.get_expmaps("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[1])
            self.assertEqual(src.get_combined_expmaps(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[1])
            self.assertEqual(src.get_ratemaps("combined", "combined", lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[2])
            self.assertEqual(src.get_combined_ratemaps(lo_en=lo, hi_en=hi, telescope="xmm"), xmm_d[2])

            self.assertEqual(src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="erass"), ero_d[0])
            self.assertEqual(src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass"), ero_d[0])
            self.assertEqual(
                single_ero_src.get_images("combined", "combined", lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_d[0],
            )
            self.assertEqual(
                single_ero_src.get_combined_images(lo_en=lo, hi_en=hi, telescope="erass"),
                single_ero_d[0],
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_photometric_retrieval(self) -> None:
        """Test Chandra photometric product retrieval for individual and combined observations."""
        src = _make_fresh_cluster(telescope="chandra")
        lo, hi = Quantity(0.5, "keV"), Quantity(7.0, "keV")
        chandra_obs = src.obs_ids["chandra"][0]

        ind_triplet = self._make_phot_triplet(chandra_obs, "acis", lo, hi, "chandra", "ind")
        comb_triplet = self._make_phot_triplet("combined", "combined", lo, hi, "chandra", "comb")
        for prod in (*ind_triplet, *comb_triplet):
            src.update_products(prod, update_inv=False)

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
        src = _make_fresh_cluster(telescope="xmm")
        lo_missing, hi_missing = Quantity(3.3, "keV"), Quantity(4.4, "keV")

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
        inn_deg = src.convert_radius(inner_rad, "deg")
        out_deg = src.convert_radius(outer_rad, "deg")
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
        src = get_test_source("all")
        if "erass" not in src.obs_ids or len(src.obs_ids.get("erass", [])) <= 1:
            self.skipTest("Need multi-obs eRASS data for disambiguation test")

        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=False, combine_obs=True)
        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=True, combine_obs=True)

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
        src = get_test_source("all")
        if "erass" not in src.obs_ids or len(src.obs_ids.get("erass", [])) <= 1:
            self.skipTest("Need multi-obs eRASS data")

        srctool_spectrum(src, Quantity(500, "kpc"), combine_tm=True, combine_obs=True)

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

        if not isinstance(spec_direct, list):
            self.assertEqual(spec_direct.path, spec_wrapper.path)
        else:
            self.assertEqual(len(spec_direct), len(spec_wrapper))
        _assert_no_combined_prefix_warnings(self, caught)

    def test_synthetic_spectra_quadrants_single_and_multi_tile(self) -> None:
        """Test synthetic Spectrum retrieval across all 4 quadrants for XMM and 1-tile / 3-tile eRASS."""
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        single_ero_src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)

        outer_rad = Quantity(420, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        sp_xmm_a = self._make_synthetic_spectrum(src, xmm_obs, "pn", outer_rad, telescope="xmm")
        sp_xmm_d = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="xmm")
        sp_ero_a = self._make_synthetic_spectrum(src, ero_obs, "tm1", outer_rad, telescope="erass")
        sp_ero_b = self._make_synthetic_spectrum(src, ero_obs, "combined", outer_rad, telescope="erass")
        sp_ero_c = self._make_synthetic_spectrum(src, "combined", "tm1", outer_rad, telescope="erass")
        sp_ero_d = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="erass")

        sp_single_b = self._make_synthetic_spectrum(
            single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"
        )
        sp_single_d = self._make_synthetic_spectrum(
            single_ero_src, "combined", "combined", outer_rad, telescope="erass"
        )

        for sp in (sp_xmm_a, sp_xmm_d, sp_ero_a, sp_ero_b, sp_ero_c, sp_ero_d):
            src.update_products(sp, update_inv=False)

        for sp in (sp_single_b, sp_single_d):
            single_ero_src.update_products(sp, update_inv=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_spectra(outer_rad, obs_id=xmm_obs, inst="pn", telescope="xmm"), sp_xmm_a)
            self.assertEqual(src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="xmm"), sp_xmm_d)
            with self.assertRaises(NotImplementedError):
                src.get_combined_spectra(outer_rad, inst="combined", telescope="xmm")

            self.assertEqual(src.get_spectra(outer_rad, obs_id=ero_obs, inst="tm1", telescope="erass"), sp_ero_a)
            self.assertEqual(src.get_spectra(outer_rad, obs_id=ero_obs, inst="combined", telescope="erass"), sp_ero_b)
            self.assertEqual(src.get_spectra(outer_rad, obs_id="combined", inst="tm1", telescope="erass"), sp_ero_c)
            self.assertEqual(src.get_combined_spectra(outer_rad, inst="tm1", telescope="erass"), sp_ero_c)
            self.assertEqual(
                src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="erass"), sp_ero_d
            )
            self.assertEqual(src.get_combined_spectra(outer_rad, inst="combined", telescope="erass"), sp_ero_d)

            # Single-tile eRASS: Quadrant (b) vs Quadrant (d)
            self.assertEqual(
                single_ero_src.get_spectra(outer_rad, obs_id=single_ero_obs, inst="combined", telescope="erass"),
                sp_single_b,
            )
            self.assertEqual(
                single_ero_src.get_spectra(outer_rad, obs_id="combined", inst="combined", telescope="erass"),
                sp_single_d,
            )
            self.assertEqual(
                single_ero_src.get_combined_spectra(outer_rad, inst="combined", telescope="erass"),
                sp_single_d,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_spectra_retrieval(self) -> None:
        """Test Chandra individual and combined spectrum retrieval."""
        src = _make_fresh_cluster(telescope="chandra")
        outer_rad = Quantity(400, "kpc")
        chandra_obs = src.obs_ids["chandra"][0]

        sp_ind = self._make_synthetic_spectrum(src, chandra_obs, "acis", outer_rad, telescope="chandra")
        sp_comb = self._make_synthetic_spectrum(src, "combined", "combined", outer_rad, telescope="chandra")
        src.update_products(sp_ind, update_inv=False)
        src.update_products(sp_comb, update_inv=False)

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
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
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

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(src.get_annular_spectra(radii=rads, telescope="xmm"), xmm_ann)
            self.assertEqual(src.get_annular_spectra(set_id=xmm_ann.set_ident, telescope="xmm"), xmm_ann)
            self.assertEqual(src.get_annular_spectra(radii=rads, telescope="erass"), ero_ann)
            self.assertEqual(src.get_annular_spectra(set_id=ero_ann.set_ident, telescope="erass"), ero_ann)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_spectral_expected_failures(self) -> None:
        """Test that missing spectra/annular spectra and unassociated telescopes raise expected exceptions."""
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=False)

        with self.assertRaises(NoProductAvailableError):
            src.get_spectra(Quantity(999, "kpc"), telescope="xmm")

        with self.assertRaises(NotImplementedError):
            src.get_combined_spectra(Quantity(999, "kpc"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_spectra(Quantity(999, "kpc"), telescope="erass")

        with self.assertRaises(NoProductAvailableError):
            src.get_annular_spectra(set_id=999999, telescope="xmm")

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
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        single_ero_src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)

        outer_rad = Quantity(333, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        time_bin = Quantity(50, "s")

        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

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
        lc_ero_a = self._make_synthetic_lightcurve(
            src, ero_obs, "tm1", outer_rad, telescope="erass", lo_en=lo, hi_en=hi, time_bin=time_bin, pattern_expr="15"
        )
        lc_ero_b = self._make_synthetic_lightcurve(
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
        lc_ero_c = self._make_synthetic_lightcurve(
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
        lc_ero_d = self._make_synthetic_lightcurve(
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
        lc_single_b = self._make_synthetic_lightcurve(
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
        lc_single_d = self._make_synthetic_lightcurve(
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

        for lc in (lc_xmm_pn, lc_xmm_comb, lc_ero_a, lc_ero_b, lc_ero_c, lc_ero_d):
            src.update_products(lc, update_inv=False)

        for lc in (lc_single_b, lc_single_d):
            single_ero_src.update_products(lc, update_inv=False)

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
                lc_ero_a,
            )
            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id=ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_b,
            )
            self.assertEqual(
                src.get_lightcurves(outer_rad, obs_id="combined", inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_c,
            )
            self.assertEqual(
                src.get_combined_lightcurves(outer_rad, inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_c,
            )
            self.assertEqual(
                src.get_lightcurves(
                    outer_rad, obs_id="combined", inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_ero_d,
            )
            self.assertEqual(
                src.get_combined_lightcurves(outer_rad, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"),
                lc_ero_d,
            )

            self.assertEqual(
                single_ero_src.get_lightcurves(
                    outer_rad, obs_id=single_ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_single_b,
            )
            self.assertEqual(
                single_ero_src.get_combined_lightcurves(
                    outer_rad, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                lc_single_d,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    @require_ciao
    def test_chandra_lightcurve_retrieval(self) -> None:
        """Test Chandra light curve retrieval for individual and combined observations."""
        src = _make_fresh_cluster(telescope="chandra")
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
        src = _make_fresh_cluster(telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_lightcurves(Quantity(500, "kpc"), time_bin_size=Quantity(999, "s"), telescope="xmm")

        with self.assertRaises(NoProductAvailableError):
            src.get_combined_lightcurves(Quantity(500, "kpc"), pattern={"combined": "<=4"}, telescope="xmm")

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
        for prof in self._created_profiles:
            if hasattr(prof, "save_path") and os.path.exists(prof.save_path):
                os.remove(prof.save_path)

    def _register_profile(self, src: GalaxyCluster, prof: _P) -> _P:
        """Store a profile on src and track it for cleanup in tearDown."""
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

    def test_get_profiles_and_get_combined_profiles_quadrants(self) -> None:
        """Test BaseSource.get_profiles and get_combined_profiles across all 4 quadrants."""
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        single_ero_src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)

        outer_rad = Quantity(500, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        sb_xmm_a = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_xmm_d = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="xmm")
        )
        sb_ero_a = self._register_profile(src, self._make_sb_profile(src, ero_obs, "tm1", outer_rad, telescope="erass"))
        sb_ero_b = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_c = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_d = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )

        sb_single_b = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"),
        )
        sb_single_d = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, "combined", "combined", outer_rad, telescope="erass"),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Quadrant (a): (obs, inst)
            self.assertEqual(src.get_profiles("brightness", obs_id=xmm_obs, inst="pn", telescope="xmm"), sb_xmm_a)
            self.assertEqual(src.get_profiles("brightness", obs_id=ero_obs, inst="tm1", telescope="erass"), sb_ero_a)

            # Quadrant (b): (obs, "combined")
            self.assertEqual(
                src.get_profiles("brightness", obs_id=ero_obs, inst="combined", telescope="erass"),
                sb_ero_b,
            )
            self.assertEqual(
                single_ero_src.get_profiles("brightness", obs_id=single_ero_obs, inst="combined", telescope="erass"),
                sb_single_b,
            )

            # Quadrant (c): ("combined", inst)
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="tm1", telescope="erass"),
                sb_ero_c,
            )
            self.assertEqual(src.get_combined_profiles("brightness", inst="tm1", telescope="erass"), sb_ero_c)

            # Quadrant (d): ("combined", "combined")
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="xmm"),
                sb_xmm_d,
            )
            self.assertEqual(src.get_combined_profiles("brightness", telescope="xmm"), sb_xmm_d)
            self.assertEqual(
                src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="erass"),
                sb_ero_d,
            )
            self.assertEqual(src.get_combined_profiles("brightness", telescope="erass"), sb_ero_d)
            self.assertEqual(
                single_ero_src.get_profiles("brightness", obs_id="combined", inst="combined", telescope="erass"),
                sb_single_d,
            )
            self.assertEqual(single_ero_src.get_combined_profiles("brightness", telescope="erass"), sb_single_d)

        _assert_no_combined_prefix_warnings(self, caught)

    def test_get_1d_brightness_profile_quadrants(self) -> None:
        """Test ExtendedSource.get_1d_brightness_profile across all 4 (obs_id, inst) quadrants."""
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        single_ero_src = _make_fresh_cluster(telescope="erass", multi_tile_erass=False)

        outer_rad = Quantity(500, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(2.0, "keV")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]
        single_ero_obs = single_ero_src.obs_ids["erass"][0]

        sb_xmm_a = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_xmm_d = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="xmm")
        )
        sb_ero_b = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_c = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_d = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )
        sb_single_b = self._register_profile(
            single_ero_src,
            self._make_sb_profile(single_ero_src, single_ero_obs, "combined", outer_rad, telescope="erass"),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Quadrant (a), including explicit obs_id=None, inst=None (non-combined real instruments only)
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id=xmm_obs, inst="pn", lo_en=lo, hi_en=hi, telescope="xmm"
                ),
                sb_xmm_a,
            )
            self.assertEqual(
                src.get_1d_brightness_profile(outer_rad, obs_id=None, inst=None, lo_en=lo, hi_en=hi, telescope="xmm"),
                sb_xmm_a,
            )

            # Quadrant (b): (obs, "combined")
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id=ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_b,
            )
            self.assertEqual(
                single_ero_src.get_1d_brightness_profile(
                    outer_rad, obs_id=single_ero_obs, inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_single_b,
            )

            # Quadrant (c): ("combined", inst)
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id="combined", inst="tm1", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_c,
            )

            # Quadrant (d): ("combined", "combined") and default (obs_id="combined", inst="combined")
            self.assertEqual(
                src.get_1d_brightness_profile(outer_rad, lo_en=lo, hi_en=hi, telescope="xmm"),
                sb_xmm_d,
            )
            self.assertEqual(
                src.get_1d_brightness_profile(
                    outer_rad, obs_id="combined", inst="combined", lo_en=lo, hi_en=hi, telescope="erass"
                ),
                sb_ero_d,
            )

        _assert_no_combined_prefix_warnings(self, caught)

    def test_spec_based_profile_getters(self) -> None:
        """
        Test GalaxyCluster spectral-profile getters (projected/3D temperature, metallicity, APEC normalisation).

        Verifies retrieval by outer_rad, radii, and set_id without combined_ prefix warnings.
        """
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        ann_bounds = Quantity([0, 200, 500], "kpc")
        deg_bounds = src.convert_radius(ann_bounds, "deg")
        prof_rads = Quantity([100, 350], "kpc")
        prof_rads_err = Quantity([100, 150], "kpc")

        # Register an eRASS AnnularSpectra set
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

        Tests all 4 (obs_id, inst) quadrants as well as method='spec' retrieval by outer_rad and set_id.
        """
        src = _make_fresh_cluster(telescope=["xmm", "erass"], multi_tile_erass=True)
        outer_rad = Quantity(500, "kpc")
        xmm_obs = src.obs_ids["xmm"][0]
        ero_obs = src.obs_ids["erass"][0]

        rads = Quantity([50, 175, 375], "kpc")
        rads_err = Quantity([50, 75, 125], "kpc")
        deg_rads = src.convert_radius(rads, "deg")
        dens_vals = Quantity([1e-2, 5e-3, 1e-3], "1 / cm^3")
        dens_errs = Quantity([1e-3, 5e-4, 1e-4], "1 / cm^3")

        sb_xmm_a = self._register_profile(src, self._make_sb_profile(src, xmm_obs, "pn", outer_rad, telescope="xmm"))
        sb_ero_b = self._register_profile(
            src, self._make_sb_profile(src, ero_obs, "combined", outer_rad, telescope="erass")
        )
        sb_ero_c = self._register_profile(
            src, self._make_sb_profile(src, "combined", "tm1", outer_rad, telescope="erass")
        )
        sb_ero_d = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="erass")
        )

        dens_xmm_a = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                xmm_obs,
                "pn",
                "onion",
                sb_xmm_a,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="xmm",
            ),
        )
        dens_ero_b = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                ero_obs,
                "combined",
                "onion",
                sb_ero_b,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )
        dens_ero_c = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                "combined",
                "tm1",
                "onion",
                sb_ero_c,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )
        dens_ero_d = self._register_profile(
            src,
            GasDensity3D(
                rads,
                dens_vals,
                src.ra_dec,
                src.name,
                "combined",
                "combined",
                "onion",
                sb_ero_d,
                radii_err=rads_err,
                values_err=dens_errs,
                deg_radii=deg_rads,
                auto_save=False,
                telescope="erass",
            ),
        )

        # Also set up a spectral-based density profile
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

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # Quadrant (a): (obs, inst) and explicit obs_id=None, inst=None (non-combined real instruments only)
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=xmm_obs, inst="pn", psf_corr=False, telescope="xmm"
                ),
                dens_xmm_a,
            )
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=None, inst=None, psf_corr=False, telescope="xmm"
                ),
                dens_xmm_a,
            )

            # Quadrant (b): (obs, "combined")
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id=ero_obs, inst="combined", psf_corr=False, telescope="erass"
                ),
                dens_ero_b,
            )

            # Quadrant (c): ("combined", inst)
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id="combined", inst="tm1", psf_corr=False, telescope="erass"
                ),
                dens_ero_c,
            )

            # Quadrant (d): ("combined", "combined") and default (obs_id="combined", inst="combined")
            self.assertEqual(
                src.get_density_profiles(
                    outer_rad, method="onion", obs_id="combined", inst="combined", psf_corr=False, telescope="erass"
                ),
                dens_ero_d,
            )
            self.assertEqual(
                src.get_density_profiles(outer_rad, method="onion", psf_corr=False, telescope="erass"),
                dens_ero_d,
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
        src = _make_fresh_cluster(telescope="xmm")
        outer_rad = Quantity(500, "kpc")

        ann_bounds = Quantity([0, 100, 250, 500], "kpc")
        deg_bounds = src.convert_radius(ann_bounds, "deg")
        prof_rads = Quantity([50, 175, 375], "kpc")
        prof_rads_err = Quantity([50, 75, 125], "kpc")
        deg_prof_rads = src.convert_radius(prof_rads, "deg")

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
        src = _make_fresh_cluster(telescope="chandra")
        outer_rad = Quantity(500, "kpc")
        lo, hi = Quantity(0.5, "keV"), Quantity(7.0, "keV")
        chandra_obs = src.obs_ids["chandra"][0]

        sb_ind = self._register_profile(
            src, self._make_sb_profile(src, chandra_obs, "acis", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi)
        )
        sb_comb = self._register_profile(
            src, self._make_sb_profile(src, "combined", "combined", outer_rad, telescope="chandra", lo_en=lo, hi_en=hi)
        )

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
        src = _make_fresh_cluster(telescope="xmm")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(NoProductAvailableError):
                src.get_profiles("nonexistent_profile_kind", telescope="xmm")
        warn_msgs = [str(w.message) for w in caught]
        self.assertTrue(
            any("nonexistent_profile_kind_profile is not a recognized profile type" in m for m in warn_msgs),
            f"Expected unrecognized profile type warning with profile name, got: {warn_msgs}",
        )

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

        with self.assertRaises(NotAssociatedError):
            src.get_profiles("brightness", telescope="erass")


if __name__ == "__main__":
    unittest.main()
