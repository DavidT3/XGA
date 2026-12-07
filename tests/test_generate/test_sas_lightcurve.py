#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/5/26, 12:45 PM. Copyright (c) The Contributors.
"""Tests for XGA's SAS light curve generation wrapper functions and resulting LightCurve views."""

import unittest

import matplotlib.pyplot as plt

from xga.exceptions import NoProductAvailableError
from xga.generate.sas.lightcurve import evselect_lightcurve
from xga.products.lightcurve import LightCurve

from .. import get_test_source
from ..utils import require_sas
from . import check_lightcurve_and_aggregate_views


class TestSasLcFuncs(unittest.TestCase):
    """Test cases for the XMM SAS light curve generation functions."""

    @classmethod
    def setUpClass(cls) -> None:
        """Set up the XMM test source required for the SAS light curve generation tests."""
        cls.src = get_test_source("xmm")

    def tearDown(self) -> None:
        """Close any open matplotlib figures after each test."""
        plt.close("all")

    @require_sas
    def test_evselect_lightcurve(self) -> None:
        """Testing evselect_lightcurve generation and resulting LightCurve and AggregateLightCurve views."""
        # Generate XMM light curves within r500 in the default 0.5-2.0 keV energy band
        evselect_lightcurve(self.src, "r500")

        try:
            lc = self.src.get_lightcurves("r500", telescope="xmm")
        except NoProductAvailableError:
            self.fail("NoProductAvailableError raised.")

        if isinstance(lc, list):
            for cur_lc in lc:
                assert isinstance(cur_lc, LightCurve)
                assert cur_lc.telescope == "xmm"
            lcs = lc
        else:
            assert isinstance(lc, LightCurve)
            assert lc.telescope == "xmm"
            lcs = [lc]

        # Verify LightCurve.get_view and AggregateLightCurve.get_view on the generated XMM light curves
        check_lightcurve_and_aggregate_views(self, lcs, "xmm")
