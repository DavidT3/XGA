#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/5/26, 12:38 PM. Copyright (c) The Contributors.
"""Tests for XGA's SAS light curve generation wrapper functions."""

import unittest

from xga.exceptions import NoProductAvailableError
from xga.generate.sas.lightcurve import evselect_lightcurve
from xga.products.lightcurve import LightCurve

from .. import get_test_source
from ..utils import require_sas


class TestSasLcFuncs(unittest.TestCase):
    """Test cases for the XMM SAS light curve generation functions."""

    @classmethod
    def setUpClass(cls) -> None:
        """Set up the XMM test source required for the SAS light curve generation tests."""
        cls.src = get_test_source("xmm")

    @require_sas
    def test_evselect_lightcurve(self) -> None:
        """Testing evselect_lightcurve generation."""
        evselect_lightcurve(self.src, "r500")

        try:
            lc = self.src.get_lightcurves("r500", telescope="xmm")
        except NoProductAvailableError:
            self.fail("NoProductAvailableError raised.")

        if isinstance(lc, list):
            for cur_lc in lc:
                assert isinstance(cur_lc, LightCurve)
                assert cur_lc.telescope == "xmm"
        else:
            assert isinstance(lc, LightCurve)
            assert lc.telescope == "xmm"
