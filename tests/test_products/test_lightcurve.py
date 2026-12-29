"""Regression tests for aggregate light curves with multiple observations in a time chunk."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from astropy.units import Quantity

from xga.products.lightcurve import AggregateLightCurve, LightCurve


class TestAggregateLightCurve(unittest.TestCase):
    """Exercise retrieval without reading observation files."""

    def setUp(self) -> None:
        """Two observations share chunk zero and a third occupies chunk one."""
        self.aggregate = AggregateLightCurve.__new__(AggregateLightCurve)
        self.aggregate._time_chunk_ids = np.array([0, 1])
        self.aggregate._rel_obs = {"xmm": {}}
        self.aggregate._component_products = {"xmm": {}}
        for index, chunk in enumerate([0, 0, 1]):
            curve = Mock(spec=LightCurve)
            curve.src_gti = Quantity([[index, index + 0.5]], "s")
            curve.bck_gti = Quantity([[index, index + 0.25]], "s")
            curve.get_data.return_value = (
                Quantity([index + 1], "ct/s"),
                Quantity([index + 0.1], "ct/s"),
                Quantity([index], "s"),
            )
            self.aggregate._rel_obs["xmm"][str(index)] = ["pn"]
            self.aggregate._component_products["xmm"][str(index)] = {"pn": {chunk: curve}}
        selection = patch.object(self.aggregate, "time_chunk_ids_within_interval", return_value=np.array([0, 1]))
        selection.start()
        self.addCleanup(selection.stop)

    def test_get_data(self) -> None:
        """Count rates, errors and times have a chunk ID for each sample."""
        rates, errors, times, chunks = self.aggregate.get_data()
        np.testing.assert_allclose(rates.value, [1, 2, 3])
        np.testing.assert_allclose(errors.value, [0.1, 1.1, 2.1])
        np.testing.assert_allclose(times.value, [0, 1, 2])
        np.testing.assert_array_equal(chunks, [0, 0, 1])

    def test_get_gtis(self) -> None:
        """Source and background intervals include every observation."""
        for getter, duration in [(self.aggregate.get_src_gtis, 0.5), (self.aggregate.get_bck_gtis, 0.25)]:
            with self.subTest(getter=getter):
                intervals, chunks = getter()
                np.testing.assert_allclose(intervals.value, [[i, i + duration] for i in range(3)])
                np.testing.assert_array_equal(chunks, [0, 0, 1])
