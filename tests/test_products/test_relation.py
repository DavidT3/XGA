#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/09/26, 2:00 PM. Copyright (c) The Contributors.

"""Tests for ODR model conversion, scaling relation fitting, and ScalingRelation products."""

import inspect
import unittest

import numpy as np
from astropy.units import Quantity

from xga.models import convert_to_odr_compatible
from xga.models.misc import power_law, straight_line
from xga.products.relation import ScalingRelation
from xga.relations.fit import scaling_relation_curve_fit, scaling_relation_odr


class TestConvertToODRCompatible(unittest.TestCase):
    """Test cases for converting standard XGA 1D model functions to ODR-compatible parameter signatures."""

    def test_power_law_conversion_signature_and_values(self) -> None:
        """Verify that convert_to_odr_compatible transforms power_law into f(x_values, beta) with identical outputs."""
        # Standard XGA scaling-relation model functions in xga.models.misc (such as power_law) take x_values as
        #  their first argument followed by individual scalar parameter arguments (e.g. slope, norm). The ODR
        #  converter dynamically builds an equivalent function taking the x data first and a single 1D parameter
        #  vector second, as required by odrpack.odr_fit
        odr_power_law = convert_to_odr_compatible(power_law)

        # Inspect the generated function's parameter names to confirm it was constructed with the expected
        #  two-argument (data, par) signature rather than the original three-argument signature
        sig_params = list(inspect.signature(odr_power_law).parameters.keys())
        self.assertEqual(sig_params, ["x_values", "β"])

        # Evaluate both the converted function and the original power_law across both a 1D numpy array and a
        #  single scalar x value to ensure the rewritten function body indexes the parameter vector in the exact
        #  same order as the original positional parameter arguments
        test_pars = np.array([1.5, 2.3])
        test_x = np.linspace(0.5, 10.0, 20)
        np.testing.assert_allclose(odr_power_law(test_x, test_pars), power_law(test_x, *test_pars))
        self.assertAlmostEqual(float(odr_power_law(5.0, test_pars)), float(power_law(5.0, *test_pars)))

    def test_straight_line_custom_arg_names(self) -> None:
        """Verify that convert_to_odr_compatible respects custom parameter and data argument names."""
        # Convert straight_line(x_values, grad, intercept) while overriding both the parameter-vector argument
        #  name and the independent-variable argument name to verify custom name substitution in the source
        #  rewrite
        odr_line = convert_to_odr_compatible(straight_line, new_par_name="beta", new_data_name="x")

        # Check that the custom data and parameter argument names are reflected in the dynamic function signature
        sig_params = list(inspect.signature(odr_line).parameters.keys())
        self.assertEqual(sig_params, ["x", "beta"])

        # Confirm the converted linear model evaluates to the exact same values as straight_line across negative,
        #  zero, and positive x inputs
        test_pars = np.array([2.75, -1.2])
        test_x = np.array([-2.0, 0.0, 3.5, 8.0])
        np.testing.assert_allclose(odr_line(test_x, test_pars), straight_line(test_x, *test_pars))


class TestScalingRelationODR(unittest.TestCase):
    """Test cases for orthogonal distance regression scaling relation fitting and ScalingRelation products."""

    def test_power_law_odr_fit_and_prediction(self) -> None:
        """Test fitting a synthetic power-law scaling relation with 1D symmetric and 2D asymmetric errors."""
        # Define ground-truth power-law parameters and normalisation scales representative of an X-ray cluster
        #  luminosity-temperature scaling relation
        true_slope = 1.6
        true_norm = 2.4
        x_norm = Quantity(5.0, "keV")
        y_norm = Quantity(1e44, "erg / s")

        # Generate synthetic data points on the true power-law curve and perturb them with a fixed-seed
        #  pseudo-random number generator according to their 1-sigma x and y uncertainties so the ODR solver
        #  produces realistic residual variance and non-zero parameter covariance
        rng = np.random.default_rng(42)
        true_x = np.linspace(2.0, 10.0, 15)
        true_y = power_law(true_x / x_norm.value, true_slope, true_norm) * y_norm.value
        x_errs = Quantity(np.full(len(true_x), 0.15), "keV")
        y_errs = Quantity(np.full(len(true_y), 0.08e44), "erg / s")
        x_vals = Quantity(true_x + rng.normal(0.0, x_errs.value), "keV")
        y_vals = Quantity(true_y + rng.normal(0.0, y_errs.value), "erg / s")

        # Run orthogonal distance regression on the synthetic dataset and pass point_names to verify metadata
        #  propagation into the resulting ScalingRelation product
        sr = scaling_relation_odr(
            power_law,
            y_vals,
            y_errs,
            x_vals,
            x_errs,
            y_norm,
            x_norm,
            x_name="Tx",
            y_name="Lx",
            point_names=[f"Cluster_{i}" for i in range(len(x_vals))],
        )

        # ScalingRelation.pars returns an (N_par, 2) array where column 0 holds the best-fit parameter values and
        #  column 1 holds their 1-sigma standard deviations; verify that the fitted parameters agree with the
        #  ground-truth input parameters within 3 sigma and have positive finite uncertainties
        self.assertIsInstance(sr, ScalingRelation)
        self.assertEqual(sr.fit_method, "ODR")
        np.testing.assert_allclose(sr.pars[:, 0], [true_slope, true_norm], rtol=5e-2)
        self.assertTrue(np.all(np.isfinite(sr.pars[:, 1])))
        self.assertTrue(np.all(sr.pars[:, 1] > 1e-3))
        self.assertTrue(np.all(np.abs(sr.pars[:, 0] - [true_slope, true_norm]) < 3.0 * sr.pars[:, 1]))

        # Verify that ScalingRelation.predict normalises input x Quantities by x_norm, evaluates the fitted model
        #  using its best-fit parameters, and rescales the output back into the y_norm units
        pred_x = Quantity([3.0, 7.5], "keV")
        expected_y = power_law(pred_x / x_norm, *sr.pars[:, 0]) * y_norm
        pred_y = sr.predict(pred_x)
        self.assertEqual(pred_y.unit, y_norm.unit)
        np.testing.assert_allclose(pred_y.value, expected_y.value, rtol=1e-6)

        # Construct 2D (N, 2) asymmetric (-err, +err) uncertainty Quantities whose lower and upper columns average
        #  to the same 1D symmetric errors; _fit_initialise averages the two columns before passing weights to the
        #  ODR solver while preserving the original 2D errors on the ScalingRelation product
        asym_x_errs = Quantity(np.column_stack([x_errs.value * 0.9, x_errs.value * 1.1]), "keV")
        asym_y_errs = Quantity(np.column_stack([y_errs.value * 0.8, y_errs.value * 1.2]), "erg / s")
        sr_asym = scaling_relation_odr(power_law, y_vals, asym_y_errs, x_vals, asym_x_errs, y_norm, x_norm)
        np.testing.assert_allclose(sr_asym.pars[:, 0], sr.pars[:, 0], rtol=1e-6)

    def test_straight_line_odr_matches_curve_fit(self) -> None:
        """Verify that scaling_relation_odr with straight_line agrees with scaling_relation_curve_fit."""
        # In the limit where x uncertainties are negligible compared to y uncertainties, orthogonal distance
        #  regression reduces to standard vertical least-squares (scipy.optimize.curve_fit)
        true_grad = 1.85
        true_intercept = 0.75
        x_norm = Quantity(1.0, "keV")
        y_norm = Quantity(1.0, "Msun")

        x_vals = Quantity(np.linspace(1.0, 10.0, 12), "keV")
        y_vals = straight_line(x_vals / x_norm, true_grad, true_intercept) * y_norm
        x_errs = Quantity(np.full(len(x_vals), 1e-4), "keV")
        y_errs = Quantity(np.full(len(y_vals), 0.1), "Msun")

        # Fit the same linear dataset with both scaling_relation_odr and scaling_relation_curve_fit using explicit
        #  initial parameter guesses
        sr_odr = scaling_relation_odr(
            straight_line,
            y_vals,
            y_errs,
            x_vals,
            x_errs,
            y_norm,
            x_norm,
            start_pars=[1.0, 0.5],
        )
        sr_cf = scaling_relation_curve_fit(
            straight_line,
            y_vals,
            y_errs,
            x_vals,
            x_errs,
            y_norm,
            x_norm,
            start_pars=[1.0, 0.5],
        )

        # Confirm that both fitting backends recover the true gradient and intercept and agree closely with each
        #  other
        np.testing.assert_allclose(sr_odr.pars[:, 0], [true_grad, true_intercept], rtol=1e-3)
        np.testing.assert_allclose(sr_odr.pars[:, 0], sr_cf.pars[:, 0], rtol=1e-3)

    def test_odr_nan_value_masking(self) -> None:
        """Verify that scaling_relation_odr drops NaN data points via _fit_initialise and still fits cleanly."""
        # Generate synthetic power-law data and replace one element of y_vals with NaN to simulate a cluster in a
        #  sample with a missing or failed observable measurement
        true_slope = 1.4
        true_norm = 3.1
        x_norm = Quantity(4.0, "keV")
        y_norm = Quantity(1e44, "erg / s")

        x_vals = Quantity(np.linspace(1.5, 9.0, 12), "keV")
        y_vals = power_law(x_vals / x_norm, true_slope, true_norm) * y_norm
        y_vals[4] = np.nan
        x_errs = Quantity(np.full(len(x_vals), 0.1), "keV")
        y_errs = Quantity(np.full(len(y_vals), 0.05e44), "erg / s")

        # _fit_initialise should emit a UserWarning reporting that 1 NaN point was removed, filter it out of both
        #  the fit arrays and the stored ScalingRelation data arrays, and converge on the remaining 11 points
        with self.assertWarns(UserWarning):
            sr = scaling_relation_odr(power_law, y_vals, y_errs, x_vals, x_errs, y_norm, x_norm)

        self.assertEqual(len(sr.x_data), 11)
        np.testing.assert_allclose(sr.pars[:, 0], [true_slope, true_norm], rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
