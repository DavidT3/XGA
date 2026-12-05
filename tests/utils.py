#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/5/26, 12:45 PM. Copyright (c) The Contributors.
"""Utility decorators and shared assertion helpers for the XGA unit test suite."""

import os
import unittest
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from xga import CIAO_AVAIL, ESASS_AVAIL, SAS_AVAIL
from xga.products.lightcurve import AggregateLightCurve, LightCurve

from . import MISC_OUTPUT_TESTS

# TypeVar acts as a generic placeholder for the return type of whatever function is being decorated; binding _R in
#  Callable[..., _R] and wrapper(...) -> _R preserves the original function's return type through the decorator
#  without resorting to typing.Any (which triggers Ruff ANN401 and discards return-type information for mypy).
#  Similarly, *args: object and **kwargs: object indicate that the wrapper accepts and forwards arbitrary Python
#  objects without disabling static type checking inside the wrapper body.
_R = TypeVar("_R")


def require_sas(test_func: Callable[..., _R]) -> Callable[..., _R]:
    """Skip the decorated test if XMM-SAS is not available on the host system."""

    @wraps(test_func)
    def wrapper(*args: object, **kwargs: object) -> _R:
        if not SAS_AVAIL:
            raise unittest.SkipTest("SAS is not available.")
        return test_func(*args, **kwargs)

    return wrapper


def require_esass(test_func: Callable[..., _R]) -> Callable[..., _R]:
    """Skip the decorated test if eSASS is not available on the host system."""

    @wraps(test_func)
    def wrapper(*args: object, **kwargs: object) -> _R:
        if not ESASS_AVAIL:
            raise unittest.SkipTest("eSASS is not available.")
        return test_func(*args, **kwargs)

    return wrapper


def require_ciao(test_func: Callable[..., _R]) -> Callable[..., _R]:
    """Skip the decorated test if CIAO is not available on the host system."""

    @wraps(test_func)
    def wrapper(*args: object, **kwargs: object) -> _R:
        if not CIAO_AVAIL:
            raise unittest.SkipTest("CIAO is not available.")
        return test_func(*args, **kwargs)

    return wrapper


def check_lightcurve_and_aggregate_views(test_case: unittest.TestCase, lcs: list[LightCurve], prefix: str) -> None:
    """
    Verify LightCurve.get_view and AggregateLightCurve.get_view (including one_tick_per_chunk options and input
    validation) for a list of generated LightCurve instances.

    :param unittest.TestCase test_case: Active TestCase instance used for assertions.
    :param list[LightCurve] lcs: List of LightCurve objects generated for a source.
    :param str prefix: Filename prefix for saved test figures.
    """
    # Ensure the miscellaneous test output directory exists before saving figure outputs
    os.makedirs(MISC_OUTPUT_TESTS, exist_ok=True)

    # Confirm we have multiple LightCurve instances to aggregate and inspect the first individual LightCurve
    test_case.assertGreaterEqual(len(lcs), 2)
    lc = lcs[0]
    test_case.assertIsInstance(lc, LightCurve)

    # Render and save a single LightCurve view to verify individual light curve plotting
    fig = plt.figure(figsize=(10, 4))
    ax = plt.gca()
    out_ax = lc.get_view(ax, custom_title=f"{prefix} LightCurve Test")
    test_case.assertIsInstance(out_ax, Axes)
    lc_fig_path = os.path.join(MISC_OUTPUT_TESTS, f"{prefix}_single_lc_view.png")
    fig.savefig(lc_fig_path)
    test_case.assertTrue(os.path.exists(lc_fig_path))
    plt.close("all")

    # Instantiate an AggregateLightCurve from the generated LightCurve list and test default get_view behaviour
    agg_lc = AggregateLightCurve(lcs)
    test_case.assertIsInstance(agg_lc, AggregateLightCurve)
    num_chunks = len(agg_lc.time_chunk_ids)
    test_case.assertGreaterEqual(num_chunks, 1)

    fig = plt.figure(figsize=(14, 5))
    axes_dict, out_fig = agg_lc.get_view(fig, one_tick_per_chunk=False)
    test_case.assertIsInstance(out_fig, Figure)
    test_case.assertEqual(len(axes_dict), num_chunks)
    agg_default_path = os.path.join(MISC_OUTPUT_TESTS, f"{prefix}_agg_lc_default.png")
    out_fig.savefig(agg_default_path, bbox_inches="tight")
    test_case.assertTrue(os.path.exists(agg_default_path))
    plt.close("all")

    # Verify AggregateLightCurve.get_view when one_tick_per_chunk=True is broadcast across all time chunks
    fig = plt.figure(figsize=(14, 5))
    axes_dict, out_fig = agg_lc.get_view(fig, one_tick_per_chunk=True)
    for tc_ind in range(num_chunks):
        test_case.assertEqual(len(axes_dict[tc_ind].get_xticks()), 1)
    agg_single_tick_path = os.path.join(MISC_OUTPUT_TESTS, f"{prefix}_agg_lc_one_tick.png")
    out_fig.savefig(agg_single_tick_path, bbox_inches="tight")
    test_case.assertTrue(os.path.exists(agg_single_tick_path))
    plt.close("all")

    # Verify AggregateLightCurve.get_view with per-chunk boolean list and numpy array inputs
    per_chunk_flags = [i % 2 == 0 for i in range(num_chunks)]
    fig = plt.figure(figsize=(14, 5))
    axes_dict, _ = agg_lc.get_view(fig, one_tick_per_chunk=per_chunk_flags)
    for tc_ind, flag in enumerate(per_chunk_flags):
        if flag:
            test_case.assertEqual(len(axes_dict[tc_ind].get_xticks()), 1)
    plt.close("all")

    fig = plt.figure(figsize=(14, 5))
    axes_dict, _ = agg_lc.get_view(fig, one_tick_per_chunk=np.array(per_chunk_flags))
    for tc_ind, flag in enumerate(per_chunk_flags):
        if flag:
            test_case.assertEqual(len(axes_dict[tc_ind].get_xticks()), 1)
    plt.close("all")

    # Verify TypeError and ValueError validation for invalid one_tick_per_chunk arguments
    fig = plt.figure(figsize=(14, 5))
    with test_case.assertRaises(TypeError):
        agg_lc.get_view(fig, one_tick_per_chunk="invalid")  # type: ignore[arg-type]
    plt.close("all")

    fig = plt.figure(figsize=(14, 5))
    with test_case.assertRaises(TypeError):
        agg_lc.get_view(fig, one_tick_per_chunk=[1] * num_chunks)  # type: ignore[list-item]
    plt.close("all")

    fig = plt.figure(figsize=(14, 5))
    with test_case.assertRaises(ValueError):
        agg_lc.get_view(fig, one_tick_per_chunk=[True] * (num_chunks + 1))
    plt.close("all")
