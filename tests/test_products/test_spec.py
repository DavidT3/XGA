#  This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
#  Last modified by David J Turner (djturner@umbc.edu) 12/6/26, 12:15 PM. Copyright (c) The Contributors.
"""Tests for the Spectrum product class, focusing on relative FITS header path management and lazy verification."""

import os
import tempfile
import unittest

import numpy as np
from astropy.io import fits
from astropy.units import Quantity

from xga.products.spec import Spectrum


def _write_minimal_spectrum_fits(
    path: str,
    respfile: str | None = None,
    ancrfile: str | None = None,
    backfile: str | None = None,
) -> None:
    """
    Create a minimal OGIP-like FITS file containing a 'SPECTRUM' binary table extension for testing header updates.

    :param str path: Destination file path for the synthetic FITS file.
    :param str | None respfile: Optional initial value for the 'RESPFILE' header keyword.
    :param str | None ancrfile: Optional initial value for the 'ANCRFILE' header keyword.
    :param str | None backfile: Optional initial value for the 'BACKFILE' header keyword.
    """
    # Construct a minimal primary HDU and a SPECTRUM BinTableHDU with CHANNEL and COUNTS columns
    primary_hdu = fits.PrimaryHDU()
    channels = np.arange(1, 5, dtype=np.int16)
    counts = np.array([10, 20, 15, 5], dtype=np.int32)
    cols = [
        fits.Column(name="CHANNEL", format="I", array=channels),
        fits.Column(name="COUNTS", format="J", array=counts),
    ]
    spec_hdu = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")
    spec_hdu.header["EXPOSURE"] = 1000.0

    # Populate initial response/background header keywords if requested
    if respfile is not None:
        spec_hdu.header["RESPFILE"] = respfile
    if ancrfile is not None:
        spec_hdu.header["ANCRFILE"] = ancrfile
    if backfile is not None:
        spec_hdu.header["BACKFILE"] = backfile

    hdul = fits.HDUList([primary_hdu, spec_hdu])
    hdul.writeto(path, overwrite=True)


class TestSpectrumHeaders(unittest.TestCase):
    """Tests relative path writing and lazy header verification on Spectrum FITS headers (#551, #1258)."""

    def setUp(self) -> None:
        """Create a temporary directory and default coordinates/radii for each test."""
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.central_coord = Quantity([226.03, -2.80], "deg")
        self.inn_rad = Quantity(0.0, "deg")
        self.out_rad = Quantity(0.05, "deg")

    def tearDown(self) -> None:
        """Clean up the temporary directory after each test."""
        self.tmp_dir.cleanup()

    def test_relative_headers_same_directory(self) -> None:
        """Verify that Spectrum writes relative filenames when RMF, ARF, and background share the spectrum directory."""
        # Create synthetic spectrum, background spectrum, RMF, and ARF files in the same directory
        spec_path = os.path.join(self.tmp_dir.name, "src_spec.fits")
        back_path = os.path.join(self.tmp_dir.name, "back_spec.fits")
        rmf_path = os.path.join(self.tmp_dir.name, "src.rmf")
        arf_path = os.path.join(self.tmp_dir.name, "src.arf")

        _write_minimal_spectrum_fits(spec_path, respfile="/old/abs/path/src.rmf")
        _write_minimal_spectrum_fits(back_path)
        with open(rmf_path, "wb") as f:
            f.write(b"rmf")
        with open(arf_path, "wb") as f:
            f.write(b"arf")

        # Instantiate Spectrum with default update_headers=True
        spec = Spectrum(
            spec_path,
            rmf_path,
            arf_path,
            back_path,
            self.central_coord,
            self.inn_rad,
            self.out_rad,
            "0401040101",
            "pn",
            True,
            15,
            None,
            None,
            "",
            "",
            "evselect",
            telescope="xmm",
        )

        # Verify that the SPECTRUM header on disk stores relative filenames rather than absolute paths
        self.assertEqual(str(spec.header["RESPFILE"]).strip(), "src.rmf")
        self.assertEqual(str(spec.header["ANCRFILE"]).strip(), "src.arf")
        self.assertEqual(str(spec.header["BACKFILE"]).strip(), "back_spec.fits")

    def test_relative_headers_different_directories(self) -> None:
        """Verify that Spectrum writes relative paths when RMF, ARF, or background live in sibling directories."""
        # Create separate subdirectories for the spectrum and its supporting response/background files
        spec_dir = os.path.join(self.tmp_dir.name, "spectra")
        resp_dir = os.path.join(self.tmp_dir.name, "responses")
        os.makedirs(spec_dir, exist_ok=True)
        os.makedirs(resp_dir, exist_ok=True)

        spec_path = os.path.join(spec_dir, "src_spec.fits")
        back_path = os.path.join(resp_dir, "back_spec.fits")
        rmf_path = os.path.join(resp_dir, "src.rmf")
        arf_path = os.path.join(resp_dir, "src.arf")

        _write_minimal_spectrum_fits(spec_path)
        _write_minimal_spectrum_fits(back_path)
        with open(rmf_path, "wb") as f:
            f.write(b"rmf")
        with open(arf_path, "wb") as f:
            f.write(b"arf")

        spec = Spectrum(
            spec_path,
            rmf_path,
            arf_path,
            back_path,
            self.central_coord,
            self.inn_rad,
            self.out_rad,
            "0401040101",
            "pn",
            True,
            15,
            None,
            None,
            "",
            "",
            "",
            telescope="xmm",
        )

        # Verify that the relative paths traverse from spectra/ to ../responses/
        self.assertEqual(str(spec.header["RESPFILE"]).strip(), os.path.join("..", "responses", "src.rmf"))
        self.assertEqual(str(spec.header["ANCRFILE"]).strip(), os.path.join("..", "responses", "src.arf"))
        self.assertEqual(str(spec.header["BACKFILE"]).strip(), os.path.join("..", "responses", "back_spec.fits"))

    def test_lazy_header_check_repairs_stale_absolute_paths(self) -> None:
        """Verify that update_headers=False skips disk writes at init and check_spec_headers() repairs stale paths."""
        spec_path = os.path.join(self.tmp_dir.name, "src_spec.fits")
        back_path = os.path.join(self.tmp_dir.name, "back_spec.fits")
        rmf_path = os.path.join(self.tmp_dir.name, "src.rmf")
        arf_path = os.path.join(self.tmp_dir.name, "src.arf")
        b_rmf_path = os.path.join(self.tmp_dir.name, "back.rmf")
        b_arf_path = os.path.join(self.tmp_dir.name, "back.arf")

        # Write stale absolute paths from another machine into the FITS headers
        _write_minimal_spectrum_fits(
            spec_path,
            respfile="/Users/other_user/xga_output/xmm/0401040101/src.rmf",
            ancrfile="/Users/other_user/xga_output/xmm/0401040101/src.arf",
            backfile="/Users/other_user/xga_output/xmm/0401040101/back_spec.fits",
        )
        _write_minimal_spectrum_fits(
            back_path,
            respfile="/Users/other_user/xga_output/xmm/0401040101/back.rmf",
            ancrfile="/Users/other_user/xga_output/xmm/0401040101/back.arf",
        )
        for p in (rmf_path, arf_path, b_rmf_path, b_arf_path):
            with open(p, "wb") as f:
                f.write(b"resp")

        # Instantiate with update_headers=False (matching BaseSource._existing_xga_products)
        spec = Spectrum(
            spec_path,
            rmf_path,
            arf_path,
            back_path,
            self.central_coord,
            self.inn_rad,
            self.out_rad,
            "0401040101",
            "pn",
            True,
            15,
            None,
            None,
            "",
            "",
            "",
            b_rmf_path=b_rmf_path,
            b_arf_path=b_arf_path,
            telescope="xmm",
            check_exists=False,
            update_headers=False,
        )

        # Before check_spec_headers() is called, the stale absolute paths remain untouched on disk
        self.assertEqual(str(spec.header["RESPFILE"]).strip(), "/Users/other_user/xga_output/xmm/0401040101/src.rmf")

        # Calling check_spec_headers() detects the mismatch and rewrites the headers with relative paths
        spec.check_spec_headers()
        self.assertEqual(str(spec.header["RESPFILE"]).strip(), "src.rmf")
        self.assertEqual(str(spec.header["ANCRFILE"]).strip(), "src.arf")
        self.assertEqual(str(spec.header["BACKFILE"]).strip(), "back_spec.fits")

        with fits.open(back_path) as back_fits:
            self.assertEqual(str(back_fits["SPECTRUM"].header["RESPFILE"]).strip(), "back.rmf")
            self.assertEqual(str(back_fits["SPECTRUM"].header["ANCRFILE"]).strip(), "back.arf")


if __name__ == "__main__":
    unittest.main()
