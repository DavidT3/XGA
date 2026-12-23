# XGA Test Suite

## Running the tests

Run prepare_data.py to generate the test data.

From the root project directory (i.e. one level up from tests/), run:

```
export XGA_CONFIG_DIR=tests/test_data/config/
python -m unittest discover -s tests -t .
```

**Note: You can add `-v` to the end of the above command to see the test names as they are run.**

## Running specific tests

For example:

```
export XGA_CONFIG_DIR=tests/test_data/config/
python -m unittest -v tests/test_products/test_events.py -k "TestEventListImageGeneration.check_missions_evt_init_image_gen"
```

## Running with coverage

```
export XGA_CONFIG_DIR=tests/test_data/config/
coverage run -m unittest discover -s tests -t .
```

```
coverage report
```

```
coverage html
```

## Running specific tests with coverage

Note that this will produce misleading coverage results at the XGA module level, as only a subset of
tests are being run. It does help to see coverage of the parts of XGA that are being probed by the
specific test(s) being run, however.

```
export XGA_CONFIG_DIR=tests/test_data/config/
coverage run -m unittest -v tests/test_products/test_events.py -k "TestEventListImageGeneration.check_missions_evt_init_image_gen"
```

## Updating the coverage badge

Make sure to generate an XML coverage report:

```
coverage xml
```

Then, run the following `genbadge` command:

```
genbadge coverage -i coverage.xml --output-file tests/coverage_badge.svg
```

## Packaging and uploading test data for GitHub Actions

The GitHub Actions test workflow (`run_tests.yml`) mounts XMM-Newton CCF (`xmm/data/CCF`) and eROSITA DR1 CalDB (`caldb/data/SRG/caldb4DR1`) calibration files directly from the public `s3://nasa-heasarc` (`us-east-1`) bucket, and downloads compressed XGA test dataset archives from a non-version GitHub Release (by default `test-data-v1`). The `tests/ci/manage_test_assets.py` script packages a slimmed subset of `tests/test_data/` and XSPEC model tables into three `.tar.gz` archives:

* `xga-test-daxa-output.tar.gz`: Minimal processed DAXA observation files (`*finalevents.fits`, `*cleanevents.fits`, attitude/aspect/badpix/mask files, `ccf.cif`, `*SUM.SAS`, Chandra images/exposure maps) and census/blacklist CSVs required by `tests/test_data/config/xga.cfg`.
* `xga-test-xga-output.tar.gz`: Pre-generated XGA products and XSPEC fit outputs under `tests/test_data/xga_output/` required as inputs by at least one CI test group (excluding `tempdir_*` directories, machine-specific calibration indices, and test-endpoint products such as non-`0.5-2.0 keV` images/exposure maps, PSF grids, PSF-corrected images, ungrouped/non-default spectra, `profiles/` pickles, and `test_figures/` / `test_data/` outputs).
* `xga-test-xspec-apec-<APEC_VERSION>.tar.gz`: XSPEC APEC continuum (`apec_v<APEC_VERSION>_coco.fits`) and emission-line (`apec_v<APEC_VERSION>_line.fits`) modelData tables required by HEASoft 6.36 inside the Fornax container so CI jobs never have to download them from HEASARC. The version is defined by `XSPEC_APEC_VERSION` in `tests/ci/manage_test_assets.py` (currently `3.1.3`).

### 1. Package the archives locally

From the root of the repository, run `tests/ci/manage_test_assets.py package`:

```bash
python tests/ci/manage_test_assets.py package \
  --repo-root . \
  --output-dir dist/test-assets
```

### 2. Upload the archives to a GitHub Release

To create the `test-data-v1` release for the first time and upload the generated archives:

```bash
gh release create test-data-v1 dist/test-assets/xga-test-*.tar.gz \
  --title "XGA CI Test Data (v1)" \
  --notes "Test dataset archives for GitHub Actions CI."
```

To overwrite one or more archives on an existing release in place:

```bash
gh release upload test-data-v1 dist/test-assets/xga-test-*.tar.gz --clobber
```

To delete a test-data release and its remote tag completely:

```bash
gh release delete test-data-v1 --cleanup-tag --yes
```

Note that GitHub Actions caches the downloaded release assets under the key `xga-release-assets-<TEST_DATA_TAG>`. If you overwrite files on an existing tag with `--clobber`, either delete the cached entry in the repository's **Actions -> Caches** page or create a new tag (e.g. `test-data-v2`) and update `TEST_DATA_TAG` in `.github/workflows/run_tests.yml`.

### 3. Per-Test-Group `xga_output` Filtering in GitHub Actions

While the uploaded `xga-test-xga-output.tar.gz` release archive contains the complete set of pre-generated XGA products and XSPEC fit outputs across the test suite, passing the full `xga_output` directory into every CI job would cause mission generation and XSPEC fitting tests to detect existing products in `inventory.csv` and short-circuit without actually running SAS, eSASS, or XSPEC. Conversely, starting downstream fitting and physics jobs from a completely empty `xga_output` directory forces them to spend most of their runtime regenerating prerequisite images and spectra (causing `xspec-general-fit` to exceed the 350-minute job timeout).

To balance test fidelity with CI runtime efficiency, `.github/workflows/run_tests.yml` passes `--test-group <group>` to `python tests/ci/manage_test_assets.py extract`. After extracting `xga-test-xga-output.tar.gz`, `_filter_xga_output_for_group()` prunes both the files on disk and the rows in every `inventory.csv` so each of the 8 test groups only sees the pre-generated files justified by its tests:

| Test Group | Retained `xga_output` Products | Omitted `xga_output` Products & Justification |
| :--- | :--- | :--- |
| **`core-and-product-tests`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products (`1eRASS-J150407.6-024816` & `A3158`) and `erass/combined` `EventList` files.<br>• `1eRASS-J150407.6-024816` `LightCurve` products.<br>• `1eRASS-J150407.6-024816` `500 kpc` circular spectra (`ro0.04062762519124138`) and 4-annulus XMM `AnnularSpectra` (`ident43417875`). | • All `XSPEC/` fit results, `profiles/`, PSF-corrected images, non-default energy bands, and `A3158` spectra.<br>• **Why**: `test_products/test_lightcurve.py` and `test_products/test_spec.py` inspect pre-generated `LightCurve`, `Spectrum`, and `AnnularSpectra` objects (`ident43417875`), while `test_sources/` and `test_samples/` declare sources without re-running baseline `0.5-2.0 keV` SAS/eSASS imaging. (`TestBaseSample` and `TestBaseSource` still wipe `xga_output` in their own `setUpClass` when testing first-principles declaration.) |
| **`sas-phot-lc`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products and `erass/combined` `EventList` files. | • All non-default energy bands (`2.0-10.0 keV`, `0.5-5.0 keV`), PSF grids, PSF-corrected images, light curves, spectra, `XSPEC/`, and `profiles/`.<br>• **Why**: Allows `get_test_source` / `get_test_sample` initialization in `setUpClass` to load baseline `0.5-2.0 keV` photometry immediately while ensuring `evselect_image`, `eexpmap`, `emosaic`, `epsf`, and `evselect_lightcurve` generate all tested bands, PSFs, and light curves from scratch. |
| **`sas-spec`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products and `erass/combined` `EventList` files. | • All spectra, light curves, `XSPEC/`, and `profiles/`.<br>• **Why**: Ensures `evselect_spectrum`, `specgroup_pha`, `ResponseGenerator`, and `arfgen` (including cross-ARF generation) execute full SAS spectral extraction from scratch without regenerating `0.5-2.0 keV` source setup images. |
| **`esass-phot-lc-misc`** | • Baseline `0.5-2.0 keV` per-ObsID `Image`/`ExpMap` products and `xmm/combined` `0.5-2.0 keV` products.<br>• In `erass/combined/`: **only** `A3158` (`057144/052144/058141`) `0.5-2.0 keV` combined `Image`, `ExpMap`, and `EventList`. | • `1eRASS-J150407.6-024816` (`227093/227090/224093`) combined eRASS `EventList`/`Image`/`ExpMap` in `erass/combined/`, plus all non-default energy bands, light curves, spectra, `XSPEC/`, and `profiles/`.<br>• **Why**: `TestESASSPiecewise.test_evtool_expmap_stacking_run` explicitly tests `evtool_expmap` stacking on `1eRASS-J150407.6-024816` (requiring its `erass/combined` products to be absent), whereas `test_src_rate_maps_exist` checks `A3158`'s combined `RateMap`. All eSASS light curves and non-default energy bands are generated from scratch. |
| **`esass-spec`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products and `erass/combined` `EventList` files. | • All spectra, light curves, `XSPEC/`, and `profiles/`.<br>• **Why**: Ensures `srctool_spectrum` and `spectrum_set` execute fresh eSASS spectral runs across all `(combine_tm, combine_obs)` combinations without spending setup time on `0.5-2.0 keV` imaging. |
| **`xspec-general-fit`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products and `erass/combined` `EventList` files.<br>• Pre-generated `500 kpc` circular spectra (`ro0.12227784385281919`) for **`A3158` only** (XMM `0300210201`/`0300211301` and eRASS `combined`). | • **All** `1eRASS-J150407.6-024816` spectra, all annular spectra, light curves, `XSPEC/`, and `profiles/`.<br>• **Why**: Omitting `1eRASS-J150407.6-024816` spectra ensures `_pregen_spectra` is exercised during the XSPEC fitting tests (generating `1eRASS-J150407.6-024816`'s `500 kpc` spectra once and reusing them across subsequent single-source and sample fits), while pre-populating `A3158`'s `500 kpc` spectra eliminates redundant multi-observation SAS/eSASS extraction for the second sample cluster and prevents the 350-minute CI timeout. |
| **`xspec-profile-fit`** | • Baseline `0.5-2.0 keV` per-ObsID & combined `Image`/`ExpMap` products and `erass/combined` `EventList` files.<br>• Pre-generated 3-annulus `AnnularSpectra` for `1eRASS-J150407.6-024816`: XMM `ident46714976` (including its `ident46714976_cross_*` cross-ARFs) and eRASS `ident26023640`. | • All other spectra (including the 4-annulus `R500` sample annular spectra `ident59797959`, `ident85262974`, `ident42813653`, `ident45745299`), light curves, `XSPEC/`, and `profiles/`.<br>• **Why**: `TestXSPECProfile` fits `ident46714976` (with and without cross-ARFs) and `ident26023640` directly in XSPEC without waiting ~45 minutes for `arfgen` cross-ARF generation, while `TestXSPECProfileSample` still exercises `_pregen_spec_prof` on the uncached 4-annulus `R500` sample configuration. |
| **`sourcetools-physics`** | • All packaged input products in `xga_output` (`0.5-2.0 keV` images & exposure maps, `erass/combined` `EventList` files, circular and annular spectra, and `XSPEC/` fit results), with duplicate and test-endpoint `inventory.csv` rows removed. | • Test-endpoint products omitted from the archive (non-`0.5-2.0 keV` images/exposure maps, PSF grids, PSF-corrected images, ungrouped/non-default spectra, and `profiles/` pickles).<br>• **Why**: Tests in `tests/test_sourcetools/` (`test_common.py`, `test_density.py`, `test_temperature.py`, `test_entropy.py`, `test_mass.py`) validate higher-level astrophysical analysis (surface brightness profiles, inverse-Abel & onion-peeling deprojection, `fakeit` count-rate conversions, gas density, temperature, entropy, and hydrostatic mass profiles) that build upon completed spectral and `0.5-2.0 keV` photometric products while computing their 1D/3D profiles fresh (`load_profiles=False`). |
