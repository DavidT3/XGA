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

The GitHub Actions test workflow (`run_tests.yml`) downloads compressed test and calibration archives from a non-version GitHub Release (by default `test-data-v1`). The `tests/ci/manage_test_assets.py` script packages a slimmed subset of `tests/test_data/` and the required mission calibration files into four `.tar.gz` archives:

* `xga-test-daxa-output.tar.gz`: Minimal processed DAXA observation files (`*finalevents.fits`, `*cleanevents.fits`, attitude/aspect/badpix/mask files, `ccf.cif`, `*SUM.SAS`, Chandra images/exposure maps) and census/blacklist CSVs required by `tests/test_data/config/xga.cfg`.
* `xga-test-xga-output.tar.gz`: Pre-generated XGA products and XSPEC fit outputs under `tests/test_data/xga_output/` (excluding `tempdir_*` directories).
* `xga-test-xmm-ccf.tar.gz`: Only the specific XMM-Newton `.CCF` calibration files referenced by the `ccf.cif` files in `tests/test_data/`.
* `xga-test-erosita-caldb.tar.gz`: The eROSITA DR1 Calibration Database (`erosita_caldb4DR1`).

### 1. Package the archives locally

From the root of the repository, run `tests/ci/manage_test_assets.py package`, passing your local `SAS_CCFPATH` and eROSITA DR1 CalDB directories:

```bash
python tests/ci/manage_test_assets.py package \
  --repo-root . \
  --output-dir dist/test-assets \
  --xmm-ccf-dir /path/to/local/xmm_ccf \
  --erosita-caldb-dir /path/to/local/erosita_caldb4DR1
```

If you only need to repackage the DAXA and XGA test data without rebuilding the calibration archives, omit `--xmm-ccf-dir` and `--erosita-caldb-dir`.

### 2. Upload the archives to a GitHub Release

To create the `test-data-v1` release for the first time and upload all generated archives:

```bash
gh release create test-data-v1 dist/test-assets/xga-test-*.tar.gz \
  --title "XGA CI Test and Calibration Data (v1)" \
  --notes "Test dataset and mission calibration archives for GitHub Actions CI."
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
