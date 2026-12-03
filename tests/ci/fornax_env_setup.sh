#!/usr/bin/env bash
# This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
# Last modified by David J Turner (djturner@umbc.edu) 12/03/26. Copyright (c) The Contributors.
#
# Unified multi-mission environment initialization script for running XGA tests inside the
# NASA Fornax container image (ghcr.io/nasa-fornax/fornax-images/fornax-hea).
#
# Usage (after activating the target Python environment for XGA):
#   source tests/ci/fornax_env_setup.sh

# Default locations inside the fornax-hea container for the mission conda environments
#  (/opt/envs/{heasoft,sas,esass4dr1,ciao}) and shared support data (/opt/support-data)
export ENV_DIR="${ENV_DIR:-/opt/envs}"
export SUPPORT_DATA_DIR="${SUPPORT_DATA_DIR:-/opt/support-data}"

# In the fornax-hea image, mission support data (such as heasoft/refdata and xmmsas/lib/data)
#  is stored under /shared-storage/support-data and expected to be symlinked from /opt/support-data.
#  We ensure that symlink exists before sourcing any mission initialization scripts
if [ ! -e "$SUPPORT_DATA_DIR" ] && [ -d "/shared-storage/support-data" ]; then
    ln -sfn /shared-storage/support-data "$SUPPORT_DATA_DIR"
fi

# Record the bin directory of the currently active test Python environment before sourcing
#  HEASoft or SAS initialization scripts, because both headas-init.sh and setsas.sh prepend
#  their own mission conda bin directories to PATH and would otherwise shadow our test Python
_XGA_TEST_PYTHON_BIN=""
if command -v python >/dev/null 2>&1; then
    _XGA_TEST_PYTHON_BIN="$(dirname "$(command -v python)")"
fi

# 1. HEASoft / XSPEC (6.36)
# Point HEADAS at the HEASoft installation inside the heasoft environment and run headas-init.sh
#  so XSPEC and FTOOLS binaries, libraries, and parameter files are configured
export HEADAS="${HEADAS:-$ENV_DIR/heasoft/heasoft}"
if [ -f "$HEADAS/headas-init.sh" ]; then
    # shellcheck disable=SC1091
    source "$HEADAS/headas-init.sh"
fi

# Redirect interactive FTOOLS parameter prompts to /dev/null so tools never hang waiting for stdin in CI
export HEADASPROMPT=/dev/null

# Give this shell its own writable PFILES directory in /tmp alongside the system syspfiles directory
#  so concurrent FTOOLS/XSPEC calls do not collide on a shared parameter file directory
_XGA_PFILES_DIR="${XGA_PFILES_DIR:-/tmp/xga_pfiles_$$}"
mkdir -p "$_XGA_PFILES_DIR"
export PFILES="$_XGA_PFILES_DIR;$HEADAS/syspfiles"

# 2. XMM-Newton SAS (22.1.0)
# SAS tasks invoke perl and python scripts internally; point SAS_PERL at the container's system perl
#  and SAS_PYTHON at the Python interpreter inside the sas environment (where xmmpysas is installed)
export SAS_PERL="${SAS_PERL:-/usr/bin/perl}"
export SAS_PYTHON="${SAS_PYTHON:-$ENV_DIR/sas/bin/python}"

# Locate the xmmsas_* installation directory inside /opt/envs/sas if SAS_DIR is not already set
if [ -z "${SAS_DIR:-}" ]; then
    for _sas_candidate in "$ENV_DIR"/sas/xmmsas_*; do
        if [ -d "$_sas_candidate" ]; then
            export SAS_DIR="$_sas_candidate"
            break
        fi
    done
    unset _sas_candidate
fi

# Source setsas.sh to configure SAS_PATH and add the SAS binary directories to PATH
if [ -n "${SAS_DIR:-}" ] && [ -f "$SAS_DIR/setsas.sh" ]; then
    # shellcheck disable=SC1091
    source "$SAS_DIR/setsas.sh" >/dev/null 2>&1
fi

# Point SAS_CCFPATH at the directory where manage_test_assets.py extracted the required .CCF calibration files,
#  and set standard SAS verbosity and warning suppression levels
export SAS_CCFPATH="${SAS_CCFPATH:-$SUPPORT_DATA_DIR/xmm_ccf}"
export SAS_VERBOSITY="${SAS_VERBOSITY:-3}"
export SAS_SUPPRESS_WARNING="${SAS_SUPPRESS_WARNING:-3}"

# 3. eROSITA eSASS (eSASS4DR1)
# Instead of sourcing eSASS's setup.sh (which re-initializes its own HEASoft), we add the eSASS4DR1
#  bin directory directly to PATH. Note that in fornax-hea, /opt/envs/esass4dr1/heasoft is already
#  symlinked to /opt/envs/heasoft/heasoft, and xga/utils.py checks that 'which evtool' contains 'ESASS4DR1'
export eSASS4DR1="${eSASS4DR1:-$ENV_DIR/esass4dr1/eSASS4DR1}"
if [ -d "$eSASS4DR1/bin" ]; then
    export PATH="$eSASS4DR1/bin:$PATH"
fi

# 4. Shared libraries from the mission conda prefixes
# Both SAS and eSASS compiled binaries dynamically link against shared libraries (such as libfftw3,
#  libcfitsio, libgfortran, and healpix_cxx) installed in /opt/envs/{esass4dr1,sas,heasoft}/lib
export LD_LIBRARY_PATH="$ENV_DIR/esass4dr1/lib:$ENV_DIR/sas/lib:$ENV_DIR/heasoft/lib:${LD_LIBRARY_PATH:-}"

# 5. Calibration Database (eROSITA DR1 CalDB)
# Point CALDB at the extracted eROSITA DR1 CalDB directory and configure CALDBCONFIG, CALDBALIAS,
#  and SASS_CALVERS (which eSASS tasks require to locate calibration index files)
export CALDB="${CALDB:-$SUPPORT_DATA_DIR/erosita_caldb4DR1}"
export CALDBCONFIG="$CALDB/software/tools/caldb.config"
export CALDBALIAS="$CALDB/software/tools/alias_config.fits"
export SASS_CALVERS="$CALDB/data/erosita/calvers.indx"
if [ -f "$CALDB/software/tools/caldbinit.sh" ]; then
    # shellcheck disable=SC1091
    source "$CALDB/software/tools/caldbinit.sh"
fi

# 6. Restore the test Python environment and clean PYTHONPATH
# Prepend our saved test Python environment bin directory back to the front of PATH so 'python', 'pip',
#  and 'coverage' resolve to the XGA test environment rather than /opt/envs/sas/bin or /opt/envs/heasoft/bin
if [ -n "$_XGA_TEST_PYTHON_BIN" ]; then
    export PATH="$_XGA_TEST_PYTHON_BIN:$PATH"
fi
unset _XGA_TEST_PYTHON_BIN

# Strip any PYTHONPATH entries added by headas-init.sh or setsas.sh that point into /opt/envs/heasoft
#  or /opt/envs/sas, preventing C-extension ABI mismatches with the active test Python interpreter
if [ -n "${PYTHONPATH:-}" ]; then
    _CLEAN_PYTHONPATH=""
    IFS=':' read -ra _PYPATH_PARTS <<< "$PYTHONPATH"
    for _part in "${_PYPATH_PARTS[@]}"; do
        case "$_part" in
            "$ENV_DIR/heasoft"*|"$ENV_DIR/sas"*|"")
                ;;
            *)
                if [ -z "$_CLEAN_PYTHONPATH" ]; then
                    _CLEAN_PYTHONPATH="$_part"
                else
                    _CLEAN_PYTHONPATH="$_CLEAN_PYTHONPATH:$_part"
                fi
                ;;
        esac
    done
    export PYTHONPATH="$_CLEAN_PYTHONPATH"
    unset _CLEAN_PYTHONPATH _PYPATH_PARTS _part
fi
