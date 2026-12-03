#!/usr/bin/env bash
#
# This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
# Last modified by David J Turner (djturner@umbc.edu) 12/3/26, 10:51 AM. Copyright (c) The Contributors.
#

# Default locations inside the fornax-hea container for the mission conda environments
#  (/opt/envs/{heasoft,sas,esass4dr1,ciao}) and shared support data (/opt/support-data)
export ENV_DIR="${ENV_DIR:-/opt/envs}"
export SUPPORT_DATA_DIR="${SUPPORT_DATA_DIR:-/opt/support-data}"

# In the fornax-hea image, mission support data (such as heasoft-6.36/refdata and xmmsas-22.1.0/data)
#  is stored under /shared-storage/support-data and symlinked from /opt/support-data.
#  We ensure that symlink exists before sourcing any mission initialization scripts
if [ ! -e "$SUPPORT_DATA_DIR" ] && [ -d "/shared-storage/support-data" ]; then
    ln -sfn /shared-storage/support-data "$SUPPORT_DATA_DIR"
fi

# Record the bin directory of the currently active test Python environment and its CONDA_PREFIX
#  before sourcing the mission activation scripts, because headas-init.sh and setsas.sh prepend
#  their own mission conda bin directories to PATH and would otherwise shadow our test Python
_XGA_TEST_PYTHON_BIN=""
if command -v python >/dev/null 2>&1; then
    _XGA_TEST_PYTHON_BIN="$(dirname "$(command -v python)")"
fi
_XGA_PREV_CONDA_PREFIX="${CONDA_PREFIX:-}"

# 1. Shared library path for eSASS, SAS, and HEASoft
# Seed LD_LIBRARY_PATH with the esass4dr1 conda library directory before sourcing sas-general_activate.sh;
#  sas-general_activate.sh appends /opt/envs/sas/lib and /opt/envs/heasoft/lib to LD_LIBRARY_PATH prior to
#  invoking headas-init.sh and setsas.sh (which runs sasversion and requires libXext.so.6 from /opt/envs/sas/lib)
export LD_LIBRARY_PATH="$ENV_DIR/esass4dr1/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 2. HEASoft / XSPEC and XMM-Newton SAS
# Source the sas environment's conda activation script built by fornax-images (env-sas/build-sas.sh),
#  which sets SAS_PERL, SAS_PYTHON, LD_LIBRARY_PATH, HEADAS (and sources headas-init.sh), SAS_DIR
#  (and sources setsas.sh), and SAS_CCFPATH
if [ -f "$ENV_DIR/sas/etc/conda/activate.d/sas-general_activate.sh" ]; then
    # shellcheck disable=SC1091
    source "$ENV_DIR/sas/etc/conda/activate.d/sas-general_activate.sh"
fi

# Set standard SAS verbosity and warning suppression levels for automated test execution
export SAS_VERBOSITY="${SAS_VERBOSITY:-3}"
export SAS_SUPPRESS_WARNING="${SAS_SUPPRESS_WARNING:-3}"

# 3. eROSITA eSASS (eSASS4DR1) and CalDB
# Source the esass4dr1 environment's conda activation script built by fornax-images (env-esass/build-esass4dr1.sh),
#  which sets CALDB, CALDBCONFIG, CALDBALIAS, SASS_CALVERS, and ESASS_DIR, and sources
#  $ESASS_DIR/bin/esass-init.sh (adding $ESASS_DIR/bin to PATH and $SASS_PAR to PFILES).
#  Because post_heasoft_esass_activate.sh references $CONDA_PREFIX to locate eSASS4DR1/eSASS,
#  we temporarily set CONDA_PREFIX to $ENV_DIR/esass4dr1 and restore it immediately afterwards
if [ -f "$ENV_DIR/esass4dr1/etc/conda/activate.d/post_heasoft_esass_activate.sh" ]; then
    export CONDA_PREFIX="$ENV_DIR/esass4dr1"
    # shellcheck disable=SC1091
    source "$ENV_DIR/esass4dr1/etc/conda/activate.d/post_heasoft_esass_activate.sh"
    if [ -n "$_XGA_PREV_CONDA_PREFIX" ]; then
        export CONDA_PREFIX="$_XGA_PREV_CONDA_PREFIX"
    else
        unset CONDA_PREFIX
    fi
fi
unset _XGA_PREV_CONDA_PREFIX

# 4. Non-interactive FTOOLS prompts and isolated writable PFILES directory
# Redirect interactive FTOOLS parameter prompts to /dev/null so tools never hang waiting for stdin in CI
export HEADASPROMPT=/dev/null

# Give this shell its own writable PFILES directory in /tmp while preserving the read-only system
#  parameter directories ($HEADAS/syspfiles and $SASS_PAR) after the ';' separator so concurrent
#  FTOOLS, XSPEC, and eSASS calls do not collide on a shared ~/pfiles directory
_XGA_PFILES_DIR="${XGA_PFILES_DIR:-/tmp/xga_pfiles_$$}"
mkdir -p "$_XGA_PFILES_DIR"
if [[ "${PFILES:-}" == *";"* ]]; then
    export PFILES="$_XGA_PFILES_DIR;${PFILES#*;}"
else
    export PFILES="$_XGA_PFILES_DIR;$HEADAS/syspfiles"
fi

# 5. Restore the test Python environment and clean PYTHONPATH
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
