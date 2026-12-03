#!/usr/bin/env bash
# This code is part of X-ray: Generate and Analyse (XGA), a module designed for the XMM Cluster Survey (XCS).
# Last modified by David J Turner (djturner@umbc.edu) 12/02/26. Copyright (c) The Contributors.
#
# Unified multi-mission environment initialization script for running XGA tests inside the
# NASA Fornax container image (ghcr.io/nasa-fornax/fornax-images/fornax-hea).
#
# Usage (after activating the target Python environment for XGA):
#   source tests/ci/fornax_env_setup.sh

export ENV_DIR="${ENV_DIR:-/opt/envs}"
export SUPPORT_DATA_DIR="${SUPPORT_DATA_DIR:-/opt/support-data}"

# Ensure /opt/support-data resolves to /shared-storage/support-data when running inside fornax-hea
if [ ! -e "$SUPPORT_DATA_DIR" ] && [ -d "/shared-storage/support-data" ]; then
    ln -sfn /shared-storage/support-data "$SUPPORT_DATA_DIR"
fi

# Record the active test Python environment bin directory before sourcing mission scripts
_XGA_TEST_PYTHON_BIN=""
if command -v python >/dev/null 2>&1; then
    _XGA_TEST_PYTHON_BIN="$(dirname "$(command -v python)")"
fi

# 1. HEASoft / XSPEC (6.36)
export HEADAS="${HEADAS:-$ENV_DIR/heasoft/heasoft}"
if [ -f "$HEADAS/headas-init.sh" ]; then
    # shellcheck disable=SC1091
    source "$HEADAS/headas-init.sh"
fi
export HEADASPROMPT=/dev/null
_XGA_PFILES_DIR="${XGA_PFILES_DIR:-/tmp/xga_pfiles_$$}"
mkdir -p "$_XGA_PFILES_DIR"
export PFILES="$_XGA_PFILES_DIR;$HEADAS/syspfiles"

# 2. XMM-Newton SAS (22.1.0)
export SAS_PERL="${SAS_PERL:-/usr/bin/perl}"
export SAS_PYTHON="${SAS_PYTHON:-$ENV_DIR/sas/bin/python}"
if [ -z "${SAS_DIR:-}" ]; then
    for _sas_candidate in "$ENV_DIR"/sas/xmmsas_*; do
        if [ -d "$_sas_candidate" ]; then
            export SAS_DIR="$_sas_candidate"
            break
        fi
    done
    unset _sas_candidate
fi
if [ -n "${SAS_DIR:-}" ] && [ -f "$SAS_DIR/setsas.sh" ]; then
    # shellcheck disable=SC1091
    source "$SAS_DIR/setsas.sh" >/dev/null 2>&1
fi
export SAS_CCFPATH="${SAS_CCFPATH:-$SUPPORT_DATA_DIR/xmm_ccf}"
export SAS_VERBOSITY="${SAS_VERBOSITY:-3}"
export SAS_SUPPRESS_WARNING="${SAS_SUPPRESS_WARNING:-3}"

# 3. eROSITA eSASS (eSASS4DR1)
export eSASS4DR1="${eSASS4DR1:-$ENV_DIR/esass4dr1/eSASS4DR1}"
if [ -d "$eSASS4DR1/bin" ]; then
    export PATH="$eSASS4DR1/bin:$PATH"
fi

# 4. Shared libraries from the mission conda prefixes (required by SAS and eSASS binaries)
export LD_LIBRARY_PATH="$ENV_DIR/esass4dr1/lib:$ENV_DIR/sas/lib:$ENV_DIR/heasoft/lib:${LD_LIBRARY_PATH:-}"

# 5. Calibration Database (eROSITA DR1 CalDB)
export CALDB="${CALDB:-$SUPPORT_DATA_DIR/erosita_caldb4DR1}"
export CALDBCONFIG="$CALDB/software/tools/caldb.config"
export CALDBALIAS="$CALDB/software/tools/alias_config.fits"
export SASS_CALVERS="$CALDB/data/erosita/calvers.indx"
if [ -f "$CALDB/software/tools/caldbinit.sh" ]; then
    # shellcheck disable=SC1091
    source "$CALDB/software/tools/caldbinit.sh"
fi

# 6. Restore the test Python environment at the front of PATH and strip mission PYTHONPATH entries
if [ -n "$_XGA_TEST_PYTHON_BIN" ]; then
    export PATH="$_XGA_TEST_PYTHON_BIN:$PATH"
fi
unset _XGA_TEST_PYTHON_BIN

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
