#!/usr/bin/env bash
# Self-contained relocatable launcher for the PAOS `humanoiddojo_benchmark` Node.
#
# Layout inside `humanoiddojo_benchmark-<version>-linux-x86_64.tar.gz`:
#   humanoiddojo_benchmark/
#   ├── humanoiddojo_benchmark       # this script (0755)
#   ├── app/
#   │   ├── main.py
#   │   ├── config.py
#   │   ├── result.py
#   │   ├── _core/
#   │   ├── bench_tool/
#   │   ├── adapters/
#   │   ├── scripts/
#   │   └── upstream_dojo/
#   └── runtime/
#       ├── verify.py
#       └── env/
#           ├── .python-version
#           ├── pyproject.toml
#           ├── uv.lock
#           ├── python/              # bundled standalone CPython 3.12 (--bundle-env)
#           └── venv/                # bundled relocatable venv (--bundle-env)
#
# Supported CLI flags:
#   --check-env          Verify runtime imports, scoring locks, and optional assets.
#   --require-assets     Used with --check-env to also verify external cache assets.
#   --require-isaac      Used with --check-env to also verify Isaac Sim 5.1 Python 3.11.
#   --prepare            Ensure unbundled uv venv is synced (no-op if bundled) and exit.
#   --prepare-resources  Download & assemble HumanoidDojo scenes + GEAR-SONIC controllers.
set -euo pipefail

NODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${NODE_ROOT}/app"
RUNTIME_DIR="${NODE_ROOT}/runtime"
ENV_DIR="${RUNTIME_DIR}/env"

unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE CONDA_PREFIX VIRTUAL_ENV || true
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"

if [[ -d "${ENV_DIR}/python" ]]; then
  while IFS= read -r libdir; do
    export LD_LIBRARY_PATH="${libdir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  done < <(find "${ENV_DIR}/python" -maxdepth 3 -type d -name lib 2>/dev/null || true)
fi

resolve_python() {
  if [[ -x "${ENV_DIR}/venv/bin/python" ]]; then
    echo "${ENV_DIR}/venv/bin/python"
    return 0
  fi

  if ! command -v uv >/dev/null 2>&1; then
    echo "[humanoiddojo_benchmark] ERROR: bundled venv not found and 'uv' is not in PATH." >&2
    return 1
  fi

  local lock_hash="nolock"
  if [[ -f "${ENV_DIR}/uv.lock" ]]; then
    lock_hash="$(sha256sum "${ENV_DIR}/uv.lock" 2>/dev/null | awk '{print substr($1,1,16)}' || shasum -a 256 "${ENV_DIR}/uv.lock" | awk '{print substr($1,1,16)}')"
  fi
  local cache_root="${XDG_CACHE_HOME:-${HOME}/.cache}/phyagentos/humanoiddojo_benchmark/${lock_hash}"
  local venv_dir="${cache_root}/venv"
  local stamp="${venv_dir}/.synced"

  if [[ ! -x "${venv_dir}/bin/python" || ! -f "${stamp}" ]]; then
    mkdir -p "${cache_root}"
    local sync_args=(sync --project "${ENV_DIR}" --no-dev)
    if [[ -f "${ENV_DIR}/uv.lock" ]]; then
      sync_args+=(--frozen)
    fi
    UV_PROJECT_ENVIRONMENT="${venv_dir}" uv "${sync_args[@]}" >&2
    touch "${stamp}"
  fi
  echo "${venv_dir}/bin/python"
}

MODE="run"
CHECK_ARGS=()
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-env)
      MODE="check"
      shift
      ;;
    --require-assets)
      CHECK_ARGS+=("--require-assets")
      shift
      ;;
    --require-isaac)
      CHECK_ARGS+=("--require-isaac")
      shift
      ;;
    --prepare)
      MODE="prepare"
      shift
      ;;
    --prepare-resources)
      MODE="prepare_resources"
      shift
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

PYTHON_BIN="$(resolve_python)"

if [[ "${MODE}" == "prepare" ]]; then
  echo "[humanoiddojo_benchmark] runtime ready: ${PYTHON_BIN}"
  exit 0
fi

if [[ "${MODE}" == "prepare_resources" ]]; then
  exec "${PYTHON_BIN}" -s -u "${APP_DIR}/scripts/resource_prepare.py" "${PASSTHROUGH[@]}"
fi

if [[ "${MODE}" == "check" ]]; then
  exec "${PYTHON_BIN}" -s -u "${RUNTIME_DIR}/verify.py" --app-dir "${APP_DIR}" "${CHECK_ARGS[@]}" "${PASSTHROUGH[@]}"
fi

exec "${PYTHON_BIN}" -s -u "${APP_DIR}/main.py" "${PASSTHROUGH[@]}"
