#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-all}"
DATA_ROOT="${2:-data}"
CACHE_DIR="${DATA_CACHE_DIR:-${DATA_ROOT}/.downloads}"
KEEP_ARCHIVES="${KEEP_ARCHIVES:-0}"

mkdir -p "${DATA_ROOT}" "${CACHE_DIR}"

fetch_tar() {
  local name="$1"
  local url="$2"
  local archive="${CACHE_DIR}/${name}.tar"

  if [[ -d "${DATA_ROOT}/${name}" ]]; then
    echo "${name}: already present"
    return
  fi
  wget -nv -c "${url}" -O "${archive}"
  tar -xf "${archive}" -C "${DATA_ROOT}"
  [[ "${KEEP_ARCHIVES}" == "1" ]] || rm -f "${archive}"
}

fetch_domainnet() {
  local target="${DATA_ROOT}/domainnet"
  local base="https://csr.bu.edu/ftp/visda/2019/multi-source"
  local domain url archive

  mkdir -p "${target}"
  for domain in clipart infograph painting real sketch; do
    if [[ -d "${target}/${domain}" ]]; then
      echo "domainnet/${domain}: already present"
      continue
    fi
    if [[ "${domain}" == "clipart" || "${domain}" == "painting" ]]; then
      url="${base}/groundtruth/${domain}.zip"
    else
      url="${base}/${domain}.zip"
    fi
    archive="${CACHE_DIR}/domainnet-${domain}.zip"
    wget -nv -c "${url}" -O "${archive}"
    unzip -q "${archive}" -d "${target}"
    [[ "${KEEP_ARCHIVES}" == "1" ]] || rm -f "${archive}"
  done
}

prepare_one() {
  case "$1" in
    cifar100)
      mkdir -p "${DATA_ROOT}/cifar100"
      echo "cifar100: torchvision downloads it during the first run"
      ;;
    imagenet-a)
      fetch_tar \
        "imagenet-a" \
        "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar"
      ;;
    imagenet-r)
      fetch_tar \
        "imagenet-r" \
        "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar"
      ;;
    domainnet)
      fetch_domainnet
      ;;
    *)
      echo "unknown dataset: $1" >&2
      exit 2
      ;;
  esac
}

if [[ "${DATASET}" == "all" ]]; then
  for item in cifar100 imagenet-a imagenet-r domainnet; do
    prepare_one "${item}"
  done
else
  prepare_one "${DATASET}"
fi

python scripts/check_data.py --root "${DATA_ROOT}" --dataset "${DATASET}"
