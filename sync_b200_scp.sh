#!/usr/bin/env bash
set -euo pipefail

remote_host='b200-2'
remote_dir='/opt/dlami/nvme/home/lihongbin/sparse_gemm'
local_parent='/home/lihongbin/project'
local_dir="$local_parent/sparse_gemm"
interval="${1:-60}"
ssh_options=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15
             -o ServerAliveCountMax=3)

if (( $# > 1 )) || [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Usage: %s [interval_seconds]\n' "$0" >&2
  exit 2
fi

mkdir -p -- "$local_parent"
scratch=$(mktemp -d)
cleanup() {
  for file in "$scratch"/{remote,local,changes}; do
    if [[ -f "$file" ]]; then unlink -- "$file"; fi
  done
  rmdir -- "$scratch"
}
trap cleanup EXIT
trap 'exit 0' INT TERM

make_manifest() (
  set -o pipefail
  cd -- "$1" || exit
  {
    find -L . -type d -printf 'directory %p\0' &&
      find -L . -type f -exec sha256sum --zero -- {} +
  } | LC_ALL=C sort -z
)

remote_manifest() {
  {
    printf 'set -euo pipefail\n'
    declare -f make_manifest
    printf 'make_manifest "$1"\n'
  } | ssh "${ssh_options[@]}" "$remote_host" "bash -s -- '$remote_dir'"
}

local_manifest() {
  if [[ -d "$local_dir" ]]; then
    make_manifest "$local_dir"
  fi
}

while true; do
  printf '[%s] Checking hashes on %s\n' "$(date '+%F %T')" "$remote_host"
  if ! remote_manifest >"$scratch/remote" || ! local_manifest >"$scratch/local" ||
      ! LC_ALL=C comm -z -23 "$scratch/remote" "$scratch/local" >"$scratch/changes"; then
    printf '[%s] Hash check failed. Retrying in %s seconds.\n' \
      "$(date '+%F %T')" "$interval" >&2
  elif [[ ! -s "$scratch/changes" ]]; then
    printf '[%s] No remote changes\n' "$(date '+%F %T')"
  elif scp -pr "${ssh_options[@]}" "$remote_host:$remote_dir" "$local_parent/"; then
    printf '[%s] Sync complete\n' "$(date '+%F %T')"
  else
    status=$?
    printf '[%s] scp failed (exit %d). Retrying in %s seconds.\n' \
      "$(date '+%F %T')" "$status" "$interval" >&2
  fi
  sleep "$interval"
done
