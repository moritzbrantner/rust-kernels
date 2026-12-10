#!/usr/bin/env bash
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"

# Cargo owns the exact library version; the runner must match its protocol.
benchmark_version() {
  python3 -c 'import re, sys, tomllib
value = tomllib.load(sys.stdin.buffer).get("workspace", {}).get("dependencies", {}).get("gungraun")
if value is not None:
    if not isinstance(value, str) or not re.fullmatch(r"=\d+\.\d+\.\d+", value):
        sys.exit("gungraun must have an exact workspace dependency pin")
    print(value[1:])'
}
runner_version="$(benchmark_version < Cargo.toml)"
: "${runner_version:?Missing workspace gungraun pin}"
if [[ $# == 1 && "${1:-}" == "--runner-version" ]]; then
  printf '%s\n' "$runner_version"
  exit
fi
if [[ "${1:-}" == "--install-runner" ]]; then
  cargo install gungraun-runner --version "=$runner_version" --locked
  exit
fi
if [[ $# != 0 ]]; then
  printf 'Usage: %s [--runner-version|--install-runner]\n' "$0" >&2
  exit 2
fi
actual_runner="$(gungraun-runner --version)"
if [[ "${actual_runner##* }" != "$runner_version" ]]; then
  printf 'Expected gungraun-runner %s, got %s; run %s --install-runner\n' \
    "$runner_version" "$actual_runner" "$0" >&2
  exit 1
fi

artifact_dir="$root/.artifacts/performance-smoke"
target_dir="$root/target/performance-smoke"
baseline_target_dir="$target_dir/baseline"
candidate_target_dir="$target_dir/candidate"
mkdir -p "$artifact_dir" "$baseline_target_dir" "$candidate_target_dir"

{
  printf 'repository=%s\n' "$(git remote get-url origin 2>/dev/null || printf unknown)"
  printf 'candidate=%s\n' "$(git rev-parse HEAD)"
  printf 'baseline=%s\n' "${PERF_BASE_SHA:-none}"
  printf 'rustflags=%s\n' "${RUSTFLAGS:-}"
  printf 'baseline_cargo_target_dir=%s\n' "$baseline_target_dir"
  printf 'candidate_cargo_target_dir=%s\n' "$candidate_target_dir"
  if [[ -f Cargo.lock ]]; then
    printf 'cargo_lock_sha256=%s\n' "$(sha256sum Cargo.lock | cut -d' ' -f1)"
  else
    printf 'cargo_lock=absent\n'
  fi
  rustc -vV
  cargo -V
  valgrind --version
  printf 'gungraun-runner=%s\n' "$actual_runner"
  uname -srm
} > "$artifact_dir/fingerprint.txt"

# Compare only matching benchmark protocols (5% soft Ir limit, fail fast).
# A framework migration or version change explicitly seeds a new baseline.
benches=(
  "search-kernels:crates/search-kernels/benches/performance_smoke.rs"
  "geometry-kernels:crates/geometry-kernels/benches/performance_smoke.rs"
)
base_sha="${PERF_BASE_SHA:-}"
base_version=""
if [[ -n "$base_sha" ]]; then
  base_version="$(git show "$base_sha:Cargo.toml" | benchmark_version)"
fi
baseline_name="pr_base"
baseline_dir=""

cleanup() {
  if [[ -n "$baseline_dir" ]]; then
    git worktree remove --force "$baseline_dir" >/dev/null 2>&1 || true
    rm -rf "$(dirname "$baseline_dir")"
  fi
}
trap cleanup EXIT

for entry in "${benches[@]}"; do
  package="${entry%%:*}"
  bench_path="${entry#*:}"
  if [[ -n "$base_sha" && "$base_version" == "$runner_version" ]] \
    && git cat-file -e "$base_sha:$bench_path" 2>/dev/null; then
    if [[ -z "$baseline_dir" ]]; then
      baseline_dir="$(mktemp -d)/base"
      git worktree add --detach "$baseline_dir" "$base_sha" >/dev/null
    fi
    (
      cd "$baseline_dir"
      CARGO_TARGET_DIR="$baseline_target_dir" \
        cargo bench -p "$package" --bench performance_smoke -- --save-baseline="$baseline_name"
    ) 2>&1 | tee "$artifact_dir/$package-baseline.log"

    if [[ ! -d "$baseline_target_dir/gungraun" ]]; then
      printf 'Expected Gungraun baseline output under %s/gungraun\n' "$baseline_target_dir" >&2
      exit 1
    fi

    # Keep compilation artifacts isolated between the detached base worktree and
    # the candidate checkout. Sharing one Cargo target directory can let Cargo
    # reuse the base benchmark executable because both builds have the same
    # package name and target. Only copy Gungraun's saved baseline data so the
    # candidate is rebuilt from HEAD while still comparing against the base.
    rm -rf "$candidate_target_dir/gungraun"
    cp -a "$baseline_target_dir/gungraun" "$candidate_target_dir/gungraun"
    CARGO_TARGET_DIR="$candidate_target_dir" \
      cargo bench -p "$package" --bench performance_smoke -- --baseline="$baseline_name" \
      2>&1 | tee "$artifact_dir/$package-candidate.log"
  else
    printf '%s: no compatible base benchmark (base framework version=%s, candidate=%s); seeding performance-smoke contract.\n' \
      "$package" "${base_version:-none}" "$runner_version" | tee "$artifact_dir/$package-baseline.log"
    CARGO_TARGET_DIR="$candidate_target_dir" \
      cargo bench -p "$package" --bench performance_smoke -- --save-baseline=seed \
      2>&1 | tee "$artifact_dir/$package-candidate.log"
  fi
done
