#!/usr/bin/env bash
set -euo pipefail

if (($# != 5)); then
    echo "usage: $0 SOURCE_100M JOB_ROOT TMPFS_SCRATCH VAMANA_BUILDER STARLING_B4_PARTITIONER" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(realpath -- "$1")
job=$(realpath -- "$2")
scratch=$(realpath -- "$3")
builder=$(realpath -- "$4")
partitioner=$(realpath -- "$5")
build_cpus=${BIGANN_BUILD_CPUS:-0-31}
build_threads=${BIGANN_BUILD_THREADS:-32}
ldg_threads=${BIGANN_LDG_THREADS:-24}
ldg_timeout=${BIGANN_LDG_TIMEOUT:-600}

mkdir -p -- "$job/inputs" "$job/logs" "$scratch/native"
exec 9>>"$job/prepare.lock"
flock -n 9
if [[ -n ${BIGANN_BENCHMARK_LOCK:-} ]]; then
    exec 8>>"$BIGANN_BENCHMARK_LOCK"
    flock 8
fi

out=$job/inputs
log=$job/logs
prefix=$scratch/native/ann
memory_graph=$scratch/native/vamana.mem.index
partition=$scratch/starling.p4
[[ ! -s $out/ready.json ]] || { echo "Inputs already prepared at $out"; exit 0; }
[[ ! -e $out/vectors.json ]] || [[ -s $out/base.10m.u8bin ]]
export LC_ALL=C OMP_DYNAMIC=false OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
helper=(python3 -B "$script_dir/prepare_inputs.py")

stamp() { printf '%s  %s\n' "$(date -Is)" "$*"; }

if [[ ! -s $out/vectors.json ]]; then
    stamp 'Preparing 10M vectors, public query cohorts and exact ground truth'
    "${helper[@]}" vectors "$source_dir" "$out" >"$log/vectors.log" 2>&1
fi

if [[ ! -f $scratch/native/build.ok ]]; then
    if [[ -e ${prefix}_disk.index || -e ${prefix}_pq_pivots.bin || -e ${prefix}_pq_compressed.bin ]]; then
        echo "Incomplete native attempt in $scratch/native. Use a new scratch directory to retry." >&2
        exit 1
    fi
    stamp "Building Vamana R32 Lbuild100 and M16 PQ on CPUs $build_cpus"
    /usr/bin/time -v taskset -c "$build_cpus" "$builder" --data_type uint8 --dist_fn l2 \
        --data_path "$out/base.10m.u8bin" --index_path_prefix "$prefix" -R 32 -L 100 \
        -T "$build_threads" -B 0.16 -M 24 --QD 16 >"$log/vamana.log" 2>&1
    : >"$scratch/native/build.ok"
fi

if [[ ! -f $scratch/native/export.ok ]]; then
    stamp 'Validating native graph and exporting M16 pivot sidecars'
    "${helper[@]}" graph "$out" "$prefix" "$memory_graph" >"$log/native-export.log" 2>&1
    : >"$scratch/native/export.ok"
fi

if [[ ! -f $scratch/partition.ok ]]; then
    stamp "Applying official Starling LDG with four nodes per page and $ldg_threads threads"
    status=0
    /usr/bin/time -v timeout --signal=TERM --kill-after=15 "$ldg_timeout" \
        taskset -c "$build_cpus" "$partitioner" --data_type uint8 --index_file "$memory_graph" \
        --gp_file "$partition" --use_disk 0 -B 4 -T "$ldg_threads" --ldg_times 1 >"$log/starling.log" 2>&1 || status=$?
    if ((status != 0)); then
        # The historical wrapper can wait during shutdown after closing its complete output.
        if ((status != 124 && status != 137)) || ! rg -q 'select pid nums' "$log/starling.log"; then
            exit "$status"
        fi
        stamp "Starling timed out after writing its partition (status $status), validating the complete file"
    fi
    : >"$scratch/partition.ok"
fi

stamp 'Validating the Starling permutation and hashing experiment inputs'
"${helper[@]}" finish "$out" "$prefix" "$memory_graph" "$partition" "$builder" "$partitioner" \
    >"$log/input-audit.log" 2>&1
stamp "Inputs ready in $out"
