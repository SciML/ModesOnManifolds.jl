#!/bin/bash
# All sweeps, one at a time so that timings do not compete with each other.
# Two passes; the plot pools them.
#   bench/wpd/run_all.sh [burgers|allencahn|advection|rd3|sphere|front|varadv]...
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 JULIA_PKG_GC_AUTO=false
results=$(realpath -m ../results/wpd)
[ $# -eq 0 ] && set -- burgers allencahn advection rd3 sphere front varadv
for pass in 1 2; do
    export WPD_RESULTS=$results
    [ $pass = 2 ] && export WPD_RESULTS=$results/pass2
    for problem in "$@"; do
        if [ $problem = sphere ]; then
            scripts="ours/sphere.jl ferrite/sphere.jl" args=
        else
            scripts="ours/run.jl ferrite/run.jl mol/mol_fourier.jl mol/mol_fd.jl" args=$problem
        fi
        # the plain Julia finite differences, for the jump and the front only
        case $problem in front|varadv) scripts="fd/run.jl $scripts" ;; esac
        for script in $scripts; do
            env=${script%/*}
            [ $env = fd ] && env=ferrite
            echo "== pass $pass $script $problem, load $(cut -d' ' -f1-3 /proc/loadavg)"
            julia -t 4 --startup-file=no --project="$env" "$script" $args
        done
        julia --startup-file=no --project=plot plot/plot.jl
        echo "== done pass $pass $problem"
    done
done
