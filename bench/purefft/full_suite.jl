# julia bench/purefft/full_suite.jl [file args...]: a test run with the BLAS and
# package-GC settings for the shared machine.
file, args = isempty(ARGS) ? ("test/runtests.jl", String[]) : (ARGS[1], ARGS[2:end])
project = startswith(file, "test/") && "--cuda" in args ? "bench" : "test"
command = `$(Base.julia_cmd()) --startup-file=no --project=$project -t 4 $file $args`
exit(run(ignorestatus(addenv(command, "OPENBLAS_NUM_THREADS" => "1", "JULIA_PKG_GC_AUTO" => "false"))).exitcode)
