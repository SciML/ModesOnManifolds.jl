using Test

# `MOM_TEST_FILES=test_ball.jl,test_cad.jl` runs only those files; unset runs them all.
files = sort(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(@__DIR__)))
selected = split(get(ENV, "MOM_TEST_FILES", ""), ','; keepempty = false)
isempty(setdiff(selected, files)) || error("MOM_TEST_FILES names no test file: $(setdiff(selected, files))")
isempty(selected) || filter!(in(selected), files)

@testset "ModesOnManifoldsCore" begin
    for file in files
        @testset "$file" begin
            include(joinpath(@__DIR__, file))
        end
    end
end
