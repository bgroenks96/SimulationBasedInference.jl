using Test

include("test_problems.jl")

@testset "Simulation data storage" begin
    include("storage_tests.jl")
end

@testset "Observables" begin
    include("observables_tests.jl")
end

@testset "Priors" begin
    include("prior_tests.jl")
end

@testset "Likelihoods" begin
    include("likelihood_tests.jl")
end

@testset "Problem interface" begin
    include("problem_tests.jl")
end

@testset "Ensembles" begin
    include("ensembles/runtests.jl")
end

@testset "Turing integration" begin
    include("TuringExt/turing_tests.jl")
end

@testset "NeuralEstimators integration" begin
    include("NeuralEstimatorsExt/neural_estimation_tests.jl")
end

@testset "Regression tests" begin
    include("issues/regression_tests.jl")
end
