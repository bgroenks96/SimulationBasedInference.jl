using SimulationBasedInference

using Bijectors
using ComponentArrays
using Distributions
using Flux
using MCMCChains
using NeuralEstimators
using Random
using SciMLBase: EnsembleSerial, EnsembleThreads
using Test

# Lux is only needed to build a Lux summary network (qualified as `Lux.Chain`/`Lux.Dense`
# to avoid clashing with Flux's `Chain`/`Dense`); loading it also loads the NeuralEstimators
# Lux extension, which is what wraps trained Lux networks in a `LuxEstimator`.
import Lux

# NeuralEstimators has no `rng` argument and relies on the global RNG, so seed it here.
Random.seed!(1234)

# Small helper: a compact MLP summary network mapping the d_z observables to `num_summaries`.
_summary_network(d_z, num_summaries) = Chain(Dense(d_z, 8, gelu), Dense(8, num_summaries, gelu))

# Common training options: tiny budget, CPU only, no checkpointing, quiet.
const NE_TRAIN = (epochs=2, verbose=false, use_gpu=false, savepath=nothing)

@testset "NeuralEstimation: PointEstimator" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = PointEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    # every training + validation simulation is stored
    @test length(sol.storage) == 200 + 50
    # the trained estimator survives on the solution
    @test neural_estimator(sol) isa PointEstimator
    # result is a point estimate reconstructable as a ComponentVector
    result = sol.result
    @test result isa NeuralPointEstimate
    @test size(result.estimates, 1) == d
    θ = result[1]
    @test θ isa ComponentVector
    @test propertynames(θ.model) == (:x, :b)
    @test all(isfinite, Array(θ))
    # σ (a likelihood parameter with positive support) is mapped back to the constrained space
    @test θ.y.σ > 0
end

@testset "NeuralEstimation: IntervalEstimator" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = IntervalEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    result = sol.result
    @test result isa NeuralPointEstimate
    @test size(result.estimates, 2) == 2
    @test result.probs == [0.025, 0.975]
    θ_lower = result[1]
    @test θ_lower isa ComponentVector
    # lower bound should not exceed upper bound for the model parameters
    @test all(Array(result[1]) .<= Array(result[2]))
end

@testset "NeuralEstimation: QuantileEstimator" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    probs = [0.1, 0.5, 0.9]
    est = QuantileEstimator(d, _summary_network(d_z, 8); num_summaries=8, probs)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    result = sol.result
    @test result isa NeuralPointEstimate
    @test size(result.estimates, 2) == length(probs)
    @test result.probs == probs
end

@testset "NeuralEstimation: RatioEstimator unsupported" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = RatioEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    @test_throws ArgumentError init(prob, NeuralEstimation(est); num_simulations=10)
end

@testset "NeuralEstimation: PosteriorEstimator" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    N = 50
    est = PosteriorEstimator(d, _summary_network(d_z, 8); num_summaries=8, q=GaussianMixture)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, num_posterior_samples=N, rng=MersenneTwister(0))
    sol = solve!(solver)
    chain = sol.result
    @test chain isa Chains
    @test size(chain, 1) == N
    @test size(chain, 2) == d
    @test String.(names(chain)) == String.(labels(prob.u0))
    # the inverse bijector has been applied: σ > 0 for every draw
    @test all(chain[:, "y.σ", 1] .> 0)
end

@testset "NeuralEstimation: assess" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = PointEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    assessment = SimulationBasedInference.assess(sol; num_simulations=50, use_gpu=false)
    @test assessment isa Assessment
    @test all(isfinite, rmse(assessment).rmse)
end

@testset "NeuralEstimation: DeepSet summary network" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    # reshape the d_z × K prediction matrix into a Vector of 1 × d_z replicate matrices
    data_transform(Z::AbstractMatrix) = [reshape(Z[:, k], 1, :) for k in 1:size(Z, 2)]
    ψ = Chain(Dense(1, 8, gelu), Dense(8, 8, gelu))
    ds = DeepSet(ψ; latent_dim=8, output_dim=8)
    est = PointEstimator(ds, d; num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, data_transform, rng=MersenneTwister(0))
    sol = solve!(solver)
    @test sol.result isa NeuralPointEstimate
    @test all(isfinite, sol.result.estimates)
end

@testset "NeuralEstimation: EnsembleThreads execution" begin
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = PointEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    num_simulations, num_validation = 200, 50
    solver = init(
        prob, alg;
        num_simulations, num_validation,
        ensalg=EnsembleThreads(),
        rng=MersenneTwister(0),
    )
    sol = solve!(solver)
    @test length(sol.storage) == num_simulations + num_validation
    # observables are concatenated along a new ensemble dimension
    obs = get_observables(sol)
    @test keys(obs) == (:y,)
    @test size(obs.y, ndims(obs.y)) == num_simulations + num_validation
end

# A Lux summary network (qualified: Flux's `Chain`/`Dense` are already in scope).
_lux_network(d_z, num_summaries) = Lux.Chain(Lux.Dense(d_z, 8, gelu), Lux.Dense(8, num_summaries, gelu))

@testset "NeuralEstimation: Lux backend (LuxEstimator)" begin
    # `train` wraps a Lux network in a `LuxEstimator`; the result must be built by calling
    # NeuralEstimators on that wrapper (which carries ps/st), not on the bare Lux network.
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = PointEstimator(d, _lux_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    @test neural_estimator(sol) isa LuxEstimator
    @test sol.result isa NeuralPointEstimate
    @test all(isfinite, sol.result.estimates)
end

@testset "NeuralEstimation: Ensemble of PointEstimators" begin
    # The result must aggregate over all members (via the wrapper), not use only the first.
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    est = Ensemble([PointEstimator(d, _summary_network(d_z, 8); num_summaries=8) for _ in 1:2])
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    trained = neural_estimator(sol)
    @test trained isa Ensemble
    @test length(trained) == 2
    @test sol.result isa NeuralPointEstimate
    @test all(isfinite, sol.result.estimates)
end

@testset "NeuralEstimation: Ensemble of PosteriorEstimators" begin
    # `sampleposterior` is not defined for `Ensemble`, so the extension pools member draws.
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    d = length(prob.u0)
    d_z = length(vec(prob.likelihoods.y.data))
    N = 40
    est = Ensemble([PosteriorEstimator(d, _summary_network(d_z, 8); num_summaries=8, q=GaussianMixture) for _ in 1:2])
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, num_posterior_samples=N, rng=MersenneTwister(0))
    sol = solve!(solver)
    chain = sol.result
    @test chain isa Chains
    @test size(chain, 1) == N
    @test size(chain, 2) == d
    @test all(chain[:, "y.σ", 1] .> 0)
end

@testset "NeuralEstimation: likelihood without a prior" begin
    # An `ImplicitLikelihood` has no auxiliary-parameter prior, so the joint prior has no
    # entry for it; `simulate!` must call `sample_prediction` without the noise scale.
    rng = MersenneTwister(1234)
    prob = evensen_scalar_nonlinear(; n_obs=20, rng)
    # rebuild the problem with an implicit (noise-free) likelihood on the same observable
    lik = ImplicitLikelihood(prob.forward_prob.observables.y, prob.likelihoods.y.data)
    prob = SimulatorInferenceProblem(prob.forward_prob, nothing, prob.prior.model, lik)
    d = length(prob.u0)
    @test d == 2  # only the model parameters (x, b); no σ
    d_z = length(vec(prob.likelihoods.y.data))
    est = PointEstimator(d, _summary_network(d_z, 8); num_summaries=8)
    alg = NeuralEstimation(est; NE_TRAIN...)
    solver = init(prob, alg; num_simulations=200, num_validation=50, rng=MersenneTwister(0))
    sol = solve!(solver)
    @test sol.result isa NeuralPointEstimate
    @test size(sol.result.estimates, 1) == d
    @test all(isfinite, sol.result.estimates)
end
