export NeuralEstimation, NeuralPointEstimate, neural_estimator

"""
    NeuralEstimation{estType,kwargType} <: SimulatorInferenceAlgorithm

Wraps a [NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl)
estimator (e.g. `PointEstimator`, `IntervalEstimator`, `QuantileEstimator`, or
`PosteriorEstimator`) as a `SimulatorInferenceAlgorithm`, enabling amortized
(neural) simulation-based inference through the standard `init`/`step!`/`solve!`
interface.

The `init`/`step!`/`solve!` methods are defined in the
`SimulationBasedInferenceNeuralEstimatorsExt` extension and are only available when
`NeuralEstimators` is loaded:

```julia
using SimulationBasedInference, NeuralEstimators, Flux
est = PointEstimator(d, summary_network; num_summaries = num_summaries)
sol = solve(inference_prob, NeuralEstimation(est); num_simulations = 10_000)
```

Keyword arguments given to this constructor are forwarded to `NeuralEstimators.train`.

See also: `NeuralPointEstimate`, `neural_estimator`, `assess`.
"""
struct NeuralEstimation{estType,kwargType} <: SimulatorInferenceAlgorithm
    "The wrapped `NeuralEstimators.AbstractNeuralEstimator` (untrained)"
    estimator::estType

    "Keyword arguments forwarded to `NeuralEstimators.train`"
    train_kwargs::kwargType

    """
    Mutable cell holding the `NeuralEstimationSolver` created by `init`, which in turn
    holds the trained estimator once `step!` has run (initially `nothing`).

    This is the single piece of mutable state on the otherwise immutable algorithm
    object, and it is what lets `neural_estimator(sol)` and `assess(sol)` recover the
    trained estimator from the solution. Because it is stored on the algorithm, reusing
    the *same* `NeuralEstimation` instance across two `init` calls overwrites the first
    solver; construct a fresh `NeuralEstimation` per problem if you need both solutions
    to stay live.
    """
    state::Base.RefValue{Any}
end

function NeuralEstimation(estimator, train_kwargs)
    return NeuralEstimation(estimator, train_kwargs, Ref{Any}(nothing))
end

NeuralEstimation(estimator; kwargs...) = NeuralEstimation(estimator, (; kwargs...))

"""
    NeuralPointEstimate{T,axesType}

Result of a neural point, interval, or quantile estimator (see [`NeuralEstimation`](@ref)).

`estimates` is a `d × T` matrix of estimates in *constrained* parameter space, one
column per probability level (`probs == [NaN]` with a single column for a
`PointEstimator`). Rows correspond to the joint parameter vector (model parameters
followed by likelihood parameters), labelled by `labels(u0)` of the inference problem.

Indexing a `NeuralPointEstimate` returns the `j`-th column as a `ComponentVector`
with the axes of the inference problem's `u0`, so that named access works:

```julia
sol = solve(inference_prob, NeuralEstimation(IntervalEstimator(...)); ...)
θ_lower = sol.result[1]   # ComponentVector with θ_lower.model.x, θ_lower.y.σ, ...
θ_upper = sol.result[2]
```
"""
struct NeuralPointEstimate{T,axesType}
    "d × T matrix of estimates in constrained parameter space"
    estimates::Matrix{T}

    "probability levels of the columns (NaN for a plain point estimate)"
    probs::Vector{Float64}

    "axes of the inference problem's `u0`, used to reconstruct `ComponentVector`s"
    ax::axesType
end

Base.getindex(r::NeuralPointEstimate, j::Integer) = ComponentVector(r.estimates[:, j], r.ax)
Base.size(r::NeuralPointEstimate) = size(r.estimates)
Base.length(r::NeuralPointEstimate) = size(r.estimates, 2)

function Base.show(io::IO, ::MIME"text/plain", r::NeuralPointEstimate)
    d, T = size(r)
    println(io, "NeuralPointEstimate: $d parameters × $T probability level(s)")
    println(io, "    probs: $(r.probs)")
    print(io, "    estimates:")
    show(io, "text/plain", r.estimates)
    return nothing
end

"""
    neural_estimator(sol::SimulatorInferenceSolution)

Return the trained `NeuralEstimators` estimator associated with a solution obtained
using [`NeuralEstimation`](@ref). Requires `using NeuralEstimators`.
"""
function neural_estimator end

"""
    SBI.assess(sol::SimulatorInferenceSolution; kwargs...)

Assess the calibration and accuracy of a trained neural estimator by generating a
held-out set of simulated parameters and data from the inference problem and applying
`NeuralEstimators.assess`. Requires `using NeuralEstimators`.

This generic is intentionally not exported (to avoid a name collision with
`NeuralEstimators.assess`); call it as `SBI.assess(sol)`.
"""
function assess end
