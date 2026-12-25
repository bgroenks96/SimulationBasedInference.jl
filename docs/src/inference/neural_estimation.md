# Neural (amortized) inference

```@meta
CurrentModule = SimulationBasedInference
DocTestSetup = quote
    using SimulationBasedInference
end
```

Amortized simulation-based inference trains a neural network once on many simulated
parameter/data pairs and then reuses it to infer parameters for any new observation, at
the cost of a single forward pass. This is attractive when the forward model is expensive
and many inferences over the same prior/observable are expected, or when a likelihood-free
posterior approximation is preferred to repeated MCMC.

`SimulationBasedInference` does not implement any neural estimators itself. Instead, the
[`NeuralEstimation`](@ref) wrapper exposes estimators from
[NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl) as
`SimulatorInferenceAlgorithm`s, so they plug into the standard `solve` interface just like
the ensemble and MCMC algorithms. Support is provided by the
`SimulationBasedInferenceNeuralEstimatorsExt` extension, which is loaded automatically when
`NeuralEstimators` is installed in the project environment.

## Installing the backend

`NeuralEstimators` provides the estimator *definitions*, but training runs on a numerical
backend (`Flux` or `Lux`) that you must add to your environment yourself. The extension
does not pull in a backend for you. For example:

```julia
using Pkg
Pkg.add(["NeuralEstimators", "Flux"])
```

## Basic usage

Once `NeuralEstimators` (and a backend) are loaded, wrap any supported estimator in
[`NeuralEstimation`](@ref) and pass it to `solve`. The keyword arguments to
`NeuralEstimation` are forwarded to `NeuralEstimators.train`, while the keyword arguments to
`solve` control the simulation budget and execution:

```julia
using SimulationBasedInference, NeuralEstimators, Flux

# Number of joint parameters (model + likelihood) and observable dimension.
d = length(inference_prob.u0)
d_z = length(vec(inference_prob.likelihoods.y.data))

# A summary network mapping each observation vector to an 8-dimensional embedding.
summary_network = Chain(Dense(d_z => 32, relu), Dense(32 => 8))

# A point estimator of the posterior mean. `num_summaries` is the width of the summary
# network's output (8 here), not a choice of statistic.
est = PointEstimator(d, summary_network; num_summaries=8)

# Train on 10_000 simulated (θ, Z) pairs and infer the estimate for the observed data.
sol = solve(inference_prob, NeuralEstimation(est; epochs=100); num_simulations=10_000)
```

The `result` field of the solution depends on the kind of estimator:

- `PosteriorEstimator`: an `MCMCChains.Chains` object of posterior draws in constrained
  parameter space, matching the output of the MCMC algorithms.
- `PointEstimator`, `IntervalEstimator`, `QuantileEstimator`: a [`NeuralPointEstimate`](@ref),
  whose columns are the estimate(s) in constrained space (one per probability level for
  interval/quantile estimators). Indexing returns a `ComponentVector`, so named access works:

```julia
est = IntervalEstimator(d, summary_network; num_summaries=8, probs=[0.05, 0.95])
sol = solve(inference_prob, NeuralEstimation(est; epochs=100); num_simulations=10_000)
θ_lower = sol.result[1]   # ComponentVector, e.g. θ_lower.model.α, θ_lower.y.σ
θ_upper = sol.result[2]
```

## Choosing an estimator

Any `NeuralEstimators` estimator that maps observations to parameters is supported:

| Estimator | `result` type | Description |
| --- | --- | --- |
| `PointEstimator` | `NeuralPointEstimate` | Learns a summary statistic of the posterior (e.g. the mean). |
| `IntervalEstimator` | `NeuralPointEstimate` | Learns credible intervals at the requested probability levels. |
| `QuantileEstimator` | `NeuralPointEstimate` | Learns posterior quantiles at the requested probability levels. |
| `PosteriorEstimator` | `MCMCChains.Chains` | Learns a full (flow-based) posterior approximation and draws samples from it. |

Ratio estimators (`RatioEstimator`, `TelescopingRatioEstimator`) are not yet supported and
raise an informative error. `LuxEstimator` and `Ensemble` wrappers are supported: the result
shape follows the underlying estimator, while inference runs through the wrapper itself (so
`Ensemble` members are aggregated and `LuxEstimator` parameters are used).

## Parameters, summaries, and the data transform

Training is carried out in the *unconstrained* parameter space defined by the bijector of
the joint prior (model and likelihood parameters), so the network is free to output
unbounded values. Estimates and posterior samples are mapped back to constrained space
before being returned.

By default the network input `Z` is the concatenation of the (noisy) predictions of every
likelihood, as a `d_z × K` matrix. If your summary network expects a different layout, use
the `data_transform` keyword of `solve`/`init`. For instance, a `DeepSet` summary network
expects a `Vector` of replicate matrices:

```julia
# Z arrives as a d_z × K matrix; turn each column into a 1 × d_z replicate matrix.
data_transform(Z::AbstractMatrix) = [reshape(Z[:, k], 1, :) for k in 1:size(Z, 2)]

sol = solve(inference_prob, NeuralEstimation(est); num_simulations=10_000, data_transform)
```

## Reusing and assessing the trained estimator

After solving, the trained estimator is available through [`neural_estimator`](@ref) and can
be applied directly to new observations with `NeuralEstimators.estimate`/`sampleposterior`:

```julia
est_trained = neural_estimator(sol)
```

To check calibration and accuracy, [`SBI.assess`](@ref) generates a fresh held-out set of
simulated pairs (reusing the same simulation machinery and `data_transform`) and applies
`NeuralEstimators.assess`:

```julia
using NeuralEstimators
assessment = SBI.assess(sol; num_simulations=1000)
plot(assessment)
```

Note that `assess` is intentionally not exported from `SimulationBasedInference` (to avoid a
name collision with `NeuralEstimators.assess`), so it must be called as `SBI.assess(sol)`.

## Iterating manually

As with the other algorithms, `solve` can be decomposed into `init`/`step!`/`solve!`. This is
useful when the simulation budget should be grown incrementally:

```julia
solver = init(inference_prob, NeuralEstimation(est; epochs=100); num_simulations=10_000, rng=rng)
step!(solver)      # simulate the training/validation sets and train
sol = solve!(solver)   # apply the trained estimator to the observed data
```

```@docs; canonical=false
NeuralEstimation
NeuralPointEstimate
neural_estimator
assess
```
