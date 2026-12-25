"""
    NeuralEstimationSolver{probType,algType,storageType,ensalgType,rngType}

Mutable solver for the [`NeuralEstimation`](@ref) algorithm. Holds the (in-progress)
solution, the batch forward-solve execution algorithm, the simulation budget, the
optional data transform, the trained estimator, and the cached training/validation sets.
"""
mutable struct NeuralEstimationSolver{probType,algType,storageType,ensalgType,rngType}
    "The (in-progress) solution; carries the problem, algorithm, simulation storage, and result"
    sol::SimulatorInferenceSolution{algType,probType,storageType}

    "Execution algorithm for the batch forward solve (`EnsembleSerial()`, `EnsembleThreads()`, ...)"
    ensalg::ensalgType

    "Number of simulated (θ, Z) pairs used for training"
    num_simulations::Int

    "Number of held-out pairs used for early stopping during training"
    num_validation::Int

    "Number of posterior draws produced when the estimator is a `PosteriorEstimator`"
    num_posterior_samples::Int

    "Callable applied to the `d_z × K` prediction matrix before it reaches the estimator"
    data_transform

    "Random number generator for prior sampling and observation noise"
    rng::rngType

    "Whether training has completed (set by `step!`)"
    trained::Bool

    "Estimator used for inference: the untrained one until `step!` replaces it with the trained one"
    estimator

    "`d × K` matrix of unconstrained training parameters, or `nothing` before `step!`"
    Θ_train::Union{Nothing,Matrix{Float32}}

    "Training data in the layout produced by `data_transform`, or `nothing` before `step!`"
    Z_train

    "`d × K_val` matrix of unconstrained validation parameters, or `nothing` before `step!`"
    Θ_val::Union{Nothing,Matrix{Float32}}

    "Validation data in the layout produced by `data_transform`, or `nothing` before `step!`"
    Z_val

    "NamedTuple of keyword arguments forwarded to the batch forward solve"
    solve_kwargs
end

"""
    _check_estimator(est)

Raise an informative error for estimator kinds that are not yet supported. Unwraps
`LuxEstimator` and inspects the first member of an `Ensemble`.
"""
function _check_estimator(est)
    if est isa NeuralEstimators.RatioEstimator || est isa NeuralEstimators.TelescopingRatioEstimator
        throw(ArgumentError(
            "Ratio estimators (`RatioEstimator`, `TelescopingRatioEstimator`) are not yet " *
            "supported by the NeuralEstimation interface.",
        ))
    elseif est isa NeuralEstimators.LuxEstimator
        _check_estimator(est.estimator)
    elseif est isa NeuralEstimators.Ensemble
        isempty(est.estimators) && throw(ArgumentError("Cannot use an empty `Ensemble` of estimators."))
        _check_estimator(first(est.estimators))
    end
    return nothing
end

"""
    _estimator_kind(est)

Reduce a possibly wrapped estimator to the underlying estimator used for *result* dispatch.
`LuxEstimator` (added automatically by `NeuralEstimators.train` for Lux networks) and
`Ensemble` are transparent wrappers, so the result shape is decided by the member
estimator. The NeuralEstimators inference calls are made on the original wrapper, which
forwards them (`Ensemble` aggregates `estimate` across members; `sampleposterior` is not
defined for `Ensemble`, so `_posterior_draws` pools the member draws instead).
"""
_estimator_kind(est::NeuralEstimators.LuxEstimator) = _estimator_kind(est.estimator)
_estimator_kind(est::NeuralEstimators.Ensemble) = _estimator_kind(first(est.estimators))
_estimator_kind(est) = est

"""
    _model_params(prob, Θ)

Map a `d × K` matrix of *unconstrained* joint parameters to the `d_model × K` matrix of
forward-model parameters by applying the inverse bijector followed by the model forward map.
"""
function _model_params(prob, Θ)
    f⁻¹ = Bijectors.inverse(Bijectors.bijector(prob.prior))
    ax = getaxes(prob.u0)
    reduce(hcat, map(eachcol(Θ)) do ζ
        θ = ComponentVector(f⁻¹(ζ), ax)
        Array(forward_map(prob.prior.model, θ.model))
    end)
end

"""
    simulate!(solver, K; iter)

Draw `K` parameter samples from the joint prior, solve the forward problem in a batch
(storing every simulation in `solver.sol.storage`), and return the pair `(Θ, Z)` where
`Θ` is a `d × K` `Float32` matrix of unconstrained parameters and `Z` is the
`data_transform`-applied matrix of noisy observable predictions.
"""
function simulate!(solver::NeuralEstimationSolver, K::Integer; iter=1, split=:train)
    sol = solver.sol
    prob = sol.prob
    rng = solver.rng
    storage = sol.storage
    # 1. sample from the joint prior and map to unconstrained space
    samples = rand(rng, prob.prior, K)
    b = Bijectors.bijector(prob.prior)
    Θ = reduce(hcat, map(b, samples))
    # 2. allocate a storage record per sample
    simdata = map(Θ -> allocate!(storage, Θ; iter, split), eachcol(Θ))
    # 3. map unconstrained parameters to forward-model parameters
    p_model = _model_params(prob, Θ)
    # 4. batch forward solve
    enssol = solve(
        prob.forward_prob,
        prob.forward_solver,
        solver.ensalg;
        p=p_model,
        simdata,
        solver.solve_kwargs...,
    )
    # 5. compute the noisy prediction vector for each simulation
    f⁻¹ = Bijectors.inverse(b)
    ax = getaxes(prob.u0)
    zs = map(1:K) do i
        θ = ComponentVector(f⁻¹(Θ[:, i]), ax)
        reduce(vcat, map(prob.likelihoods) do lik
            # likelihoods without an auxiliary-parameter prior have no entry in θ
            ϕ = hasproperty(θ, nameof(lik)) ? getproperty(θ, nameof(lik)) : nothing
            y_pred = isnothing(ϕ) ? sample_prediction(rng, enssol[i].simdata, lik) :
                sample_prediction(rng, enssol[i].simdata, lik, ϕ)
            vec(y_pred)
        end)
    end
    # 6. assemble and transform
    return Float32.(Θ), solver.data_transform(Float32.(reduce(hcat, zs)))
end

"""
    CommonSolve.init(
        prob::SimulatorInferenceProblem,
        alg::NeuralEstimation;
        num_simulations=10_000,
        num_validation=max(1, num_simulations ÷ 5),
        num_posterior_samples=1000,
        ensalg=EnsembleSerial(),
        storage=SimulationDataSet(),
        data_transform=identity,
        rng=Random.default_rng(),
        solve_kwargs...,
    )

Initialize the [`NeuralEstimation`](@ref) algorithm for the given inference problem.

Keyword arguments:
- `num_simulations`: number of (θ, Z) pairs used for training.
- `num_validation`: number of held-out pairs used for early stopping (defaults to
  `max(1, num_simulations ÷ 5)`).
- `num_posterior_samples`: number of posterior draws produced for a `PosteriorEstimator`.
- `ensalg`: execution algorithm for the batch forward solve (`EnsembleSerial()`, `EnsembleThreads()`, ...).
- `storage`: `SimulationDataSet` in which all simulations are stored.
- `data_transform`: applied to the `d_z × K` prediction matrix before it reaches the estimator.
  Use it to reshape into the layout expected by a summary network (e.g. a `Vector` of
  `d_z × m` matrices for a `DeepSet`). It is also applied to the observed data, passed as a
  `d_z × 1` matrix, so it must accept that shape too.
- `rng`: random number generator for prior sampling and observation noise.
- `solve_kwargs`: forwarded to the batch forward solve.
"""
function CommonSolve.init(
    prob::SimulatorInferenceProblem,
    alg::NeuralEstimation;
    num_simulations::Integer=10_000,
    num_validation::Integer=max(1, num_simulations ÷ 5),
    num_posterior_samples::Integer=1000,
    ensalg::Union{Nothing,EnsembleAlgorithm}=EnsembleSerial(),
    storage::SimulationDataSet=SimulationDataSet(),
    data_transform=identity,
    rng::Random.AbstractRNG=Random.default_rng(),
    solve_kwargs...,
)
    _check_estimator(alg.estimator)
    sol = SimulatorInferenceSolution(prob, alg, storage, nothing)
    solver = NeuralEstimationSolver(
        sol,
        ensalg,
        num_simulations,
        num_validation,
        num_posterior_samples,
        data_transform,
        rng,
        false,
        alg.estimator,
        nothing,
        nothing,
        nothing,
        nothing,
        (; solve_kwargs...),
    )
    # make the solver reachable from the solution (for `neural_estimator`/`assess`)
    alg.state[] = solver
    return solver
end

"""
    CommonSolve.step!(solver::NeuralEstimationSolver)

Simulate the training and validation sets (if not already cached) and train the wrapped
estimator with `NeuralEstimators.train`. Returns the solver.
"""
function CommonSolve.step!(solver::NeuralEstimationSolver)
    if !solver.trained
        solver.Θ_train, solver.Z_train = simulate!(solver, solver.num_simulations; iter=1, split=:train)
        solver.Θ_val, solver.Z_val = simulate!(solver, solver.num_validation; iter=1, split=:validation)
        alg = solver.sol.alg
        solver.estimator = NeuralEstimators.train(
            alg.estimator,
            solver.Θ_train,
            solver.Θ_val,
            solver.Z_train,
            solver.Z_val;
            alg.train_kwargs...,
        )
        # the cached training/validation sets are no longer needed once training is done
        # (assess regenerates its own held-out set), so release them to free memory
        solver.Θ_train = nothing
        solver.Z_train = nothing
        solver.Θ_val = nothing
        solver.Z_val = nothing
        # the trained estimator is reachable through the solver stored in `alg.state[]`
        solver.trained = true
    end
    return solver
end

"""
    CommonSolve.solve!(solver::NeuralEstimationSolver)

Train (if needed) and then apply the estimator to the observed data, storing the result
on the solution. The result type depends on the estimator kind:
- `PosteriorEstimator`: `MCMCChains.Chains` of posterior draws in constrained space.
- `PointEstimator`/`IntervalEstimator`/`QuantileEstimator`: a [`NeuralPointEstimate`](@ref).
"""
function CommonSolve.solve!(solver::NeuralEstimationSolver)
    solver.trained || step!(solver)
    prob = solver.sol.prob
    z_obs = solver.data_transform(Float32.(reshape(observed_data_vector(prob), :, 1)))
    solver.sol.result = _make_result(solver.estimator, prob, z_obs; num_posterior_samples=solver.num_posterior_samples)
    return solver.sol
end

# ---- result construction ----

"""
    _constrained(prob, ζ)

Map a single unconstrained vector to a constrained `ComponentVector` via the inverse bijector.
"""
_constrained(prob, ζ) = ComponentVector(Bijectors.inverse(Bijectors.bijector(prob.prior))(ζ), getaxes(prob.u0))

function _make_result(est, prob, z_obs; num_posterior_samples)
    # Dispatch on the underlying estimator kind, but run the NeuralEstimators calls on the
    # original (possibly wrapped) estimator so that LuxEstimator parameters/states and
    # Ensemble aggregation are honored rather than silently dropped.
    return _result_for(_estimator_kind(est), est, prob, z_obs; num_posterior_samples)
end

function _result_for(::Any, est, prob, z_obs; num_posterior_samples)
    throw(ArgumentError("Unsupported estimator of type $(typeof(est)) for NeuralEstimation."))
end

"""
    _posterior_draws(est, z_obs; N)

Return a `d × N` matrix of *unconstrained* posterior draws for the observation `z_obs`.
`NeuralEstimators.sampleposterior` is forwarded by `LuxEstimator` but is not defined for
`Ensemble`, so for an ensemble the draws of the individual members are pooled.
"""
function _posterior_draws(est, z_obs; N)
    ζ = NeuralEstimators.sampleposterior(est, z_obs; N=N)  # d × N × 1
    return dropdims(ζ; dims=3)                             # d × N
end

function _posterior_draws(est::NeuralEstimators.Ensemble, z_obs; N)
    n_each = ceil(Int, N / length(est))
    draws = map(est.estimators) do member
        dropdims(NeuralEstimators.sampleposterior(member, z_obs; N=n_each); dims=3)
    end
    ζ = reduce(hcat, draws)
    return ζ[:, 1:N]
end

function _result_for(::NeuralEstimators.PosteriorEstimator, est, prob, z_obs; num_posterior_samples)
    ζ = _posterior_draws(est, z_obs; N=num_posterior_samples)                # d × N
    θ = reduce(hcat, map(col -> Array(_constrained(prob, col)), eachcol(ζ)))  # d × N
    chain = Chains(reshape(permutedims(θ), size(θ, 2), size(θ, 1), 1), Symbol.(labels(prob.u0)))
    return chain
end

function _result_for(::NeuralEstimators.PointEstimator, est, prob, z_obs; num_posterior_samples)
    ζ = vec(NeuralEstimators.estimate(est, z_obs))  # d
    θ = Array(_constrained(prob, ζ))
    return NeuralPointEstimate(reshape(θ, :, 1), [NaN], getaxes(prob.u0))
end

function _result_for(kind::Union{NeuralEstimators.IntervalEstimator,NeuralEstimators.QuantileEstimator}, est, prob, z_obs; num_posterior_samples)
    ζ = NeuralEstimators.estimate(est, z_obs)  # (T·d) × 1, blocks of d per probability level
    ζ = vec(ζ)
    d = length(prob.u0)
    T = div(length(ζ), d)
    Θ = reduce(hcat, map(t -> Array(_constrained(prob, ζ[(t - 1) * d + 1:t * d])), 1:T))  # d × T
    probs = collect(Float64, kind.probs)
    return NeuralPointEstimate(Θ, probs, getaxes(prob.u0))
end

# ---- accessors ----

"""
    neural_estimator(sol::SimulatorInferenceSolution{<:NeuralEstimation})

Return the trained `NeuralEstimators` estimator stored on the solution.
"""
function neural_estimator(sol::SimulatorInferenceSolution{<:NeuralEstimation})
    solver = sol.alg.state[]
    (isnothing(solver) || !solver.trained) && error("The estimator has not been trained yet.")
    return solver.estimator
end

"""
    get_observables(sol::SimulatorInferenceSolution{<:NeuralEstimation})

Concatenate the stored observables across all simulations along a new `:ens` dimension.
"""
function SimulationBasedInference.get_observables(sol::SimulatorInferenceSolution{<:NeuralEstimation})
    storage = sol.storage
    observables = sol.prob.forward_prob.observables
    return map(observables) do obs
        reduce(SimulationBasedInference.enscat, [getvalue(storage[i], obs) for i in 1:length(storage)])
    end
end

"""
    SBI.assess(sol::SimulatorInferenceSolution{<:NeuralEstimation}; num_simulations, kwargs...)

Generate a held-out set of `num_simulations` simulated (θ, Z) pairs and assess the trained
estimator with `NeuralEstimators.assess`. Returns a `NeuralEstimators.Assessment` in
*unconstrained* parameter space (the space in which the estimator was trained).

The number of held-out simulations must be given explicitly. The set is generated with the
same simulation machinery, storage, and `data_transform` used for training, so the
simulations are appended to `sol.storage` (tagged with `iter=2, split=:test`).
"""
function assess(
    sol::SimulatorInferenceSolution{<:NeuralEstimation};
    num_simulations::Integer,
    kwargs...,
)
    solver = sol.alg.state[]
    solver === nothing && error("No solver is associated with this solution; call `init`/`solve!` first.")
    solver.trained || error("The estimator must be trained before calling `assess`.")
    prob = sol.prob
    Θ, Z = simulate!(solver, num_simulations; iter=2, split=:test)
    return NeuralEstimators.assess(neural_estimator(sol), Θ, Z; parameter_names=String.(labels(prob.u0)), kwargs...)
end
