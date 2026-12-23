#### Inverse/inference problems ####

"""
    SimulatorInferenceProblem{
        modelPriorType<:AbstractSimulatorPrior,
        uType,
        fwdProbType<:SimulatorForwardProblem,
        fwdSolverType,
        priorType<:JointPrior
    } <: SciMLBase.AbstractSciMLProblem

Represents a generic simulation-based Bayesian inference problem for finding the posterior distribution over model parameters given some observed data.
"""
struct SimulatorInferenceProblem{
    modelPriorType<:AbstractSimulatorPrior,
    uType,
    fwdProbType<:SimulatorForwardProblem,
    fwdSolverType,
    priorType<:JointPrior{modelPriorType}
} <: SciMLBase.AbstractSciMLProblem
    """
    Initial parameter values
    """
    u0::uType

    """
    Specification of the forward simulation
    """
    forward_prob::fwdProbType

    """
    Solver/algorithm for the forward simulation
    """
    forward_solver::fwdSolverType

    """
    Prior distribution over the simulator parameters
    """
    prior::priorType
    
    """
    NamedTuple of likelihoods corresponding to observables of the simulator
    """
    likelihoods::NamedTuple
    
    """
    Artbirary internal or user-specified metadata
    """
    metadata::Dict
end

"""
    SimulatorInferenceProblem(
        prob::SimulatorForwardProblem,
        forward_solver,
        prior::AbstractSimulatorPrior,
        likelihoods::AbstractLikelihood...;
        metadata::Dict=Dict(),
    )

Constructs a `SimulatorInferenceProblem` from the given forward problem, prior, and likelihoods.
Additional user-specified metadata may be included in the `metadata` dictionary.
"""
function SimulatorInferenceProblem(
    forward_prob::SimulatorForwardProblem,
    forward_solver,
    prior::AbstractSimulatorPrior,
    likelihoods::AbstractLikelihood...;
    metadata::Dict=Dict(),
)
    joint_prior = JointPrior(prior, likelihoods...)
    u0 = zero(rand(joint_prior))
    return SimulatorInferenceProblem(u0, forward_prob, forward_solver, joint_prior, with_names(likelihoods), metadata)
end
SimulatorInferenceProblem(forward_prob::SimulatorForwardProblem, prior::AbstractSimulatorPrior, likelihoods::AbstractLikelihood...; kwargs...) =
    SimulatorInferenceProblem(forward_prob, nothing, prior, likelihoods...; kwargs...)

"""
    getprior(prob::SimulatorInferenceProblem)

Retrieves the prior from the given `SimulatorInferenceProblem`.
"""
getprior(prob::SimulatorInferenceProblem) = prob.prior

"""
    observed_data_vector(likelihoods)
    observed_data_vector(prob::SimulatorInferenceProblem)

Concatenates the `data` of the given likelihoods (or of all likelihoods associated with
the given inference problem) into a single observation vector.
"""
observed_data_vector(likelihoods) = reduce(vcat, map(l -> vec(l.data), likelihoods))
observed_data_vector(prob::SimulatorInferenceProblem) = observed_data_vector(values(prob.likelihoods))

SciMLBase.isinplace(prob::SimulatorInferenceProblem) = false

function SciMLBase.remaker_of(prob::SimulatorInferenceProblem)
    function remake(;
        u0=prob.u0,
        forward_prob=prob.forward_prob,
        forward_solver=prob.forward_solver,
        prior=prob.prior,
        likelihoods=prob.likelihoods,
        metadata=prob.metadata,
    )
        SimulatorInferenceProblem(u0, forward_prob, forward_solver, prior, likelihoods, metadata)
    end
end

Base.names(prob::SimulatorInferenceProblem) = keys(prob.likelihoods)

Base.propertynames(prob::SimulatorInferenceProblem) = (fieldnames(typeof(prob))..., propertynames(getfield(prob, :forward_prob))...)
function Base.getproperty(prob::SimulatorInferenceProblem, sym::Symbol)
    if sym ∈ fieldnames(typeof(prob))
        return getfield(prob, sym)
    end
    return getproperty(getfield(prob, :forward_prob), sym)
end

"""
    forward_eval!(
        inference_prob::SimulatorInferenceProblem,
        θ::ComponentVector;
        forward_callback=sol -> nothing,
        solve_kwargs...
    )

Runs a single forward problem evaluation given the parameters θ in the sample
space of the prior. The function `callback(sol)` is invoked after the forward
`solve!` call but before the log likelihood is evaluated (for debugging purposes).
"""
function forward_eval!(
    inference_prob::SimulatorInferenceProblem,
    θ::ComponentVector;
    forward_callback=sol -> nothing,
    simdata::SimulationData=SimulationData(),
    solve_kwargs...
)
    p = forward_map(inference_prob.prior, θ)
    solver = init(inference_prob.forward_prob, inference_prob.forward_solver; p=p.model, simdata, solve_kwargs...)
    sol = solve!(solver)
    forward_callback(sol)
    loglik = sum(map(l -> loglikelihood(sol.simdata, l, getproperty(p, nameof(l))), inference_prob.likelihoods), init=0.0)
    return loglik
end

"""
    logjoint(inference_prob::SimulatorInferenceProblem, u::AbstractVector; transform=false, forward_solve=true, solve_kwargs...)

Evaluate the the log-joint density components `log(p(D|x))` and `log(p(u))` where `D` is the data and `u` are the parameters.
If `transform=true`, `x` is transformed by the `param_map` defined on the given inference problem before evaluating
the density.
"""
function logjoint(
    inference_prob::SimulatorInferenceProblem,
    u::AbstractVector;
    transform=false,
    forward_solve=true,
    forward_callback=sol -> nothing,
    simdata::SimulationData=SimulationData(),
    solve_kwargs...
)
    uvec = zero(inference_prob.u0) .+ u
    logprior = zero(eltype(u))
    # transform from unconstrained space if necessary
    if transform
        f = inverse(bijector(inference_prob))
        ϕvec = f(uvec)
        θ = zero(uvec) + ϕvec
        # add density change due to transform;
        # this is actually not necessary since we are calculating
        # the logjoint w.r.t to the constrained space
        # logprior += logabsdetjac(f, uvec)
    else
        θ = uvec
    end
    logprior += logprob(inference_prob.prior, θ)
    # solve forward problem;
    loglik = if forward_solve
        forward_eval!(inference_prob, θ; forward_callback, simdata, solve_kwargs...)
    else
        # check that parameters match
        @assert all(θ.model .≈ inference_prob.forward_prob.p) "forward problem model parameters do not match the given parameters"
        # evaluate log likelihood using the observable values stored in `simdata`
        sum(map(l -> loglikelihood(simdata, l, getproperty(θ, nameof(l))), inference_prob.likelihoods), init=0.0)
    end
    return (; loglik, logprior)
end

function logjoint(
    inference_prob::SimulatorInferenceProblem,
    forward_sol::SimulatorForwardSolution,
    u::AbstractVector;
    transform=false,
    solve_kwargs...
)
    observables = forward_sol.prob.observables
    new_likelihoods = map(l -> remake(l, obs=getproperty(observables, nameof(l))), inference_prob.likelihoods)
    new_inference_prob = remake(inference_prob; forward_prob=forward_sol.prob, likelihoods=new_likelihoods)
    return logjoint(new_inference_prob, u; transform, forward_solve=false, simdata=forward_sol.simdata, solve_kwargs...)
end

logprob(inference_prob::SimulatorInferenceProblem, u) = sum(logjoint(inference_prob, u, transform=false))

"""
    logdensityfunc(inference_prob::SimulatorInferenceProblem, x; kwargs...)

Constructs a function which applies the inverse transformation defined by `bijector` and calculates the
`logjoint` density. Note that this requires evaluating the likelihood/forward-map, which
may involve running the simulator.
"""
function logdensityfunc(prob::SimulatorInferenceProblem, storage::SimulationDataSet; transform=true, kwargs...)
    function logprob(θ)
        # allocate a fresh simulation record; the forward solve writes its outputs into it
        simdata = allocate!(storage)
        lp = sum(logjoint(prob, θ; transform=transform, simdata, kwargs...))
        # record the sampled parameter vector as the input for this simulation
        setinputs!(simdata, θ)
        return lp
    end
end

# log density interface

Bijectors.bijector(prob::SimulatorInferenceProblem) = bijector(prob.prior)

function Base.show(io::IO, ::MIME"text/plain", prob::SimulatorInferenceProblem)
    println(io, "SimulatorInferenceProblem with $(length(prob.u0)) parameters and $(length(prob.likelihoods)) likelihoods")
    println(io, "    Parameters: $(labels(prob.u0))")
    println(io, "    Likelihoods: $(keys(prob.likelihoods))")
    println(io, "    Observables: $(keys(prob.observables))")
    println(io, "    Forward problem type: $(typeof(prob.forward_prob))")
    println(io, "    Forward solver: $(isnothing(prob.forward_solver) ? "none" : typeof(prob.forward_solver))")
    println(io, "    Prior type: $(typeof(prob.prior))")
    println(io, "    Metadata: $(prob.metadata)")
end

"""
    SimulatorInferenceSolution{algType, probType, storageType}

Generic container for solutions to `SimulatorInferenceProblem`s. The type of `result` is method dependent
and should generally correspond to the final state or product of the inference algorithm (e.g. posterior samples).
The field `storage` should be an instance of `SimulationDataSet`.
"""
mutable struct SimulatorInferenceSolution{algType, probType, storageType}
    "Inference problem"
    prob::probType

    "Inference algorithm"
    alg::algType

    "Simulation data storage"
    storage::storageType

    "Inference result (varies by algorithm)"
    result
end

getinputs(sol::SimulatorInferenceSolution, args...) = getinputs(sol.storage, args...)

getoutputs(sol::SimulatorInferenceSolution, args...) = getoutputs(sol.storage, args...)
