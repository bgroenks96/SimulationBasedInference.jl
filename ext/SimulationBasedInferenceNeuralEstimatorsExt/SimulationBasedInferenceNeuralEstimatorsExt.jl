module SimulationBasedInferenceNeuralEstimatorsExt

using SimulationBasedInference
using SimulationBasedInference:
    allocate!, setinputs!, sample_prediction, observable, observed_data_vector

using NeuralEstimators

using CommonSolve
using ComponentArrays
using MCMCChains
using Random
using SciMLBase: EnsembleAlgorithm, EnsembleSerial

import SimulationBasedInference: neural_estimator, assess

include("neural_estimation.jl")

end
