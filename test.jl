push!(LOAD_PATH, "src/")

using SpikingNeuralEvolutionNew

using DataFrames
using Statistics
using Random

println("Starting XOR experiment")

function XOR(inputs::Vector{Bool})
    return [reduce(xor, inputs)]
end

n = UInt16(5)

max_multiplicity = UInt16(2)  # Set the maximum multiplicity for connections

evolution_parameters = EvolutionParameters(
    UInt32(1),    # How many simulations
    UInt32(10000),    # How many iterations per simulation
    UInt32(100),    # Min number of random population
    UInt32(100),   # Max number of random population
    UInt16(2),     # Min number of random hidden layers
    UInt16(3),      # Max number of random hidden layers
    SpikingNeuralEvolutionNew.MaxIterations, # Stopping criteria
    1.0,    # % of examples
    1.0     # Threshold
)

    # using the empirically best mutation probabilities found in the 1.4 experiment
mutation_probabilities = MutationProbabilities(
    0.7,
    0.7,
    0.7,
    0.7,
    0.7,
    0.7,
    0.7,
    0.7
)

println("Starting evolution")

histories = Evolve(XOR, n, max_multiplicity, evolution_parameters, mutation_probabilities)

println(histories[1][1])