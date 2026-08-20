module SpikingNeuralEvolutionNew
@enum StoppingCriteria MaxIterations=0 Threshold=1

include("Utils.jl")
using .Utils

include("GeneticAlgorithms.jl")
using .GeneticAlgorithms
using .GeneticAlgorithms.SNPCircuit

using DataFrames

export EvolveExcludingCrossover,
    EvolveExcludingMutation,
    Evolve, # new implementation
    EvolutionParameters,
    MutationProbabilities,
    StoppingCriteria


"""
EvolutionParameters

This struct is a container of options that can be set when asking for
an evolution

# Fields
- `simulations::UInt32`: The number of simulations to be performed
"""
struct EvolutionParameters
    simulations::UInt32
    iterations_per_simulation::UInt32
    population_min::UInt32
    population_max::UInt32
    random_circuit_min_layers::UInt16
    random_circuit_max_layers::UInt16
    stopping_criteria::StoppingCriteria
    percentage_of_examples::Float64
    threshold::Float64
end

function SimulateExcludingCrossover(examples::Vector{Vector{Bool}}, labels::Vector{Vector{Bool}}, evolution_parameters::EvolutionParameters, mutation_probabilities::MutationProbabilities)
    # This array will contain the history of fitnesses
    max_fitness_history = []

    # The population of circuits will contain a number of individual between the specified
    # evolution parameters
    population = rand((evolution_parameters.population_min:evolution_parameters.population_max))

    # Simulations will contain the informations about a certain iteration: id, network and fitness
    simulations = DataFrame(ID=Int64[], Network=CircuitOfNeurons[], Fitness=Float64[])

    min_hidden_layers = evolution_parameters.random_circuit_min_layers
    max_hidden_layers = evolution_parameters.random_circuit_max_layers

    threshold = evolution_parameters.threshold

    inputs = UInt16(length(examples[1]))
    outputs = UInt16(length(labels[1]))

    # Generating the population of random networks
    for i in 1:population
        random_network = GenerateRandomCircuit(
            inputs,
            outputs,
            min_hidden_layers,
            max_hidden_layers
        )

        push!(simulations, (i, random_network, Fitness(random_network, examples, labels)))
    end

    max_iterations = evolution_parameters.iterations_per_simulation
    max_fitness = maximum(simulations.Fitness)


    sort!(simulations, :Fitness, rev=true)

    best_circuit = simulations[1, :].Network # <=> simulations.Network[1]

    iter = 1

    # The iteration in which the maximum (1 or threshold) fitness has been found
    iteration_of_max_fitness = -1

    criterion = true

    while criterion

        elitism_percentage = 0.10

        new_circuits = simulations[1:Int64(round(elitism_percentage*population)), :].Network

        for _ in (elitism_percentage*population):population

            # Only the PropSel, extracting the circuit to mutate from the previous set 
            child = simulations[ProportionateSelection(simulations.Fitness), :].Network 

            child = CleanCircuit(
                Mutation(
                    child,
                    inputs,
                    mutation_probabilities
                ),
                inputs,
                outputs
            )

            push!(new_circuits, child)
        end

        simulations = DataFrame(Network=CircuitOfNeurons[], Fitness=Float64[])

        for i in 1:population
            push!(simulations, (new_circuits[i], Fitness(new_circuits[i], examples, labels)))
        end

        push!(max_fitness_history, maximum(simulations.Fitness))

        sort!(simulations, :Fitness, rev=true)

        if simulations[1, :].Fitness > max_fitness
            max_fitness = simulations[1, :].Fitness
            best_circuit = deepcopy(simulations[1, :].Network)
        end

        if max_fitness >= threshold && iteration_of_max_fitness == -1
            iteration_of_max_fitness = iter
            if evolution_parameters.stopping_criteria == Threshold
                criterion = false
            end
        end

        iter += 1

        if iter > max_iterations
            criterion = false
        end
    end

    return best_circuit, max_fitness_history, Int16(iteration_of_max_fitness), simulations
end

#TODO da commentare
function EvolveExcludingCrossover(f::Function, inputs::UInt16, evolution_parameters::EvolutionParameters, mutation_parameters::MutationProbabilities, verbose::Bool=false)
    if inputs > 2^10
        println("Warning: using a large input space (2^$inputs = $(2^inputs))")
    end

    # These vectors will contain all the combinations 2^inputs and the corresponding outputs
    examples = Vector{Vector{Bool}}()
    labels = Vector{Vector{Bool}}()

    # This line creates a vector containing all possible combinations (2^n) of _inputs_ bits
    combinations = reverse.(Iterators.product(fill(0:1, inputs)...))[:]

    for j in 1:Int(round((2^inputs)*evolution_parameters.percentage_of_examples))
        combination = [bitstring(i)[end] == '1' for i in combinations[j]]

        push!(examples, combination)
        push!(labels, f(combination))
    end

    executions = Dict([])

    best_circuit = 0
    best_fitness = 0

    for exec in 1:evolution_parameters.simulations
        executions[exec] = SimulateExcludingCrossover(examples, labels, evolution_parameters, mutation_parameters)

        if (executions[exec][2][end] > best_fitness)
            best_fitness = executions[exec][2][end]
            best_circuit = executions[exec][1]
        end

        if verbose
            println("Execution $exec done (max fitness: " * string(executions[exec][2][end]) * ") in " * string(executions[exec][3]) * " iterations.")
        end
    end

    # println("I found a circuit with " * string(NumberOfLayers(best_circuit)) * " layers with a fitness of $best_fitness")

    # println(best_circuit)

    return executions
end

#TODO extend considering multiple outputs
    function SimulateExcludingMutation(examples::Vector{Vector{Bool}}, labels::Vector{Vector{Bool}}, evolution_parameters::EvolutionParameters, mutation_probabilities::MutationProbabilities)
        # This array will contain the history of fitnesses
        max_fitness_history = []
           
        # The population of circuits will contain a number of individual between the specified
        # evolution parameters
        population = rand((evolution_parameters.population_min:evolution_parameters.population_max))
    
        # Simulations will contain the informations about a certain iteration: id, network and fitness
        simulations = DataFrame(ID = Int64[], Network = CircuitOfNeurons[], Fitness = Float64[])
    
        min_hidden_layers = evolution_parameters.random_circuit_min_layers
        max_hidden_layers = evolution_parameters.random_circuit_max_layers

        threshold = evolution_parameters.threshold
        
        inputs = UInt16(length(examples[1]))
        outputs = UInt16(length(labels[1]))
    
        # Generating the population of random networks
        for i in 1:population
            random_network = GenerateRandomCircuit(
                inputs, 
                outputs, 
                min_hidden_layers, 
                max_hidden_layers
            )

            push!(simulations, (i, random_network, Fitness(random_network, examples, labels)))
        end
        
        max_iterations = evolution_parameters.iterations_per_simulation
        max_fitness = maximum(simulations.Fitness)

        
        sort!(simulations, :Fitness, rev = true)

        best_circuit = simulations[1, :].Network # <=> simulations.Network[1]

        iter = 1

        # The iteration in which the maximum (1 or threshold) fitness has been found
        iteration_of_max_fitness = -1
    
        criterion = true

        while criterion
        
            elitism_percentage = 0.10
    
            new_circuits = simulations[1:Int64(round(elitism_percentage * population)), :].Network
    
            for _ in (elitism_percentage * population):population
                
                child = Crossover(
                    simulations[ProportionateSelection(simulations.Fitness), :].Network, 
                    simulations[ProportionateSelection(simulations.Fitness), :].Network,
                    examples, 
                    labels
                )

                push!(new_circuits, child)   
            end
    
            simulations = DataFrame(Network = CircuitOfNeurons[], Fitness = Float64[])
    
            for i in 1:population
                push!(simulations, (new_circuits[i], Fitness(new_circuits[i], examples, labels)))
            end
    
            push!(max_fitness_history, maximum(simulations.Fitness))
    
            sort!(simulations, :Fitness, rev = true)

            if simulations[1, :].Fitness > max_fitness
                max_fitness = simulations[1, :].Fitness
                best_circuit = deepcopy(simulations[1, :].Network)
            end

            if max_fitness >= threshold && iteration_of_max_fitness == -1
                iteration_of_max_fitness = iter
                if evolution_parameters.stopping_criteria == Threshold
                    criterion = false
                end
            end
        
            iter += 1

            if iter > max_iterations
                criterion = false
            end
        end
        
        return best_circuit, max_fitness_history, Int16(iteration_of_max_fitness), simulations
   end
    
   #TODO da commentare
   function EvolveExcludingMutation(f::Function, inputs::UInt16, evolution_parameters::EvolutionParameters, mutation_parameters::MutationProbabilities, verbose::Bool = false)
        if inputs > 2^10
            println("Warning: using a large input space (2^$inputs = $(2^inputs))")
        end

        # These vectors will contain all the combinations 2^inputs and the corresponding outputs
        examples = Vector{Vector{Bool}}()
        labels = Vector{Vector{Bool}}()

        # This line creates a vector containing all possible combinations (2^n) of _inputs_ bits
        combinations = reverse.(Iterators.product(fill(0:1, inputs)...))[:]

        for j in 1:Int(round((2 ^ inputs) * evolution_parameters.percentage_of_examples))
            combination = [bitstring(i)[end] == '1' for i in combinations[j]]

            push!(examples, combination)
            push!(labels, f(combination))
        end

        executions = Dict([])

        best_circuit = 0
        best_fitness = 0

        for exec in 1:evolution_parameters.simulations
            executions[exec] = SimulateExcludingMutation(examples, labels, evolution_parameters, mutation_parameters)
            
            if (executions[exec][2][end] > best_fitness) 
                best_fitness = executions[exec][2][end]
                best_circuit = executions[exec][1]
            end

            if verbose 
                println("Execution $exec done (max fitness: " * string(executions[exec][2][end]) * ") in " * string(executions[exec][3]) * " iterations.") 
            end
        end

        # println("I found a circuit with " * string(NumberOfLayers(best_circuit)) * " layers with a fitness of $best_fitness")

        # println(best_circuit)

        return executions
    end

function Simulate(examples::Vector{Vector{Bool}}, labels::Vector{Vector{Bool}}, max_multiplicity::UInt16, evolution_parameters::EvolutionParameters, mutation_probabilities::MutationProbabilities)
    # This array will contain the history of fitnesses
    max_fitness_history = []

    # The population of circuits will contain a number of individual between the specified
    # evolution parameters
    population = rand((evolution_parameters.population_min:evolution_parameters.population_max))

    # Simulations will contain the informations about a certain iteration: id, network and fitness
    simulations = DataFrame(ID=Int64[], Network=CircuitOfNeurons[], Fitness=Float64[])

    min_hidden_layers = evolution_parameters.random_circuit_min_layers
    max_hidden_layers = evolution_parameters.random_circuit_max_layers

    threshold = evolution_parameters.threshold

    inputs = UInt16(length(examples[1]))
    outputs = UInt16(length(labels[1]))

    # Generating the population of random networks
    for i in 1:population
        random_network = GenerateRandomCircuit(
            inputs,
            outputs,
            min_hidden_layers,
            max_hidden_layers,
            max_multiplicity
        )

        push!(simulations, (i, random_network, Fitness(random_network, examples, labels)))
    end

    max_iterations = evolution_parameters.iterations_per_simulation
    max_fitness = maximum(simulations.Fitness)


    sort!(simulations, :Fitness, rev=true)

    best_circuit = simulations[1, :].Network # <=> simulations.Network[1]

    iter = 1

    # The iteration in which the maximum (1 or threshold) fitness has been found
    iteration_of_max_fitness = -1

    criterion = true

    while criterion

        elitism_percentage = 0.10

        new_circuits = simulations[1:Int64(round(elitism_percentage*population)), :].Network

        for _ in (elitism_percentage*population):population

            child = Crossover(
                simulations[ProportionateSelection(simulations.Fitness), :].Network,
                simulations[ProportionateSelection(simulations.Fitness), :].Network,
                examples,
                labels,
                max_multiplicity
            )

            child = CleanCircuit(
                Mutation(
                    child,
                    inputs,
                    max_multiplicity,
                    mutation_probabilities
                ),
                inputs,
                outputs,
                max_multiplicity
            )

            push!(new_circuits, child)
        end

        simulations = DataFrame(Network=CircuitOfNeurons[], Fitness=Float64[])

        for i in 1:population
            push!(simulations, (new_circuits[i], Fitness(new_circuits[i], examples, labels)))
        end

        push!(max_fitness_history, maximum(simulations.Fitness))

        sort!(simulations, :Fitness, rev=true)

        if simulations[1, :].Fitness > max_fitness
            max_fitness = simulations[1, :].Fitness
            best_circuit = deepcopy(simulations[1, :].Network)
        end

        if max_fitness >= threshold && iteration_of_max_fitness == -1
            iteration_of_max_fitness = iter
            if evolution_parameters.stopping_criteria == Threshold
                criterion = false
            end
        end

        iter += 1

        if iter > max_iterations
            criterion = false
        end
    end

    return best_circuit, max_fitness_history, Int16(iteration_of_max_fitness), simulations
end

#TODO da commentare
function Evolve(f::Function, inputs::UInt16, max_multiplicity::UInt16, evolution_parameters::EvolutionParameters, mutation_parameters::MutationProbabilities, verbose::Bool=false)
    if inputs > 2^10
        println("Warning: using a large input space (2^$inputs = $(2^inputs))")
    end

    # These vectors will contain all the combinations 2^inputs and the corresponding outputs
    examples = Vector{Vector{Bool}}()
    labels = Vector{Vector{Bool}}()

    # This line creates a vector containing all possible combinations (2^n) of _inputs_ bits
    combinations = reverse.(Iterators.product(fill(0:1, inputs)...))[:]

    for j in 1:Int(round((2^inputs)*evolution_parameters.percentage_of_examples))
        combination = [bitstring(i)[end] == '1' for i in combinations[j]]

        push!(examples, combination)
        push!(labels, f(combination))
    end

    executions = Dict([])

    best_circuit = 0
    best_fitness = 0

    for exec in 1:evolution_parameters.simulations
        executions[exec] = Simulate(examples, labels, max_multiplicity, evolution_parameters, mutation_parameters)

        if (executions[exec][2][end] > best_fitness)
            best_fitness = executions[exec][2][end]
            best_circuit = executions[exec][1]
        end

        if verbose
            println("Execution $exec done (max fitness: " * string(executions[exec][2][end]) * ") in " * string(executions[exec][3]) * " iterations.")
        end
    end

    # println("I found a circuit with " * string(NumberOfLayers(best_circuit)) * " layers with a fitness of $best_fitness")

    # println(best_circuit)

    return executions
end

end