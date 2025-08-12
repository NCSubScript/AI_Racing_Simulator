Project Plan: Evolutionary AI Top-Down Racing Simulator (Consolidated)

1. Project Summary

This document outlines a complete and implementable project plan to build a top-down 2D race-track simulator in Python using Pygame and NumPy. The core of the project is a fully custom, in-house NEAT-like Genetic Algorithm (GA) that evolves neural networks. Key features include structural and activation-function mutations, recursive connections for simple memory, and a tunable rewards system. The simulation will feature procedurally generated tracks of progressive difficulty (turn complexity and terrain), a realistic vehicle physics model with wheel spin and tire friction, and AI agents that race in populations with speciation and ranking. The user interface will provide comprehensive runtime controls and detailed debug visualizations.

This plan merges all specifications into a single, coherent guide for immediate implementation.

2. High-level Architecture & Modules

    Core Engine

        Physics & vehicle dynamics

        Track representation & procedural generator

        Collision system

    Sensors & I/O

        Sensor sampling & normalization

        Action clamping & smoothing

    Custom NEAT + GA

        Genome encoding & operator library

        Forward-pass with recursion/memory

        Speciation, selection, crossover, & reproduction

        Mutation manager with separate rates

    Rewards & Fitness

        Runtime adjustable reward scalars

        Fitness computation + novelty metrics

    Simulation Manager

        Population/round orchestration

        Headless (batch) mode for fast evolution

        Checkpoint/save/load manager

    UI & Visualization

        In-game UI with icons/menus and sliders

        Debug overlays (sensor rays, NN activations)

        Dynamic sprite generation and caching

    Tools & Tests

        Unit tests for core math and GA ops

        Integration tests (rounds, checkpointing)

        Performance tests

3. Development Phases & Core Milestones (Implementation Order)

    Core Physics + Track Representation

    Sensor Sampling + Normalization

    Action Scaling, Safety Clamping, and Smoothing

    Simple NN Forward Pass + Genome JSON Schema

    Custom GA Core: Genomes, Mutation, Crossover

    Recursive Connections & State Management

    Speciation & Fitness Sharing

    Reward/Penalty System + UI Sliders

    Batch/Headless Simulation Mode

    Visualization & Debug Tools

    Checkpointing & Save/Load System

    Full Integration Tests & Balancing

Implementation Note: Each milestone should be developed in small, testable increments and include the unit tests and acceptance criteria defined in this document.

4. Detailed Technical Specifications

4.1 Units & Conventions

    Distances: Meters (tracks from 1,000 m to 10,000 m).

    Speed: m/s internally; display as KPH.

    Time: Seconds.

    Physics: SI units or normalized equivalents consistent across all functions.

    Coordinate System: Standard 2D world coordinates (x, y) with rotation for vehicle orientation.

4.2 Track Representation & Procedural Generator

    Representation: A vector spline for the track centerline combined with a width profile and defined terrain sections is recommended for smooth curves.

    Segment Data:

        terrain_type (e.g., asphalt, dirt, ice)

        friction_coefficient (μ), specific to the terrain

        wall_geometry (polyline for collisions)

    Generator Behavior:

        Progressive Difficulty Tiers:

            Few, wide turns on asphalt.

            Many tighter turns on asphalt.

            Dirt tracks with reduced friction.

            Ice tracks with very low friction.

            Mixed-terrain tracks combining multiple types.

        Validation: Ensure track continuity, no self-intersections, and safe minimum turn radii.

    Walls: Continuous walls enclosing the track, with normals calculated for collision physics.

4.3 Vehicle Dynamics & Friction Model

    Model: Per-wheel model (4 wheels) to calculate longitudinal (traction) and lateral (cornering) forces.

    Friction Model:

        F_max = μ * NormalForce

        Distinguish between static and kinetic friction to simulate wheel slip.

        Implement a simplified tire slip curve (e.g., a lookup curve inspired by Pacejka).

    Wheel Spin:

        Calculate slip ratio based on the difference between wheel angular velocity and ground speed.

        If applied torque exceeds traction, wheel spin increases, reducing effective forward force.

    Braking: Apply separate braking torque to wheels. An ABS-like smoothing feature is optional.

    Turning: Steering angle affects wheel vectors. A weight transfer effect is optional for added realism.

    Collision Rules:

        Instant Failure: A collision with a wall at an impact angle > 30° and speed > 40 KPH results in immediate run failure.

        Car-to-Car Collisions: Penalize fitness; may disable the agent depending on severity.

    Performance: Utilize NumPy vectorization for physics calculations where possible.

4.4 Sensors (Inputs) & Normalization

    Sensor List:

        Distance Sensors:

            7 forward-facing rays spaced 22° apart.

            5 rear-facing rays spaced 36° apart.

        Local Surface Friction:

            4 sensors measuring friction directly under each of the four wheels.

        Friction Ahead (Velocity Direction):

            3 sensors at 1, 3, and 5 car lengths along the current velocity vector.

        Friction Ahead (Acceleration Direction):

            3 sensors at 1, 3, and 5 car lengths along the current acceleration vector.

        Vectors:

            2 neurons for the acceleration vector (x, y).

            2 neurons for the velocity (motion) vector (x, y).

    Normalization:

        Distances: Scaled to [0, 1] based on max sensor range.

        Friction: Scaled to [0, 1] where 1 is max grip (asphalt).

        Speeds/Acceleration: Scaled to [0, 1] based on a defined max_speed.

    Extra: Provide a clipping flag if a sensor hits a wall at a very close distance.

4.5 Network Outputs & Action Scaling

    Output Neurons:

        Steering: s ∈ [-1, 1], scaled to max steering angle.

        Accelerator: a ∈ [0, 1].

        Brake: b ∈ [0, 1].

    Processing:

        Smoothing: Apply a low-pass filter to outputs to prevent control jitter.

        Safety Clamping: Clamp per-step deltas to avoid physics instabilities.

5. Custom NEAT-like GA Design

5.1 Genome (JSON Schema)

A structured JSON object for each genome is recommended for readability and persistence.

    Neuron Gene:

        neuron_id (unique), neuron_type (input|hidden|output), activation (string), bias (float), layer (integer).

        memory_state is a runtime property, not stored in the genome.

    Connection Gene:

        conn_id, from_id, to_id, weight (float), enabled (bool), recursion (bool), innovation_number (int).

    Structural Genes: max_hidden_layers (evolves up to 4), topology_hash.

    Appearance Genes: body_color (RGB/Hex), spoiler_color.

    Evolution Parameter Genes: An object containing mutation rates, crossover type, etc.

Example Snippet:
JSON

{
  "id": "<unique_genome_id>",
  "metadata": { "generation": 123, "species": 7 },
  "genes": {
    "neurons": [
      { "neuron_id": 42, "neuron_type": "hidden", "activation": "leaky_relu", "bias": 0.01, "layer": 1 }
    ],
    "connections": [
      { "conn_id": 881, "from_id": 3, "to_id": 42, "weight": -0.123, "enabled": true, "recursion": false, "innovation_number": 1201 }
    ],
    "appearance": { "body_color": "#FF5733" },
    "evolution_params": { "mutation_rates": { "weight_mutation_rate": 0.8, "add_neuron_rate": 0.03 } }
  }
}

5.2 Allowed Activation Functions

Hidden neurons can mutate to use any of the following: ReLU, LeakyReLU, Tanh, Mish, GELU, PReLU, ELU, Swish, SeLU, SoftPlus, RReLU, Hardswish, Sigmoid, SoftSign, HardTanh, HardSigmoid, TanhShrink, SoftShrink, HardShrink.

5.3 Forward Pass with Recurrence

    State Management: Maintain a neuron_memory dictionary (neuron_id -> last_output_value) for each agent.

    Algorithm:

        Load normalized sensor values into input neuron outputs.

        Process neurons layer by layer.

        For each neuron, calculate input_sum = bias + Σ(weight * source_output).

        The source_output is from the current pass for standard connections or from neuron_memory for recursive connections.

        Compute output = activation(input_sum).

        After the pass, update neuron_memory for recurrent connections using a decay factor (e.g., 0.9) to prevent runaway values.

        Map final outputs to vehicle controls.

5.4 Mutation Operators & Rates

Provide separate, configurable probabilities for each mutation type.

    Types: weight_mutation, bias_mutation, add_connection, remove_connection, toggle_connection, add_neuron, remove_neuron, activation_mutation, recursion_mutation.

    Defaults (Tunable):

        weight_mutation_rate: 0.8

        add_connection_rate: 0.05

        add_neuron_rate: 0.03

        activation_mutation_rate: 0.02

        recursion_mutation_rate: 0.01

5.5 Crossover & Reproduction

    Crossover (UI-Selectable): Single Point (ordered by innovation number) or Uniform.

    Elitism: Preserve the top N genomes per species unmodified.

    Parent Preservation: An optional flag to carry over top parents to the next generation.

5.6 Speciation, Fitness Sharing, and Anti-stagnation

    Speciation: Cluster genomes into species using a genetic distance metric that considers excess/disjoint genes, average weight differences, and activation function differences.

    Fitness Sharing: Adjust an individual's fitness by dividing it by its species size to reward novelty and prevent overcrowding.

    Stagnation Handling: Track the best fitness per species. If a species shows no improvement over N generations, penalize its reproduction chances or cull it entirely.

    Novelty: Optionally, compute a behavioral novelty metric to add to fitness, encouraging exploration.

6. Rewards, Penalties & Fitness Calculation

    Reward Components (with UI Sliders):

        distance_traveled_weight

        average_speed_weight

        turning_frequency_weight (to encourage smooth cornering)

        network_novelty_weight

    Penalties:

        Collision with walls/cars (configurable penalty value).

        Instant failure condition (large negative fitness or zero).

    Fitness Formula (Example): fitness = w1*dist + w2*speed + w3*novelty - penalties. Normalize components before weighting.

7. UI/UX Requirements

7.1 Main Menu & Controls

    An icon-based menu bar with hover tooltips for each section.

    Rewards Tab: Opens a side menu with sliders for all reward/penalty weights.

    General Tab: Inputs for TimePerRound, Mutation Rate (global), Population Count, and Number of Populations.

    Reproduction Tab: Dropdowns for Selection (Best, Tournament, Roulette) and Crossover (Single Point, Uniform); inputs for Weight Decay and a toggle for Preserve Parents.

    Changes should apply in real-time or be clearly marked for the next generation.

7.2 Visualization & Overlays

    Cars: Rendered top-down. Body color from genome, rear spoiler color by population.

    Debug Overlays (Togglable):

        Sensor rays and hit points.

        Surface friction visualization.

        Neural activation heatmap for an inspected agent.

    Viewport Controls:

        Zoom (mouse wheel/keyboard) and Pan (mouse drag/keys).

        Fit-to-track and reset view buttons.

    Window: Resizing does not affect simulation results. Zoom/pan do not affect physics.

7.3 Simulation Controls

    Pause, step (one physics frame), and fast-forward controls.

    A "Render best N" mode to watch top performers while others evolve in the background.

8. Simulation Modes & Performance

    Real-time Mode: Full rendering, targeting interactive framerates (60 FPS).

    Headless Batch Mode: Disables rendering to run physics and evolution in tight loops for accelerated training.

    Hybrid Mode: Run most agents headless, periodically rendering snapshots or only the best individuals.

    Optimization: Use NumPy for vector math. Consider JIT compilation (e.g., Numba) for performance-critical loops as a later optimization.

9. Persistence & Checkpointing

    Auto-Save: Automatically save the full experiment state every 10 generations.

    Rolling Saves: Keep only the last 10 save points to prevent excessive disk usage.

    UI: Allow users to revert to any of the last 10 save points.

    Saved State: Includes all genomes, generation number, RNG seed, track configuration, species assignments, and evolution settings.

    Format: JSON is recommended for cross-version readability and debugging.

10. Sprite Generation & Rendering

    Dynamic Generation: Generate sprites from layered components (body, wheels, lights) based on appearance genes.

    Caching: Regenerate sprites only when appearance genes mutate. Cache sprites keyed by an appearance hash to improve performance.

    Rendering Policy: By default, render only the top contender from each population to maintain high FPS. An inspection mode can render more agents.

11. Acceptance Criteria & Tests

    Physics: Unit tests verify wheel slip and collision detection triggers failure correctly.

    Sensors: Sensor rays return expected normalized distances in a static, known scene.

    Neural Network & GA: Forward pass is stable, recurrence memory decays predictably, and mutation/crossover operators produce valid, reproducible results.

    UI: Sliders update parameters, and tooltips function as expected.

    Persistence: A saved and reloaded state is functionally equivalent to the original.

12. Recommended Default Hyperparameters (Tunable)

    Population Count: 50 per population.

    Number of Populations: 4.

    Speciation Threshold: Start at 3.0 (requires tuning).

    Memory Decay: 0.85.

    Max Hidden Layers: Evolve up to 4.

    Simulation Step Rate: 60 Hz.

13. Risk Areas & Mitigations

    Physics Instability: Clamp network outputs and use small, fixed timesteps.

    Evolution Stagnation: Implement robust speciation, novelty search, and consider adaptive mutation rates.

    Performance Bottlenecks: Profile code to identify hot paths; use headless mode for long runs and optimize with NumPy/JIT as needed.

    Genome Bloat: Penalize excessive complexity in the fitness function or enforce a hard cap.