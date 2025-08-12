Below is a single, complete, implementable project plan that merges your original spec with the recommended additions. It’s organized so you can hand it to an engineer (or a small team) and begin implementing immediately. I include clear module responsibilities, data schemas, algorithms, required features, debugging tools, and acceptance criteria.
1. Project Summary

Build a top-down 2D race-track simulator in Python using Pygame and NumPy, with a fully custom NEAT-like Genetic Algorithm (GA) that evolves neural networks with structural mutations, activation-function mutations, recursive connections (simple memory), and tunable rewards. Tracks progress difficulty (turn complexity and terrain), cars simulate wheel spin and realistic tire friction, and agents race in populations with speciation, ranking, and UI-driven runtime controls.
2. High-level Architecture & Modules

    Core Engine

        Physics & vehicle dynamics

        Track representation & procedural generator

        Collision system

    Sensors & I/O

        Sensor sampling, normalization

        Action clamping & smoothing

    Custom NEAT + GA

        Genome encoding & operator library

        Forward-pass with recursion/memory

        Speciation, selection, crossover, reproduction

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

    Tools & Tests

        Unit tests for core math and GA ops

        Integration tests (rounds, checkpointing)

        Performance tests

3. Phases & Core Milestones (Implementation Order)

    Core Physics + Track Representation

    Sensor Sampling + Normalization

    Action scaling, safety clamping, and smoothing

    Simple NN forward pass + genome JSON schema

    Custom GA core: genomes, mutation, crossover

    Recursive connections & state management

    Speciation & fitness sharing

    Reward/penalty system + UI sliders

    Batch/headless simulation mode

    Visualization & debug tools

    Checkpointing & save/load

    Full integration tests & balancing

    Implement in small, testable increments. Each milestone should include unit tests and acceptance criteria described below.

4. Detailed Technical Specifications
4.1 Units & Conventions

    Distances: meters (1,000 m — 10,000 m tracks).

    Speed: m/s internally; display KPH.

    Time: seconds.

    Gravity, friction, torque — SI units or normalized equivalents consistent across physics functions.

    Coordinate system: standard 2D world coordinates (x, y) with rotation for vehicle orientation.

4.2 Track Representation & Procedural Generator

    Representation options:

        Tile-map (grid) with high res OR

        Vector spline track centerline + width profile and terrain sections (recommended).

    Tile / Segment data:

        terrain_type (asphalt, dirt, ice)

        friction_coefficient μ (terrain specific)

        wall geometry (polyline)

    Generator Behavior:

        Difficulty progression tiers:

            Few wide turns

            Many tighter turns

            Switch terrain types (asphalt → dirt → ice)

            Mixed-terrain tracks (2+ terrains within a single track)

        Validate: ensure track continuity, no self-intersections, safe minimum radii (no impossible corners).

    Walls: continuous walls enclosing track; collision angle calculation based on normal.

4.3 Vehicle Dynamics & Friction Model

    Per-wheel model (4 wheels): calculate longitudinal (traction) and lateral (cornering) forces.

    Friction model:

        F_max = μ * NormalForce

        Distinguish static vs kinetic friction for wheel slip.

        Implement tire slip curve (Pacejka-like simplified or lookup curve).

    Wheel spin:

        Torque applied to wheel; wheel angular velocity vs ground speed -> slip ratio.

        If torque exceeds traction, wheel spin increases and reduces forward force.

    Braking: separate braking torque to wheels; ABS-like smoothing optional.

    Turning: steering angle affects wheel vectors; weight transfer effect optional for realism.

    Collision rules:

        If colliding normal angle > 30° and impact speed > 40 KPH → instant failure (end run).

        Collisions with cars: penalize; may disable agent or reduce fitness depending on severity.

    Performance target: keep physics efficient (NumPy vectorization where possible).

4.4 Sensors (Inputs) & Normalization
Sensor list (as requested):

    Distance sensors:

        7 forward-facing rays spaced 22° apart (center forward).

        5 rear-facing rays spaced 36° apart (center rear).

    Surface friction (local):

        4 sensors = friction under each wheel.

    Friction ahead (velocity direction):

        3 sensors at 1, 3, 5 car lengths along current velocity vector.

    Friction ahead (acceleration direction):

        3 sensors at 1, 3, 5 car lengths along current acceleration vector.

    Vectors:

        2 neurons: acceleration vector (x, y) — magnitude scaled and direction encoded.

        2 neurons: motion (velocity) vector (x, y).

Normalization:

    Distances scaled 0..1 by sensor max range.

    Friction scaled 0..1 with 1 = best grip (asphalt), 0 = no grip.

    Speeds scaled by max_speed to 0..1.

    Acceleration scaled similarly.

Extra:

    Provide a per-sensor confidence or clipping flag if sensor hits wall at very close distances.

4.5 Network Outputs & Action Scaling

    Output neurons:

        Steering command s ∈ [-1, 1] → steering angle scaled to max steering.

        Accelerator a ∈ [0, 1].

        Brake b ∈ [0, 1].

        Optional: gear or handbrake output if implemented.

    Smoothing: low-pass filter applied to outputs each frame to avoid control jitter.

    Safety clamping: clamp per-step deltas to avoid physics blowups.

5. Custom NEAT-like GA Design
5.1 Genome (JSON/text) — Enumerated Genes

Each genome is a structured object; recommended JSON schema fields below:
Top-level

{
  "id": "<unique genome id>",
  "metadata": { "generation": 123, "population": 2, "species": 7 },
  "genes": {
    "neurons": [...],
    "connections": [...],
    "structural": {...},
    "appearance": {...},
    "evolution_params": {...}
  }
}

Neuron Genes (list)

Each neuron gene:

    neuron_id (unique)

    neuron_type (input|hidden|output)

    activation (string; one of allowed set)

    bias (float)

    layer (integer depth index; optional)

    memory_state (float; for recursive propagation, persistent per-agent, NOT stored in genome during evolution — persisted during runtime per agent)

    Example:

    { "neuron_id": 42, "neuron_type": "hidden", "activation": "leaky_relu", "bias": 0.01, "layer": 1 }

Connection Genes (list)

Each connection gene:

    conn_id

    from_id (neuron_id)

    to_id (neuron_id)

    weight (float)

    enabled (bool)

    recursion (bool) — if true: connection is recurrent; last output of from_id is preserved and fed into to_id next forward pass

    innovation_number (for historical matching & speciation)

    Example:

    { "conn_id": 881, "from_id": 3, "to_id": 42, "weight": -0.123, "enabled": true, "recursion": false, "innovation_number": 1201 }

Structural Genes

    layer_depths (mapping neuron_id → layer index)

    connectivity_matrix (optional cached)

    max_hidden_layers (integer <= 4; evolves up to 4)

    topology_hash (for fast comparisons)

Appearance Genes

    body_color (RGB tuple or hex)

    spoiler_color (population color; genome includes but population manager may override)

Evolution Parameter Genes (tunable per-genome but typically controlled globally)

    mutation_rates: object with separate rates (weight_mutation_rate, bias_mutation_rate, add_neuron_rate, add_connection_rate, activation_mutation_rate, recursion_mutation_rate, connection_toggle_rate)

    crossover_type (single_point | uniform)

    selection_type (best | tournament | roulette)

    preserve_parents (bool)

5.2 Allowed Activation Functions

Hidden neuron activation functions (must be selectable and mutable per neuron):

    ReLU, LeakyReLU (default on generation), Tanh, Mish, GELU, PReLU, ELU, Swish, SeLU, SoftPlus, RReLU, Hardswish, Sigmoid, SoftSign, HardTanh, HardSigmoid, TanhShrink, SoftShrink, HardShrink.

5.3 Forward Pass with Recurrence (Runtime algorithm)

    Maintain neuron_memory per agent: dictionary neuron_id → last_output_value.

    Forward pass steps:

        Load inputs (normalized sensors) into input neuron outputs.

        For layer = 0..max_layer:

            For each neuron in this layer:

                Compute input_sum = bias + Σ(weight * source_output) where source_output is either:

                    The source neuron’s current forward pass output (if connection recursion==false).

                    The source neuron’s neuron_memory[from_id] if recursion==true.

                output = activation(input_sum)

                store output_temp[neuron_id] = output

        After completing forward pass, update neuron_memory[neuron_id] = decay * neuron_memory[neuron_id] + (1 - decay) * output_temp[neuron_id] for neurons that are used in recursive connections. (Decay factor e.g., 0.9 to avoid runaway memory.)

        Map output neuron outputs to vehicle controls (clamped & smoothed).

    Note: Allow recurrent connections between any neurons but encourage layered structure by penalizing long cycles in complexity cost if you want to limit deep recurrence.

5.4 Mutation Operators & Rates

Separate configurable probabilities for:

    weight_mutation_rate: gaussian perturbation of weights.

    bias_mutation_rate: gaussian perturbation of biases.

    add_connection_rate: add a new connection between two neurons.

    remove_connection_rate: delete an existing connection.

    toggle_connection_rate: enable/disable connection.

    add_neuron_rate: split an existing connection or insert a new hidden neuron (increases hidden layer depth up to 4).

    remove_neuron_rate: remove hidden neuron and reconnect.

    activation_mutation_rate: change activation function of a neuron.

    recursion_mutation_rate: toggle recursion flag on a connection.

    structural_mutation_rate: change layer indices or reorder hidden layers.

    gene_duplication_rate: optional, copy a subgraph.

    mutation_strength: distribution for weight perturbations.

Defaults (starter suggestions — tuneable via UI):

    weight_mutation_rate: 0.8 (80% of offspring have some weight perturbation)

    add_connection_rate: 0.05

    add_neuron_rate: 0.03

    activation_mutation_rate: 0.02

    recursion_mutation_rate: 0.01

5.5 Crossover / Reproduction

    Crossover options (UI-selectable):

        Single Point — linear genome crossover by innovation ordering.

        Uniform — randomly select each gene from a parent.

    Parents preservation: optional flag to carry over top N parents unmodified to next generation.

    Elitism: keep top X genomes per population unmodified.

5.6 Speciation, Fitness Sharing, and Anti-stagnation

    Speciation:

        Genetic distance metric combines:

            Excess/disjoint gene counts (connections & neurons) weighted.

            Average weight differences on matching genes.

            Activation-function differences penalty.

        Use a threshold to cluster genomes into species.

        Assign reproduction slots proportional to species fitness (adjusted).

    Fitness sharing: divide fitness by species size so overcrowded species share reward.

    Stagnation handling:

        Track best fitness per species over N generations.

        If no improvement for N gens, reduce offspring share or cull species.

    Novelty:

        Optionally compute novelty metric (behavioral descriptors) used as additional fitness or secondary objective to encourage exploration.

6. Rewards, Penalties & Fitness Calculation

    Reward components (sliders in UI):

        distance_traveled_weight

        average_speed_weight

        turning_frequency_weight (encourage smooth cornering or discourage oversteering)

        network_novelty_weight

    Penalties:

        Collision with walls/cars penalty value.

        Instant failure condition: collision with wall angle > 30° at speed > 40 KPH (immediate end, big negative fitness or zero).

    Runtime tuning:

        All weights adjustable via sliders; changes take effect next generation/round or immediately per design.

    Fitness final formula (example):

    fitness = w1 * normalized_distance + w2 * normalized_avg_speed + w3 * (1 / (1 + turning_freq)) + w4 * novelty - penalty_collisions - penalty_instant_fail

        Normalize each component into [0,1] before weighting.

7. UI & UX Requirements
7.1 Main Menu & Side UI

    Icon menu with hover tooltips; icon for each module:

        Rewards — opens side menu with sliders for every reward and penalty. Tooltip on hover.

        General — inputs: TimePerRound (seconds), Mutation Rate (global baseline), Population Count (agents per population), Number of Populations.

        Reproduction — dropdowns and inputs:

            Selection (Best, Tournament, Roulette)

            Crossover (Single Point, Uniform)

            Weight Decay input (float)

            Preserve Parents toggle and number preserved

    Reward icon should indicate (visual highlight) and show the sliders when clicked; show small tooltip on hover (as requested).

    Changes should be applied in real-time where feasible or explicitly marked to apply next generation.

7.2 Visualization

    Cars rendered top-down with:

        Body color from genome gene.

        Rear spoiler color: population color.

    Overlay metrics per car (on demand): speed, fitness, rank.

    Debug overlays:

        Sensor rays (toggle)

        Surface friction regions visualization (toggle)

        Neural activation heatmap or simplified display per inspected agent

        Collision highlight & crash replay (optional)

7.3 Controls

    Pause, step (advance one physics step), fast-forward (for headless simulation)

    “Render best N” mode to watch top performers visually while batch evolving others.

7.4 Window
    - Window resize does not change simulation results.
    - Zoom & pan do not affect physics.
    - Hover tooltips and sliders function as intended.

8. Simulation Modes & Performance

    Real-time mode: render everything; target interactive frame rates (60 FPS with few agents).

    Headless batch mode: turn off rendering, run physics and networks in tight loops to accelerate training; intended for evolutionary runs that take many generations.

    Hybrid: run most in headless and periodically render snapshots or only render best individuals.

Performance notes:

    Use NumPy for vector math in sensors and physics where possible.

    Keep forward-pass efficient; cache connection lists per neuron.

    Consider JIT (Numba) for heavy loops as optimization later (optional).

9. Persistence, Checkpointing & Experiment Management

    Save full experiment state periodically:

        All populations/genomes, generation number, RNG seed, track seed/config, current species assignments, optimizer/evolution settings.

    Format: JSON or compressed binary (pickle optional, but JSON recommended for cross-version readability).

    Provide UI for:

        Save snapshot now

        Load snapshot

        Auto-save toggle & frequency

    Include experiment metadata (notes, author, date).

10. Debugging, Visualization & Data Collection Tools

    Sensor visualization: draw sensor rays and hit points.

    Genome inspector: show neurons, connections, weights, activation per selected genome.

    Replay: record and replay rounds at selectable speed.

    Logging:

        Historical best fitness per generation.

        Species sizes.

        Mutation statistics (how often new neurons/connections appear).

    Unit tests: physics invariants, sensor geometry, forward-pass correctness, mutation reproducibility (with seed).

11. Acceptance Criteria & Tests

For each major module:

Physics

    Unit tests verify wheel slip behavior with known inputs.

    Track collision detection triggers failure when angle/speed thresholds met.

Sensors

    Given a static scene, sensor rays return expected normalized distances.

    Friction sensors correctly sample terrain values.

Neural Network & GA

    Forward pass produces stable outputs for a known genome.

    Recurrence memory updates and decay produce expected values in a test loop.

    Mutation operators can perform add/remove neuron/connection and keep genome valid.

    Crossover preserves innovation numbers and recombines in a reproducible way.

Speciation & Evolution

    Species are created and assigned correctly by distance metric.

    Reproduction yields new generation of expected size with elitism/preservation respected.

UI

    Changing a slider updates runtime parameters.

    Hover tooltip shows when mouse is over icons.

Persistence

    Save & load restore full experiment state byte-for-byte (or functionally equivalent).

12. Example Data Structures & Pseudocode Snippets
Genome connection gene (Python dict example)

conn = {
    "conn_id": 1001,
    "from_id": 2,
    "to_id": 42,
    "weight": 0.314,
    "enabled": True,
    "recursion": False,
    "innovation_number": 1201
}

Forward pass pseudocode (recursive memory)

def forward_pass(genome, inputs, neuron_memory, decay=0.9):
    outputs = {}
    # initialize input neurons
    for i, val in inputs.items():
        outputs[i] = val

    # process by layer order (0..max_layer)
    for layer in sorted_layers(genome):
        for neuron in neurons_in_layer(layer, genome):
            in_sum = neuron.bias
            for conn in incoming_connections(neuron, genome):
                if not conn.enabled: continue
                if conn.recursion:
                    src_val = neuron_memory.get(conn.from_id, 0.0)
                else:
                    src_val = outputs.get(conn.from_id, 0.0)
                in_sum += conn.weight * src_val
            outputs[neuron.id] = activate(in_sum, neuron.activation)

    # update memory for neurons used in recurrence
    for nid in outputs:
        neuron_memory[nid] = decay * neuron_memory.get(nid, 0.0) + (1 - decay) * outputs[nid]

    return {o_id: outputs[o_id] for o_id in output_neuron_ids(genome)}

13. Suggested Default Hyperparameters (tunable via UI)

    Population count (per population): 50

    Number of populations: 4

    Mutation rates: see section 5.4 defaults

    Speciation threshold: tuned (start 3.0)

    Memory decay: 0.85

    Max hidden layers: evolve up to 4

    Simulation step per second: 60

14. Risk Areas & Mitigations

    Physics blowups: clamp outputs and maintain small timesteps. Mitigate with safety clamping.

    Evolution stagnation: implement speciation, novelty, and adaptive mutation rates.

    Performance: use headless mode to evolve; optimize hot paths with NumPy or JIT as needed.

    Complex genomes divergence: cap genome complexity or charge complexity cost to fitness.

15. Deliverables per Milestone

    Working physics engine + simple test track

    Sensor module + normalization tests

    Basic NN forward pass + action mapping

    GA core: gene structures, mutation operators, crossover

    Recurrence implemented + test demonstrating rudimentary memory usage

    Speciation + fitness sharing

    UI with Reward/General/Reproduction icons and sliders + tooltip on hover

    Headless training mode + checkpointing

    Debug visualizations and logging

    Full integration test suite and performance bench

16. Implementation Notes & Best Practices

    Use a consistent RNG seed for deterministic testing; allow randomness in production.

    Keep genome innovation numbering centralized to preserve crossover semantics.

    Log mutation events and their effects — crucial for debugging evolutionary dynamics.

    Start with small populations and short tracks to validate pipeline; scale up later.

    Use modular code—separate physics, sensors, GA, and UI for easier maintenance and testing.