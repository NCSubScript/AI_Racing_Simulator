
# Project Plan: Evolutionary AI Top-Down Racing Simulator

## 1. Overview
This project will create a **top-down 2D race track generator** with **realistic driving physics**, **surface friction simulation**, and **AI agents** powered by a **custom NEAT + Genetic Algorithm system** implemented entirely in-house using **Pygame** and **NumPy**.  
The system will feature:
- Procedurally generated tracks with progressive difficulty and mixed terrain.
- Realistic vehicle physics including tire grip, acceleration, braking, and wheel spin.
- An advanced neural network architecture supporting memory through recursive connections.
- An evolutionary training system with visualization tools and a professional, interactive UI.
- Scalable simulation modes, including a **headless fast-forward mode** for accelerated training.

---

## 2. Track & Environment Generation

### 2.1 Procedural Track Generation
- **Track length:** Between **1 km** (shortest) and **10 km** (longest).
- **Progressive difficulty:**
  1. Simple asphalt tracks with few turns.
  2. Tighter turns on asphalt.
  3. Dirt tracks with reduced friction.
  4. Ice tracks with very low friction.
  5. Mixed-terrain tracks combining asphalt, dirt, and ice.
- **Features:**
  - Realistic curves and corner banking.
  - Start/finish line.
  - Continuous walls enclosing track boundaries.
  - Proper scale in meters.

### 2.2 Terrain Types
- Asphalt (high grip).
- Dirt (medium grip).
- Ice (low grip).
- Surface blending for mixed-terrain tracks.

---

## 3. Vehicle Physics & Rendering

### 3.1 Vehicle Physics
- Wheel spin simulation.
- Realistic acceleration, braking, and cornering forces.
- Tire grip modeled per surface type.
- Collision detection with:
  - Other cars.
  - Track walls.
- **Instant failure rule:** Collision with wall > 30° impact angle & > 40 km/h speed ends the run.

### 3.2 Vehicle Visual Representation
- Cars resemble **F1 race cars**:
  - Turning wheels responsive to NN steering output.
  - Brake indicator light.
  - Acceleration indicator light.
- **Population-based colors:**
  - Rear spoiler color matches population color.
- **Dynamic sprite generation:**
  - When genetic mutations change car appearance, regenerate sprites for performance.
- **Rendering optimization:**
  - Draw only the top contender from each population in visual mode.
  - Full simulation of all agents still runs in background.

---

## 4. AI System: Custom NEAT + Genetic Algorithm

### 4.1 Neural Network Structure
- **Max hidden layers:** 4 (evolved, not fixed at start).
- **Mutations affect:**
  - Weights.
  - Biases.
  - Connections (including adding/removing).
  - Activation functions.
  - Structural changes (new neurons/layers).
- **Recursive connections supported:**
  - Output from previous forward pass stored & fed to connected neurons in next pass (rudimentary memory).
  - State decay to prevent runaway values.

### 4.2 Input Neurons
1. **Obstacle detection:**
   - 7 forward-facing distance sensors (22° apart, center at car front).
   - 5 rear-facing distance sensors (36° apart, center at car rear).
2. **Surface detection:**
   - 4 neurons for friction under each wheel.
   - 3 neurons: friction ahead in **velocity direction** (1, 3, 5 car lengths).
   - 3 neurons: friction ahead in **acceleration direction** (1, 3, 5 car lengths).
3. **Motion vectors:**
   - Acceleration vector (x, y).
   - Velocity vector (x, y).

**All inputs normalized** to consistent numeric ranges for stable learning.

### 4.3 Output Neurons
- Steering (-1 to 1).
- Throttle (0 to 1).
- Brake (0 to 1).

**Outputs clamped & smoothed** to prevent physics instability.

### 4.4 Activation Functions
Hidden neurons can use one of:
ReLU, LeakyReLU, Tanh, Mish, GELU, PReLU, ELU, Swish, SeLU, SoftPlus, RReLU, Hardswish, Sigmoid, SoftSign, HardTanh, HardSigmoid, TanhShrink, SoftShrink, HardShrink.

### 4.5 Genetic Algorithm Genes
- **Physical appearance genes:**
  - Body color.
  - Spoiler color (population-based).
- **Neural structure genes:**
  - Number of hidden layers (0–4).
  - Neurons per layer.
  - Activation function per neuron.
  - Connection weights & biases.
  - Connection presence & recursion flag.
- **Behavioral genes:**
  - Mutation rates (structural, weights, biases, activations).
  - Recursion decay rate.

### 4.6 Evolutionary Process
- Implemented fully in-app for maximum control.
- **Selection methods:**
  - Best, Tournament, Roulette (selectable in UI).
- **Crossover methods:**
  - Single-point.
  - Uniform.
- **Population settings:**
  - Total agents.
  - Number of separate populations.
- **Speciation:**
  - NEAT-style species tracking by genetic distance.
  - Fitness sharing.
  - Stagnation culling.

### 4.7 Fitness Function
- Rewards:
  - Distance traveled.
  - Average speed.
  - Turning frequency.
  - Network novelty.
- Penalties:
  - Collisions with cars/walls.
- Configurable weights via **runtime sliders** in the UI.

---

## 5. Simulation Modes
- **Visual mode:** Renders only top agent from each population.
- **Headless mode:** No rendering, maximum speed simulation.
- **Fast-forward option** in visual mode.

---

## 6. UI/UX Design

### 6.1 General Requirements
- Professional, interactive design.
- Resizable window without affecting simulation accuracy.
- Zoom & pan of track view.
- Responsive layout scaling for different resolutions.

### 6.2 Menus & Controls
- **Main icon bar:**
  - Rewards tab (sliders for reward weights).
  - General tab:
    - Round time limit.
    - Mutation rate slider.
    - Population count input.
    - Number of populations.
  - Reproduction tab:
    - Selection method dropdown.
    - Crossover type dropdown.
    - Weight decay input.
    - Preserve parents toggle.
- **Debug tools:**
  - Toggle sensor ray visualization.
  - Toggle NN activation heatmap.
  - Show collisions.

### 6.3 Viewport Controls
- Zoom with mouse wheel (cursor-centered) and keyboard +/-.
- Pan with middle/right-click drag or arrow keys/WASD.
- Fit-to-track and reset view buttons.
- Camera modes: free, follow selected car, fit overview.

---

## 7. Save/Load & Checkpointing
- Save simulation state every **10 generations**.
- Keep the **last 10 save points** (rolling overwrite to prevent disk thrash).
- Revert to any of the last 10 save points via UI.
- Saved state includes:
  - Track data.
  - Agent genomes.
  - NEAT & GA parameters.
  - Generation number.

---

## 8. Sprite Generation & Rendering Policy

### 8.1 Sprite Generation Pipeline
- Layered sprite composition (body, wheels, spoiler, lights).
- Regenerate sprites on appearance gene changes only.
- Cache sprites keyed by appearance hash (e.g., SHA256 of appearance params).
- LOD variants: icon (distant), mid-res, full-res.
- PIL fallback for headless sprite generation; pygame surfaces for interactive rendering.

### 8.2 Rendering Policy
- Render only the top contender from each population by default.
- Inspection mode can render more agents.
- LOD selection based on camera zoom.
- Wheel steering & rotation mapped to NN outputs.

---

## 9. Performance & Optimization
- Vectorize physics/sensor computations with NumPy.
- Headless mode disables rendering for speed.
- Sprite cache with LRU eviction and memory cap.
- Optional JIT (Numba) later for hot loops.
- Consider simulation/render threading with snapshotting to avoid race conditions.

---

## 10. Development Phases & Milestones
1. Core physics & rendering engine.
2. Procedural track generation & terrain simulation.
3. Vehicle physics & collision handling.
4. Custom NEAT + GA implementation.
5. Sensor & NN I/O pipeline.
6. Speciation & evolutionary control logic.
7. UI development & visualization tools.
8. Save/load checkpoint system.
9. Optimization & headless simulation.
10. Testing & tuning.

---

## 11. Acceptance Criteria & Tests

### Physics
- Wheel slip behavior tests with known inputs.
- Collision detection triggers instant failure when thresholds exceeded.

### Sensors
- Sensor rays return expected normalized distances in static scenes.
- Friction sensors sample terrain accurately.

### Neural Network & GA
- Forward pass stable; recurrence memory decays as expected.
- Mutation operators validly add/remove neurons/connections.
- Crossover preserves innovation semantics.

### UI
UI & UX Requirements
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

### Save/Load
- Checkpoints saved every 10 generations and rotated preserving last 10 saves.
- Load restores simulation state to a functional equivalent.

---

## 12. Data Formats & Example Structures

### 12.1 Genome JSON Schema (high-level)
```json
{
  "id": "<unique>",
  "generation": 123,
  "population": 1,
  "species": 2,
  "neurons": [
    {"neuron_id": 1, "type": "input", "activation": "linear", "bias": 0.0, "layer": 0},
    ...
  ],
  "connections": [
    {"conn_id": 101, "from_id":1, "to_id": 201, "weight": 0.123, "enabled": true, "recursion": false, "innovation": 1001},
    ...
  ],
  "appearance": {"body_color": "#FF0000", "spoiler_color": "#00FF00"},
  "mutation_rates": {
    "weight": 0.8, "bias": 0.3, "add_connection": 0.05, "add_neuron": 0.03, "activation": 0.02, "recursion": 0.01
  }
}
```

---

## 13. Pseudocode Snippets

### 13.1 Forward Pass with Recurrence
```python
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
                in_sum += conn.weiaght * src_val
            outputs[neuron.id] = activate(in_sum, neuron.activation)

    # update memory for neurons used in recurrence
    for nid in outputs:
        neuron_memory[nid] = decay * neuron_memory.get(nid, 0.0) + (1 - decay) * outputs[nid]

    return {o_id: outputs[o_id] for o_id in output_neuron_ids(genome)}
```

---

## 14. Recommended Default Hyperparameters (tunable)
- Population per population: 50
- Number of populations: 4
- Mutation rates: see genome schema defaults
- Speciation threshold: 3.0 (tune)
- Memory decay: 0.85
- Max hidden layers: evolve up to 4
- Simulation tick rate: 60 Hz

---

## 15. Next Steps
- Produce project skeleton and repo layout.
- Implement the first three milestones (physics, track, sensors).
- Add NN & GA minimal implementation and test a simple evolution loop.
- Add UI and checkpointing.
- Iterate on performance and tuning.

---

## 16. Appendix: Risks & Mitigations
- Physics blowups: Clamp outputs, small timesteps, safety checks.
- Evolution stagnation: Speciation, novelty rewards, adaptive mutation rates.
- Performance: Headless mode, vectorized math, sprite caching.
- Complexity growth: Complexity penalty in fitness or hard caps.

---
