# spectral-conservation

**Track spectral conservation in coupled nonlinear dynamics — know instantly when your system is drifting.**

[![License](https://img.shields.io/badge/license-MIT-blue)]()

## Why?

In coupled nonlinear dynamics you may want to know whether the shape of the coupling matrix is holding steady. This crate computes I(x) = γ(x) + H(x) at each step and reports how much it has varied.

I depends on the coupling matrix alone. For a fixed matrix it is constant by definition. For a matrix that changes with the state it can change by any amount, so the CV is a measurement of your system, not a guarantee about it.

## Install

```toml
[dependencies]
spectral-conservation = "0.2"
nalgebra = "0.33"
```

Or: `cargo add spectral-conservation`

## The quantity

For dynamics of the form `x_{t+1} = σ(C(x_t) · x_t)`:

```text
I(x) = γ(x) + H(x)
     = spectral_gap(C) + participation_entropy(C)
```

Both parts use the positive eigenvalues of C. C must be symmetric and finite.

## Quick Start

```rust
use spectral_conservation::*;

// Create a coupling matrix
let c = random_coupling(10, 42);

// Compute spectral state
let state = spectral_state(&c).unwrap();
println!("γ = {}, H = {}, I = {}", state.gamma, state.entropy, state.invariant);
println!("PR = {}, effective_rank = {}", state.participation_ratio, state.effective_rank);

// Track it over a trajectory
let x0 = nalgebra::DVector::from_element(10, 0.5);
let coupling = |x: &nalgebra::DVector<f64>| hebbian_coupling(x, 10);
let result = run_trajectory(&x0, &coupling, &tanh_activation, 100).unwrap();
for (step, status) in result.states.iter().enumerate() {
    println!("Step {}: I = {:.6}, CV = {:?}, Alert = {:?}", step, status.spectral.invariant, status.cv, status.alert);
}
```

## Regimes

| Regime | Meaning |
|--------|---------|
| **Unknown** | fewer than two values, so no CV |
| **Structural** | participation ratio below 1.5 and CV below 0.015 |
| **Dynamical** | CV below 0.015 |
| **Transitional** | CV from 0.015 up to 0.05 |
| **Degraded** | CV 0.05 or more |

The monitor leaves the first 5 values out of the CV once at least two values follow them.

## About the reported experiments

Earlier versions of this page reported that I is nearly conserved across thousands of configurations, with a commutator correlation of r = 0.965. Those experiments are not in this repository and the code here does not reproduce them.

## Features

- **Spectral state computation**: Eigenvalues, spectral gap, participation entropy, participation ratio
- **Conservation monitor**: Track I(x) over trajectories with automatic CV computation and alert levels
- **Commutator diagnostic**: Compute ||[D,C]||_F as a diagnostic
- **Built-in coupling functions**: Random, Hebbian, Attention
- **Trajectory runner**: Full dynamics simulation with conservation tracking
- **Regime classification**: Automatic Structural / Dynamical / Transitional / Degraded

## API

### Core Functions

- `spectral_state(C)` → Spectral decomposition with I, γ, H, PR, effective rank
- `commutator_norm(diag, C)` → ||[D,C]||_F diagnostic
- `saturation_diagonal(z)` → D = diag(sech²(z)) for tanh dynamics

### Monitor

- `ConservationMonitor::new(threshold)` → Track conservation over trajectories
- `monitor.step(&state)` → ConservationStatus with CV, alert, regime
- `monitor.step_with_commutator(&state, &diag, &C)` → Status with commutator diagnostic

### Dynamics

- `run_trajectory(x0, coupling_fn, activation_fn, steps)` → Full trajectory with CV, or an error
- `random_coupling(n, seed)` → Symmetric random matrix
- `hebbian_coupling(x, n)` → State-dependent Hebbian
- `attention_coupling(x, temperature)` → Softmax attention

## Related

- **[flux-lucid](https://github.com/SuperInstance/flux-lucid)** — Uses spectral-conservation for constraint-aware state tracking
- **[constraint-theory-core](https://github.com/cocapn/constraint-theory-core)** — Eisenstein integer precision and zero-drift
- **[eisenstein](https://github.com/SuperInstance/eisenstein)** — Eisenstein integer arithmetic (mathematical foundation)
- **[ASSEMBLY-GUIDE](https://github.com/SuperInstance/plato-training/blob/master/ASSEMBLY-GUIDE.md)** — How all components fit together

## Reference

Forgemaster & Digennaro (2026). "Spectral Near-Conservation in Coupled Nonlinear Dynamics: An Empirical Discovery with 18 Cycles of Automated Falsification." Draft.

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/spectral-conservation
- crates.io: https://crates.io/crates/spectral-conservation
- Sibling crate: [spectral-prosody](https://crates.io/crates/spectral-prosody)
- Sibling crate: [spectral-est](https://crates.io/crates/spectral-est)
- Sibling crate: [spectral-fleet](https://crates.io/crates/spectral-fleet)
- Sibling crate: [spectral-graph-v2](https://crates.io/crates/spectral-graph-v2)

## License

MIT
