#![allow(non_snake_case)] // C is the coupling matrix
//! # Spectral Conservation
//!
//! Tracks the spectral first integral I(x) = γ(x) + H(x) in coupled nonlinear
//! dynamics of the form x_{t+1} = σ(C(x_t) · x_t).
//!
//! ## The quantity
//!
//! I = spectral gap + participation entropy of the positive eigenvalues of C.
//! It depends on C alone, so it is constant for a fixed coupling and can take
//! any course for a coupling that changes. The monitor measures how much it
//! varied; it does not show that it is conserved in general.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::fmt;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// ---------------------------------------------------------------------------
// Core Types
// ---------------------------------------------------------------------------

/// Alert level for conservation monitoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Alert {
    /// Not known: fewer than two values, or a value that is not finite
    Unknown,
    /// CV below 0.01 and below the threshold
    None,
    /// CV from 0.01 up to the threshold
    Warning,
    /// CV at or above the threshold
    Chop,
}

/// Conservation regime classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Regime {
    /// The CV is not known
    Unknown,
    /// Participation ratio below 1.5 and CV below 0.015
    Structural,
    /// CV below 0.015
    Dynamical,
    /// CV from 0.015 up to 0.05
    Transitional,
    /// CV at or above 0.05
    Degraded,
}

/// Spectral decomposition result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralState {
    /// Positive eigenvalues, sorted descending
    pub eigenvalues: Vec<f64>,
    /// Spectral gap γ = λ₁ - λ₂, where λ₂ counts as 0 if it is not positive
    pub gamma: f64,
    /// Participation entropy H = -Σ pᵢ ln(pᵢ)
    pub entropy: f64,
    /// Spectral first integral I = γ + H
    pub invariant: f64,
    /// Participation ratio PR = (Σλᵢ)²/(Σλᵢ²)
    pub participation_ratio: f64,
    /// Effective rank
    pub effective_rank: f64,
}

/// Conservation status snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConservationStatus {
    /// Current spectral state
    pub spectral: SpectralState,
    /// Running mean of I
    pub mean_i: f64,
    /// Running std of I
    pub std_i: f64,
    /// Coefficient of variation, or `None` when it is not known
    pub cv: Option<f64>,
    /// Number of steps tracked
    pub steps: usize,
    /// Current alert level
    pub alert: Alert,
    /// Current regime
    pub regime: Regime,
    /// Commutator ||[D,C]|| (diagnostic)
    pub commutator_norm: Option<f64>,
}

// ---------------------------------------------------------------------------
// Error Type
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum SpectralError {
    /// Matrix too small (need at least 2×2)
    MatrixTooSmall(usize),
    /// No positive eigenvalues
    NoPositiveEigenvalues,
    /// Eigenvalue decomposition failed
    EigenDecompositionFailed(String),
    /// The matrix is not square and symmetric
    NotSymmetric,
    /// The matrix has a value that is not finite
    NotFinite,
    /// A vector or matrix does not have the size of the state
    SizeMismatch,
    /// A size or step count is outside what is supported
    OutOfRange(usize),
}

impl fmt::Display for SpectralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MatrixTooSmall(n) => write!(f, "matrix too small: {}×{}", n, n),
            Self::NoPositiveEigenvalues => write!(f, "no positive eigenvalues"),
            Self::EigenDecompositionFailed(s) => {
                write!(f, "eigenvalue decomposition failed: {}", s)
            }
            Self::NotSymmetric => write!(f, "matrix is not square and symmetric"),
            Self::NotFinite => write!(f, "matrix has a value that is not finite"),
            Self::SizeMismatch => write!(f, "size does not match the state"),
            Self::OutOfRange(n) => write!(f, "size or step count {} is not supported", n),
        }
    }
}

impl std::error::Error for SpectralError {}

// ---------------------------------------------------------------------------
// Core Computations
// ---------------------------------------------------------------------------

/// Largest matrix size that is decomposed.
pub const MAX_SIZE: usize = 2048;
/// Longest trajectory that is run.
pub const MAX_STEPS: usize = 100_000;

/// Compute spectral state from a symmetric coupling matrix.
pub fn spectral_state(C: &DMatrix<f64>) -> Result<SpectralState, SpectralError> {
    let n = C.nrows();
    if n < 2 {
        return Err(SpectralError::MatrixTooSmall(n));
    }

    if n > MAX_SIZE {
        return Err(SpectralError::OutOfRange(n));
    }
    if C.ncols() != n {
        return Err(SpectralError::NotSymmetric);
    }
    if C.iter().any(|v| !v.is_finite()) {
        return Err(SpectralError::NotFinite);
    }
    // Only rounding-sized asymmetry is averaged away.
    if (C - C.transpose()).amax() > 1e-9 * C.amax() {
        return Err(SpectralError::NotSymmetric);
    }
    let C_sym = (C + C.transpose()) * 0.5;

    let eigen = C_sym
        .try_symmetric_eigen(f64::EPSILON, 100 * n * n)
        .ok_or_else(|| SpectralError::EigenDecompositionFailed("no convergence".into()))?;
    let mut eigenvalues: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    if eigenvalues.iter().any(|v| !v.is_finite()) {
        return Err(SpectralError::NotFinite);
    }
    eigenvalues.sort_by(|a, b| b.total_cmp(a));

    // Keep the eigenvalues that are positive beyond rounding.
    let largest = eigenvalues.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let pos_eigs: Vec<f64> = eigenvalues
        .iter()
        .filter(|&&e| e > 1e-12 * largest)
        .copied()
        .collect();
    if pos_eigs.is_empty() {
        return Err(SpectralError::NoPositiveEigenvalues);
    }

    // Spectral gap γ = λ₁ - λ₂
    let gamma = pos_eigs[0] - pos_eigs.get(1).copied().unwrap_or(0.0);

    // Participation entropy H = -Σ pᵢ ln(pᵢ)
    let total: f64 = pos_eigs.iter().sum();
    let probs: Vec<f64> = pos_eigs.iter().map(|&e| e / total).collect();
    let entropy: f64 = -probs
        .iter()
        .filter(|&&p| p > 1e-15)
        .map(|&p| p * p.ln())
        .sum::<f64>();

    // Spectral first integral
    let invariant = gamma + entropy;

    // Participation ratio PR = (Σλᵢ)²/(Σλᵢ²), from the shares to avoid overflow
    let participation_ratio = 1.0 / probs.iter().map(|p| p * p).sum::<f64>();

    // Effective rank
    let effective_rank = participation_ratio;

    Ok(SpectralState {
        eigenvalues: pos_eigs,
        gamma,
        entropy,
        invariant,
        participation_ratio,
        effective_rank,
    })
}

/// Compute commutator norm ||[D,C]||_F where D = diag(d).
/// `None` if `C` is not square with the size of `d`.
pub fn commutator_norm(diag: &DVector<f64>, C: &DMatrix<f64>) -> Option<f64> {
    // D·C - C·D = diag(d)·C - C·diag(d)
    let n = diag.len();
    if C.nrows() != n || C.ncols() != n {
        return None;
    }
    let mut dc = C.clone();
    for i in 0..n {
        for j in 0..n {
            dc[(i, j)] *= diag[i];
        }
    }
    let mut cd = C.clone();
    for i in 0..n {
        for j in 0..n {
            cd[(i, j)] *= diag[j];
        }
    }
    let commutator = &dc - &cd;
    // Frobenius norm
    Some(commutator.iter().map(|x| x * x).sum::<f64>().sqrt())
}

// ---------------------------------------------------------------------------
// Conservation Monitor
// ---------------------------------------------------------------------------

/// Tracks spectral conservation quality over a trajectory.
pub struct ConservationMonitor {
    /// History of I values
    i_history: Vec<f64>,
    /// CV alert threshold
    cv_threshold: f64,
    /// Warmup steps before computing CV
    warmup: usize,
    /// Baseline I (from first measurement)
    baseline_i: Option<f64>,
}

impl ConservationMonitor {
    /// Create a new monitor with given CV threshold.
    pub fn new(cv_threshold: f64) -> Self {
        Self {
            i_history: Vec::new(),
            cv_threshold,
            warmup: 5,
            baseline_i: None,
        }
    }

    /// Create a monitor with default threshold (0.03).
    pub fn default_threshold() -> Self {
        Self::new(0.03)
    }

    /// Record a new spectral state and return updated conservation status.
    pub fn step(&mut self, state: &SpectralState) -> ConservationStatus {
        if self.baseline_i.is_none() {
            self.baseline_i = Some(state.invariant);
        }
        self.i_history.push(state.invariant);

        let n = self.i_history.len();
        // Warmup values are left out once two or more values follow them.
        let slice_start = if n >= self.warmup + 2 { self.warmup } else { 0 };
        let (mean_i, std_i, cv) = spread(&self.i_history[slice_start..]);

        let alert = match cv {
            None => Alert::Unknown,
            // A threshold that is NaN is never passed.
            Some(cv) if cv < self.cv_threshold && cv < 0.01 => Alert::None,
            Some(cv) if cv < self.cv_threshold => Alert::Warning,
            Some(_) => Alert::Chop,
        };

        let regime = match cv {
            None => Regime::Unknown,
            Some(cv) if cv < 0.015 && state.effective_rank < 1.5 => Regime::Structural,
            Some(cv) if cv < 0.015 => Regime::Dynamical,
            Some(cv) if cv < 0.05 => Regime::Transitional,
            Some(_) => Regime::Degraded,
        };

        ConservationStatus {
            spectral: state.clone(),
            mean_i,
            std_i,
            cv,
            steps: n,
            alert,
            regime,
            commutator_norm: None,
        }
    }

    /// Record a step with commutator diagnostic.
    pub fn step_with_commutator(
        &mut self,
        state: &SpectralState,
        diag: &DVector<f64>,
        coupling: &DMatrix<f64>,
    ) -> ConservationStatus {
        let comm = commutator_norm(diag, coupling);
        let mut status = self.step(state);
        status.commutator_norm = comm;
        status
    }

    /// Get the history of I values.
    pub fn history(&self) -> &[f64] {
        &self.i_history
    }

    /// Reset the monitor.
    pub fn reset(&mut self) {
        self.i_history.clear();
        self.baseline_i = None;
    }
}

// ---------------------------------------------------------------------------
// Coupling Dynamics
// ---------------------------------------------------------------------------

/// Mean, sample standard deviation and coefficient of variation.
fn spread(values: &[f64]) -> (f64, f64, Option<f64>) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() < 2 {
        return (mean, 0.0, None);
    }
    let var = values.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    let std = var.sqrt();
    let cv = std / mean.abs();
    (mean, std, cv.is_finite().then_some(cv))
}

/// Run a trajectory and track conservation.
///
/// Stops with an error at the first coupling that has no spectral state, when a
/// size does not match the state, or when `steps` is 0 or above [`MAX_STEPS`].
pub fn run_trajectory(
    initial: &DVector<f64>,
    coupling_fn: &dyn Fn(&DVector<f64>) -> DMatrix<f64>,
    activation: &dyn Fn(&DVector<f64>) -> DVector<f64>,
    steps: usize,
) -> Result<TrajectoryResult, SpectralError> {
    if steps == 0 || steps > MAX_STEPS {
        return Err(SpectralError::OutOfRange(steps));
    }
    let mut monitor = ConservationMonitor::default_threshold();
    let mut x = initial.clone();
    let mut states = Vec::new();

    for _t in 0..steps {
        let C = coupling_fn(&x);
        if C.nrows() != x.len() || C.ncols() != x.len() {
            return Err(SpectralError::SizeMismatch);
        }
        let state = spectral_state(&C)?;

        let status = monitor.step(&state);
        states.push(status);

        // Advance dynamics
        let z = &C * &x;
        x = activation(&z);
    }

    let history = monitor.history().to_vec();
    let (mean, std, cv) = spread(&history);

    Ok(TrajectoryResult {
        states,
        i_history: history,
        final_state: x,
        cv,
        mean_i: mean,
        std_i: std,
    })
}

/// Result of a trajectory simulation.
#[derive(Debug)]
pub struct TrajectoryResult {
    pub states: Vec<ConservationStatus>,
    pub i_history: Vec<f64>,
    pub final_state: DVector<f64>,
    /// `None` when not known (a single step)
    pub cv: Option<f64>,
    pub mean_i: f64,
    pub std_i: f64,
}

// ---------------------------------------------------------------------------
// Built-in Coupling Functions
// ---------------------------------------------------------------------------

/// Random static symmetric matrix with entries in [-1, 1) / √n.
pub fn random_coupling(n: usize, seed: u64) -> DMatrix<f64> {
    // Simple deterministic random generation
    let mut state = seed;
    let mut data = Vec::with_capacity(n * n);
    for _ in 0..n * n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = ((state >> 33) as f64) / (1u64 << 30) as f64 - 1.0;
        data.push(val / (n as f64).sqrt());
    }
    let mut C = DMatrix::from_row_slice(n, n, &data);
    // Symmetrize
    let Ct = C.transpose();
    C = (&C + &Ct) / 2.0;
    C
}

/// Hebbian coupling: C(x) = outer(x,x)/N + regularization.
pub fn hebbian_coupling(x: &DVector<f64>, n: usize) -> DMatrix<f64> {
    let mut C = x * x.transpose() / n as f64;
    // Add small diagonal for stability
    for i in 0..C.nrows() {
        C[(i, i)] += 0.01;
    }
    C
}

/// Attention coupling: softmax(x·xᵀ/√N).
pub fn attention_coupling(x: &DVector<f64>, temperature: f64) -> DMatrix<f64> {
    let n = x.len();
    let scale = 1.0 / (n as f64).sqrt() / temperature;
    let scores = x * x.transpose() * scale;

    // Softmax per row (simplified)
    let mut C = DMatrix::zeros(n, n);
    for i in 0..n {
        let row_max = (0..n)
            .map(|j| scores[(i, j)])
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = (0..n).map(|j| (scores[(i, j)] - row_max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for j in 0..n {
            C[(i, j)] = exps[j] / sum;
        }
    }

    // Symmetrize
    let Ct = C.transpose();
    (&C + &Ct) / 2.0
}

/// tanh activation function.
pub fn tanh_activation(z: &DVector<f64>) -> DVector<f64> {
    z.map(|x| x.tanh())
}

/// Compute the saturation diagonal D = diag(sech²(z)).
pub fn saturation_diagonal(z: &DVector<f64>) -> DVector<f64> {
    z.map(|x| 1.0 - x.tanh().powi(2))
}
