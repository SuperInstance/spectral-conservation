use nalgebra::{DMatrix, DVector};
use spectral_conservation::*;

fn state(i: f64) -> SpectralState {
    let mut s = spectral_state(&DMatrix::identity(3, 3)).unwrap();
    s.invariant = i;
    s
}

#[test]
fn an_invariant_that_jumps_is_never_reported_as_conserved() {
    let mut m = ConservationMonitor::default_threshold();
    for k in 0..6 {
        let st = m.step(&state(if k % 2 == 0 { 1.0 } else { 100.0 }));
        if k > 0 {
            assert_eq!(st.alert, Alert::Chop, "step {k}");
        } else {
            assert_ne!(st.alert, Alert::None);
        }
    }
}

#[test]
fn random_coupling_has_both_signs() {
    let c = random_coupling(10, 42);
    assert!(c.iter().any(|&v| v > 0.0) && c.iter().any(|&v| v < 0.0));
}

#[test]
fn rank_one_gap_is_the_eigenvalue() {
    let s = spectral_state(&DMatrix::from_diagonal(&DVector::from_vec(vec![5.0, 0.0]))).unwrap();
    assert!((s.gamma - 5.0).abs() < 1e-12 && (s.invariant - s.gamma - s.entropy).abs() < 1e-12);
}

#[test]
fn a_bad_coupling_is_an_error_not_a_zero() {
    let x = DVector::from_vec(vec![1.0, 1.0]);
    let f = |_: &DVector<f64>| -DMatrix::<f64>::identity(2, 2);
    assert!(run_trajectory(&x, &f, &tanh_activation, 3).is_err());
}

#[test]
fn an_asymmetric_matrix_is_refused() {
    let c = DMatrix::from_row_slice(2, 2, &[1.0, 5.0, -5.0, 1.0]);
    assert!(spectral_state(&c).is_err());
}

#[test]
fn input_outside_what_is_supported_is_refused() {
    assert!(spectral_state(&DMatrix::from_element(2, 2, f64::NAN)).is_err());
    assert!(spectral_state(&DMatrix::zeros(2, 3)).is_err());
    let x = DVector::from_vec(vec![1.0, 1.0]);
    let wrong = |_: &DVector<f64>| DMatrix::<f64>::identity(3, 3);
    assert!(run_trajectory(&x, &wrong, &tanh_activation, 3).is_err());
    assert!(run_trajectory(&x, &wrong, &tanh_activation, usize::MAX).is_err());
    assert!(commutator_norm(&x, &DMatrix::identity(3, 3)).is_none());
}
