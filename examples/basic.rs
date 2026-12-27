fn main() {
    use spectral_conservation::*;

    // Create a coupling matrix
    let c = random_coupling(10, 42);

    // Compute spectral state
    let state = spectral_state(&c).unwrap();
    println!(
        "γ = {}, H = {}, I = {}",
        state.gamma, state.entropy, state.invariant
    );
    println!(
        "PR = {}, effective_rank = {}",
        state.participation_ratio, state.effective_rank
    );

    // Track it over a trajectory
    let x0 = nalgebra::DVector::from_element(10, 0.5);
    let coupling = |x: &nalgebra::DVector<f64>| hebbian_coupling(x, 10);
    let result = run_trajectory(&x0, &coupling, &tanh_activation, 100).unwrap();
    for (step, status) in result.states.iter().enumerate() {
        println!(
            "Step {}: I = {:.6}, CV = {:?}, Alert = {:?}",
            step, status.spectral.invariant, status.cv, status.alert
        );
    }
}
