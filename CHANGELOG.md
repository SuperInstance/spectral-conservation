# Changelog

## 0.2.0

- The monitor no longer reports a CV of 0 when only one value follows the warmup.
  A CV that is not known is `None`, with `Alert::Unknown` and `Regime::Unknown`.
- `run_trajectory` returns an error instead of recording I = 0 for a coupling it
  cannot decompose.
- `spectral_state` refuses asymmetric, non-square and non-finite matrices.
- With one positive eigenvalue the gap is that eigenvalue.
- `random_coupling` now has entries of both signs (it had only negative ones).
- `commutator_norm` returns `None` on a size mismatch.
- "Structural" also needs a low CV.
- Licence is MIT.
