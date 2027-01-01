# Changelog

## 0.2.0

### Fixed
- Distances between points more than a few units apart were wrong. `OptimalTransport` now solves the transport problem exactly.
- Sinkhorn works in the log domain and returns an error when it has not converged.
- The barycenter was a plain weighted average. It is now the entropic barycenter.
- `flow_to_origin` no longer changes the weights.
- `mean` and `covariance` divide by the total weight.
- Bad masses, costs or positions are errors, and sizes are limited.

### Changed
- Methods that compute something return `Result<_, OtError>`.
- `barycenter` takes the regularization as a fourth argument.
- `JKOScheme` has no `regularization` field.
- New: `OptimalTransport::plan`, `AgentDistribution::validate`.

## 0.1.0

- First release.
