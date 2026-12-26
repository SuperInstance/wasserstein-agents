//! Exact optimal transport, log-domain Sinkhorn and entropic barycenters.

use std::fmt;

/// The most points on either side of an exact transport problem.
pub const MAX_EXACT: usize = 512;
/// The most entries of a cost matrix for Sinkhorn.
pub const MAX_ENTRIES: usize = 1 << 20;

/// Why a result could not be computed.
#[derive(Debug, Clone, PartialEq)]
pub enum OtError {
    /// Shapes, masses, costs or parameters are not usable.
    Invalid(&'static str),
    /// The problem is larger than the limit.
    TooLarge,
    /// The iterations ran out before the tolerance was met.
    NotConverged { iterations: usize, error: f64 },
}

impl fmt::Display for OtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OtError::Invalid(why) => write!(f, "invalid input: {why}"),
            OtError::TooLarge => write!(f, "problem exceeds the size limit"),
            OtError::NotConverged { iterations, error } => {
                write!(
                    f,
                    "not converged after {iterations} iterations (error {error:e})"
                )
            }
        }
    }
}

impl std::error::Error for OtError {}

fn total(mass: &[f64]) -> Result<f64, OtError> {
    let sum: f64 = mass.iter().sum();
    if mass.iter().all(|m| m.is_finite() && *m >= 0.0) && sum.is_finite() && sum > 0.0 {
        Ok(sum)
    } else {
        Err(OtError::Invalid(
            "masses must be finite, non-negative and not all zero",
        ))
    }
}

/// Check a problem and return `nu` rescaled to exactly the mass of `mu`.
fn check(cost: &[Vec<f64>], mu: &[f64], nu: &[f64]) -> Result<Vec<f64>, OtError> {
    if cost.len() != mu.len() || cost.iter().any(|row| row.len() != nu.len()) {
        return Err(OtError::Invalid("cost must be mu.len() by nu.len()"));
    }
    if !cost.iter().flatten().all(|c| c.is_finite()) {
        return Err(OtError::Invalid("costs must be finite"));
    }
    let (a, b) = (total(mu)?, total(nu)?);
    if (a - b).abs() > 1e-9 * a.max(b) {
        return Err(OtError::Invalid("mu and nu must have the same total mass"));
    }
    Ok(nu.iter().map(|x| x * (a / b)).collect())
}

/// Entropy-regularized optimal transport in the log domain.
pub struct SinkhornSolver {
    pub regularization: f64,
    pub max_iterations: usize,
    /// Largest accepted L1 error of the row sums, relative to the total mass.
    pub tolerance: f64,
}

fn log_sum_exp(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + terms.map(|t| (t - max).exp()).sum::<f64>().ln()
}

/// `-cost / eps`, checked.
fn log_kernel(cost: &[Vec<f64>], eps: f64) -> Result<Vec<Vec<f64>>, OtError> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(OtError::Invalid("regularization must be positive"));
    }
    let k: Vec<Vec<f64>> = cost
        .iter()
        .map(|row| row.iter().map(|c| -c / eps).collect())
        .collect();
    if k.iter().flatten().all(|x| x.is_finite()) {
        Ok(k)
    } else {
        Err(OtError::Invalid("cost / regularization overflows"))
    }
}

impl SinkhornSolver {
    pub fn new(regularization: f64) -> Self {
        Self {
            regularization,
            max_iterations: 10_000,
            tolerance: 1e-8,
        }
    }

    /// The regularized transport plan, or an error if the row sums are still
    /// off by more than the tolerance after `max_iterations`. A small
    /// regularization relative to the costs converges slowly.
    pub fn solve(
        &self,
        cost: &[Vec<f64>],
        mu: &[f64],
        nu: &[f64],
    ) -> Result<Vec<Vec<f64>>, OtError> {
        let (n, m) = (mu.len(), nu.len());
        if n.saturating_mul(m) > MAX_ENTRIES {
            return Err(OtError::TooLarge);
        }
        let nu = check(cost, mu, nu)?;
        let k = log_kernel(cost, self.regularization)?;
        let mass: f64 = mu.iter().sum();
        let ln_mu: Vec<f64> = mu.iter().map(|x| x.ln()).collect();
        let ln_nu: Vec<f64> = nu.iter().map(|x| x.ln()).collect();
        let mut u = vec![0.0; n];
        let mut v = vec![0.0; m];
        let mut error = f64::INFINITY;
        for _ in 0..self.max_iterations {
            for i in 0..n {
                u[i] = ln_mu[i] - log_sum_exp((0..m).map(|j| k[i][j] + v[j]));
            }
            for j in 0..m {
                v[j] = ln_nu[j] - log_sum_exp((0..n).map(|i| k[i][j] + u[i]));
            }
            // Columns are now exact; measure the rows.
            error = (0..n)
                .map(|i| {
                    let row = (u[i] + log_sum_exp((0..m).map(|j| k[i][j] + v[j]))).exp();
                    (row - mu[i]).abs()
                })
                .sum::<f64>()
                / mass;
            if error <= self.tolerance {
                return Ok((0..n)
                    .map(|i| (0..m).map(|j| (u[i] + k[i][j] + v[j]).exp()).collect())
                    .collect());
            }
        }
        Err(OtError::NotConverged {
            iterations: self.max_iterations,
            error,
        })
    }

    pub fn transport_cost(plan: &[Vec<f64>], cost: &[Vec<f64>]) -> f64 {
        plan.iter()
            .zip(cost)
            .map(|(row, crow)| row.iter().zip(crow).map(|(p, c)| p * c).sum::<f64>())
            .sum()
    }
}

/// Exact optimal transport.
pub struct OptimalTransport;

impl OptimalTransport {
    /// An optimal plan, by successive shortest paths.
    pub fn plan(cost: &[Vec<f64>], mu: &[f64], nu: &[f64]) -> Result<Vec<Vec<f64>>, OtError> {
        let (n, m) = (mu.len(), nu.len());
        if n > MAX_EXACT || m > MAX_EXACT {
            return Err(OtError::TooLarge);
        }
        let mut demand = check(cost, mu, nu)?;
        let mut supply = mu.to_vec();
        // Adding a constant to every cost does not change which plan is best.
        let low = cost.iter().flatten().copied().fold(f64::INFINITY, f64::min);
        let c: Vec<Vec<f64>> = cost
            .iter()
            .map(|row| row.iter().map(|x| x - low).collect())
            .collect();
        if !c.iter().flatten().all(|x| x.is_finite()) {
            return Err(OtError::Invalid("the range of costs overflows"));
        }
        let tiny = supply.iter().sum::<f64>() * 1e-14;
        let mut flow = vec![vec![0.0; m]; n];
        let mut potential = vec![0.0; n + m];

        // Sources are nodes 0..n, sinks n..n+m.
        for _ in 0..4 * (n + m) * (n + m) {
            if supply.iter().all(|s| *s <= tiny) || demand.iter().all(|d| *d <= tiny) {
                return Ok(flow);
            }
            let mut dist = vec![f64::INFINITY; n + m];
            let mut from = vec![usize::MAX; n + m];
            let mut done = vec![false; n + m];
            for i in (0..n).filter(|&i| supply[i] > tiny) {
                dist[i] = 0.0;
            }
            while let Some(a) = (0..n + m)
                .filter(|&a| !done[a] && dist[a].is_finite())
                .min_by(|&a, &b| dist[a].total_cmp(&dist[b]))
            {
                done[a] = true;
                let neighbours = if a < n { n..n + m } else { 0..n };
                for b in neighbours {
                    let step = if a < n {
                        c[a][b - n] + potential[a] - potential[b]
                    } else if flow[b][a - n] > 0.0 {
                        -c[b][a - n] + potential[a] - potential[b]
                    } else {
                        continue;
                    };
                    let through = dist[a] + step.max(0.0);
                    if !done[b] && through < dist[b] {
                        dist[b] = through;
                        from[b] = a;
                    }
                }
            }
            let end = (0..m)
                .filter(|&j| demand[j] > tiny)
                .min_by(|&a, &b| {
                    let key = |j: usize| dist[n + j] + potential[n + j];
                    key(a).total_cmp(&key(b))
                })
                .ok_or(OtError::Invalid("no demand left"))?;
            let farthest = dist
                .iter()
                .filter(|d| d.is_finite())
                .fold(0.0, |a: f64, &b| a.max(b));
            for (p, d) in potential.iter_mut().zip(&dist) {
                *p += d.min(farthest);
            }

            // Walk back to a source with supply, find the bottleneck, apply it.
            let mut amount = demand[end];
            let mut at = n + end;
            while from[at] != usize::MAX {
                let prev = from[at];
                if prev >= n {
                    amount = amount.min(flow[at][prev - n]);
                }
                at = prev;
            }
            let start = at;
            amount = amount.min(supply[start]);
            let mut at = n + end;
            while from[at] != usize::MAX {
                let prev = from[at];
                if prev < n {
                    flow[prev][at - n] += amount;
                } else {
                    flow[at][prev - n] -= amount;
                }
                at = prev;
            }
            supply[start] -= amount;
            demand[end] -= amount;
        }
        Err(OtError::NotConverged {
            iterations: 4 * (n + m) * (n + m),
            error: supply.iter().sum(),
        })
    }

    /// The least total cost for the given cost matrix. With distances as costs
    /// and unit mass this is the Wasserstein-1 distance.
    pub fn wasserstein_1(cost: &[Vec<f64>], mu: &[f64], nu: &[f64]) -> Result<f64, OtError> {
        let value = SinkhornSolver::transport_cost(&Self::plan(cost, mu, nu)?, cost);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(OtError::Invalid("total cost overflows"))
        }
    }

    /// The same minimum, for a cost matrix of **squared** distances.
    pub fn wasserstein_2_squared(
        cost: &[Vec<f64>],
        mu: &[f64],
        nu: &[f64],
    ) -> Result<f64, OtError> {
        Self::wasserstein_1(cost, mu, nu)
    }

    /// Wasserstein-2 distance, for a cost matrix of **squared** distances.
    pub fn wasserstein_2(cost: &[Vec<f64>], mu: &[f64], nu: &[f64]) -> Result<f64, OtError> {
        Ok(Self::wasserstein_2_squared(cost, mu, nu)?.max(0.0).sqrt())
    }

    /// Entropy-regularized barycenter by iterative Bregman projections.
    ///
    /// Each input is `(masses, cost)` with `cost[i][j]` the cost from point `i`
    /// of the barycenter's support to point `j` of that input. Masses and
    /// weights are normalized to 1. Returns an error if the barycenter still
    /// changes by more than 1e-9 after `max_iterations`. Larger
    /// `regularization` blurs the result.
    pub fn barycenter(
        distributions: &[(&[f64], &[Vec<f64>])],
        weights: &[f64],
        max_iterations: usize,
        regularization: f64,
    ) -> Result<Vec<f64>, OtError> {
        if distributions.len() != weights.len() {
            return Err(OtError::Invalid("one weight for each distribution"));
        }
        let weight_sum = total(weights)?;
        let n = distributions[0].1.len();
        if n == 0 {
            return Err(OtError::Invalid("empty support"));
        }
        let mut entries: usize = 0;
        let mut inputs = Vec::new();
        for (masses, cost) in distributions {
            entries = entries.saturating_add(n.saturating_mul(masses.len()));
            if entries > MAX_ENTRIES {
                return Err(OtError::TooLarge);
            }
            if cost.len() != n || cost.iter().any(|row| row.len() != masses.len()) {
                return Err(OtError::Invalid("cost must be support by masses.len()"));
            }
            if !cost.iter().flatten().all(|c| c.is_finite()) {
                return Err(OtError::Invalid("costs must be finite"));
            }
            let sum = total(masses)?;
            let ln_b: Vec<f64> = masses.iter().map(|x| (x / sum).ln()).collect();
            inputs.push((ln_b, log_kernel(cost, regularization)?));
        }

        let mut u = vec![vec![0.0; n]; inputs.len()];
        let mut bary = vec![0.0; n];
        let mut error = f64::INFINITY;
        for _ in 0..max_iterations {
            let kv: Vec<Vec<f64>> = inputs
                .iter()
                .zip(&u)
                .map(|((ln_b, k), u)| {
                    let v: Vec<f64> = (0..ln_b.len())
                        .map(|j| ln_b[j] - log_sum_exp((0..n).map(|i| k[i][j] + u[i])))
                        .collect();
                    (0..n)
                        .map(|i| log_sum_exp(k[i].iter().zip(&v).map(|(a, b)| a + b)))
                        .collect()
                })
                .collect();
            let ln_a: Vec<f64> = (0..n)
                .map(|i| {
                    kv.iter()
                        .zip(weights)
                        .filter(|(_, w)| **w > 0.0)
                        .map(|(kv, w)| w / weight_sum * kv[i])
                        .sum()
                })
                .collect();
            for (u, kv) in u.iter_mut().zip(&kv) {
                for i in 0..n {
                    u[i] = ln_a[i] - kv[i];
                }
            }
            let next: Vec<f64> = ln_a.iter().map(|x| x.exp()).collect();
            error = next.iter().zip(&bary).map(|(a, b)| (a - b).abs()).sum();
            bary = next;
            let sum: f64 = bary.iter().sum();
            if error <= 1e-9 && (sum - 1.0).abs() <= 1e-6 {
                return Ok(bary.iter().map(|x| x / sum).collect());
            }
        }
        Err(OtError::NotConverged {
            iterations: max_iterations,
            error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinkhorn_identity_cost() {
        let cost = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let mu = vec![0.5, 0.5];
        let nu = vec![0.5, 0.5];
        let solver = SinkhornSolver::new(0.1);
        let plan = solver.solve(&cost, &mu, &nu).unwrap();
        // With identical distributions and symmetric cost, plan should be approximately diagonal
        assert!(plan[0][0] > 0.1);
        assert!(plan[1][1] > 0.1);
    }

    #[test]
    fn test_sinkhorn_preserves_marginals() {
        let cost = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let mu = vec![0.3, 0.7];
        let nu = vec![0.6, 0.4];
        let solver = SinkhornSolver::new(0.1);
        let plan = solver.solve(&cost, &mu, &nu).unwrap();
        // Row sums should approximate mu
        let row0: f64 = plan[0].iter().sum();
        let row1: f64 = plan[1].iter().sum();
        assert!((row0 - 0.3).abs() < 0.1);
        assert!((row1 - 0.7).abs() < 0.1);
    }

    #[test]
    fn test_wasserstein_1_same_distribution() {
        let cost = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let mu = vec![0.5, 0.5];
        let w = OptimalTransport::wasserstein_1(&cost, &mu, &mu).unwrap();
        assert!(w < 0.1); // Same distribution → ~0 distance
    }

    #[test]
    fn test_wasserstein_2_nonnegative() {
        let cost = vec![vec![0.0, 2.0], vec![2.0, 0.0]];
        let mu = vec![0.5, 0.5];
        let nu = vec![0.5, 0.5];
        let w = OptimalTransport::wasserstein_2(&cost, &mu, &nu).unwrap();
        assert!(w >= 0.0);
    }

    #[test]
    fn test_transport_cost() {
        let plan = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let cost = vec![vec![0.0, 3.0], vec![3.0, 0.0]];
        let tc = SinkhornSolver::transport_cost(&plan, &cost);
        assert!((tc - 0.0).abs() < 1e-10); // Diagonal plan on diagonal cost = 0
    }
}
