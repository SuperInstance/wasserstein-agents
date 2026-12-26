//! Agent distributions: weighted points in a common space.

use crate::transport::{OptimalTransport, OtError, MAX_ENTRIES};

/// A distribution of agents over points. Weights need not sum to 1.
#[derive(Debug, Clone)]
pub struct AgentDistribution {
    pub positions: Vec<Vec<f64>>,
    pub weights: Vec<f64>,
}

impl AgentDistribution {
    /// Equal weights that sum to 1.
    pub fn uniform(positions: Vec<Vec<f64>>) -> Self {
        let n = positions.len();
        let weights = vec![1.0 / n.max(1) as f64; n];
        Self { positions, weights }
    }

    /// Given weights. They are checked when a result is computed.
    pub fn weighted(positions: Vec<Vec<f64>>, weights: Vec<f64>) -> Self {
        Self { positions, weights }
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn dimension(&self) -> usize {
        self.positions.first().map(|p| p.len()).unwrap_or(0)
    }

    /// Check the points and weights and return the total weight.
    pub fn validate(&self) -> Result<f64, OtError> {
        let d = self.dimension();
        if self.weights.len() != self.len() {
            return Err(OtError::Invalid("one weight for each position"));
        }
        if self
            .positions
            .iter()
            .any(|p| p.len() != d || !p.iter().all(|x| x.is_finite()))
        {
            return Err(OtError::Invalid(
                "positions must be finite and of one dimension",
            ));
        }
        let sum: f64 = self.weights.iter().sum();
        if !(sum.is_finite() && sum > 0.0 && self.weights.iter().all(|w| *w >= 0.0)) {
            return Err(OtError::Invalid(
                "weights must be finite, non-negative and not all zero",
            ));
        }
        Ok(sum)
    }

    /// Weighted mean.
    pub fn mean(&self) -> Result<Vec<f64>, OtError> {
        let total = self.validate()?;
        Ok((0..self.dimension())
            .map(|k| {
                self.positions
                    .iter()
                    .zip(&self.weights)
                    .map(|(p, w)| p[k] * (w / total))
                    .sum()
            })
            .collect())
    }

    /// Weighted (population) covariance.
    pub fn covariance(&self) -> Result<Vec<Vec<f64>>, OtError> {
        let total = self.validate()?;
        let d = self.dimension();
        let work = d.saturating_mul(d);
        if work > MAX_ENTRIES {
            return Err(OtError::TooLarge);
        }
        let mean = self.mean()?;
        let mut cov = vec![vec![0.0; d]; d];
        for (pos, w) in self.positions.iter().zip(&self.weights) {
            for i in 0..d {
                for j in 0..d {
                    cov[i][j] += (w / total) * (pos[i] - mean[i]) * (pos[j] - mean[j]);
                }
            }
        }
        Ok(cov)
    }

    /// Euclidean distances between this distribution's own points.
    pub fn distance_matrix(&self) -> Result<Vec<Vec<f64>>, OtError> {
        let squared = self.cross_cost_matrix(self)?;
        Ok(squared
            .iter()
            .map(|row| row.iter().map(|x| x.sqrt()).collect())
            .collect())
    }

    /// Exact Wasserstein-2 distance. Both must have the same total weight.
    pub fn wasserstein_distance(&self, other: &AgentDistribution) -> Result<f64, OtError> {
        let cost = self.cross_cost_matrix(other)?;
        OptimalTransport::wasserstein_2(&cost, &self.weights, &other.weights)
    }

    /// Squared Euclidean distances from each point here to each point there.
    pub fn cross_cost_matrix(&self, other: &AgentDistribution) -> Result<Vec<Vec<f64>>, OtError> {
        self.validate()?;
        other.validate()?;
        if self.dimension() != other.dimension() {
            return Err(OtError::Invalid("dimensions differ"));
        }
        if self.len().saturating_mul(other.len()) > MAX_ENTRIES {
            return Err(OtError::TooLarge);
        }
        Ok(self
            .positions
            .iter()
            .map(|p| {
                other
                    .positions
                    .iter()
                    .map(|q| p.iter().zip(q).map(|(a, b)| (a - b).powi(2)).sum())
                    .collect()
            })
            .collect())
    }

    /// An optimal transport plan to `targets` for squared Euclidean cost.
    pub fn optimal_assignment(
        &self,
        targets: &AgentDistribution,
    ) -> Result<Vec<Vec<f64>>, OtError> {
        let cost = self.cross_cost_matrix(targets)?;
        OptimalTransport::plan(&cost, &self.weights, &targets.weights)
    }

    /// Scale every point's offset from the mean by `factor`.
    pub fn spread(&self, factor: f64) -> Result<Self, OtError> {
        let mean = self.mean()?;
        let positions: Vec<Vec<f64>> = self
            .positions
            .iter()
            .map(|p| {
                p.iter()
                    .zip(&mean)
                    .map(|(x, m)| m + (x - m) * factor)
                    .collect()
            })
            .collect();
        let out = Self {
            positions,
            weights: self.weights.clone(),
        };
        out.validate()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform() {
        let dist = AgentDistribution::uniform(vec![vec![0.0], vec![1.0], vec![2.0]]);
        assert_eq!(dist.len(), 3);
        assert!((dist.weights[0] - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_mean() {
        let dist = AgentDistribution::uniform(vec![vec![0.0], vec![2.0]]);
        let m = dist.mean().unwrap();
        assert!((m[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_covariance() {
        let dist = AgentDistribution::uniform(vec![vec![-1.0], vec![1.0]]);
        let cov = dist.covariance().unwrap();
        assert!((cov[0][0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_distance_matrix() {
        let dist = AgentDistribution::uniform(vec![vec![0.0], vec![3.0], vec![6.0]]);
        let dm = dist.distance_matrix().unwrap();
        assert!((dm[0][1] - 3.0).abs() < 1e-10);
        assert!((dm[0][2] - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_spread() {
        let dist = AgentDistribution::uniform(vec![vec![0.0], vec![2.0]]);
        let spread = dist.spread(2.0).unwrap();
        assert!((spread.positions[0][0] - (-1.0)).abs() < 1e-10);
        assert!((spread.positions[1][0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_wasserstein_same_distribution() {
        let dist = AgentDistribution::uniform(vec![vec![0.0], vec![1.0]]);
        let w = dist.wasserstein_distance(&dist).unwrap();
        assert!(w < 0.1);
    }
}
