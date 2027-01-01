//! Gradient flows of a potential energy, moving each agent's point.

use crate::agents::AgentDistribution;
use crate::transport::OtError;

/// The most numbers (steps x points x coordinates) a trajectory may hold.
const MAX_TRAJECTORY: usize = 1 << 22;

/// Time stepping for agents in a potential.
pub struct JKOScheme {
    pub dt: f64,
    pub n_steps: usize,
}

impl JKOScheme {
    pub fn new(dt: f64, n_steps: usize) -> Self {
        Self { dt, n_steps }
    }

    fn check(&self, initial: &AgentDistribution) -> Result<(), OtError> {
        initial.validate()?;
        if !(self.dt.is_finite() && self.dt > 0.0) {
            return Err(OtError::Invalid("dt must be positive"));
        }
        let size = self
            .n_steps
            .saturating_add(1)
            .saturating_mul(initial.len())
            .saturating_mul(initial.dimension() + 1);
        if size > MAX_TRAJECTORY {
            return Err(OtError::TooLarge);
        }
        Ok(())
    }

    /// JKO steps for the potential |x|^2 / 2: each step is exactly
    /// `x / (1 + dt)`, and the weights do not change.
    pub fn flow_to_origin(
        &self,
        initial: &AgentDistribution,
    ) -> Result<Vec<AgentDistribution>, OtError> {
        self.check(initial)?;
        let mut trajectory = vec![initial.clone()];
        let mut current = initial.clone();
        for _ in 0..self.n_steps {
            for x in current.positions.iter_mut().flatten() {
                *x /= 1.0 + self.dt;
            }
            trajectory.push(current.clone());
        }
        Ok(trajectory)
    }

    /// Explicit Euler steps `x - dt * grad_v(x)` for your potential. A step
    /// that is too large for the potential diverges; an overflow is an error.
    pub fn flow_with_potential<F>(
        &self,
        initial: &AgentDistribution,
        grad_v: F,
    ) -> Result<Vec<AgentDistribution>, OtError>
    where
        F: Fn(&[f64]) -> Vec<f64>,
    {
        self.check(initial)?;
        let mut trajectory = vec![initial.clone()];
        let mut current = initial.clone();
        for _ in 0..self.n_steps {
            for p in current.positions.iter_mut() {
                let g = grad_v(p);
                if g.len() != p.len() {
                    return Err(OtError::Invalid("gradient has the wrong dimension"));
                }
                for (x, gv) in p.iter_mut().zip(&g) {
                    *x -= self.dt * gv;
                    if !x.is_finite() {
                        return Err(OtError::Invalid("the flow left the finite numbers"));
                    }
                }
            }
            trajectory.push(current.clone());
        }
        Ok(trajectory)
    }

    /// Wasserstein-2 distance between consecutive steps.
    pub fn wasserstein_trajectory(
        &self,
        trajectory: &[AgentDistribution],
    ) -> Result<Vec<f64>, OtError> {
        trajectory
            .windows(2)
            .map(|w| w[0].wasserstein_distance(&w[1]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jko_converges_to_origin() {
        let initial = AgentDistribution::uniform(vec![vec![2.0], vec![-2.0]]);
        let jko = JKOScheme::new(0.1, 50);
        let traj = jko.flow_to_origin(&initial).unwrap();
        let final_pos = &traj.last().unwrap().positions;
        // Should be close to origin
        assert!(final_pos[0][0].abs() < 1.0);
        assert!(final_pos[1][0].abs() < 1.0);
    }

    #[test]
    fn test_jko_trajectory_length() {
        let initial = AgentDistribution::uniform(vec![vec![1.0], vec![-1.0]]);
        let jko = JKOScheme::new(0.1, 5);
        let traj = jko.flow_to_origin(&initial).unwrap();
        assert_eq!(traj.len(), 6); // initial + 5 steps
    }

    #[test]
    fn test_jko_custom_potential() {
        let initial = AgentDistribution::uniform(vec![vec![1.0], vec![-1.0]]);
        let jko = JKOScheme::new(0.1, 10);
        let grad_v = |x: &[f64]| x.to_vec(); // V(x) = 0.5*|x|² → ∇V = x
        let traj = jko.flow_with_potential(&initial, grad_v).unwrap();
        assert_eq!(traj.len(), 11);
        // Should move toward origin
        let final_pos = &traj.last().unwrap().positions;
        assert!(final_pos[0][0].abs() < 0.5);
    }

    #[test]
    fn test_jko_preserves_total_mass() {
        let initial = AgentDistribution::uniform(vec![vec![1.0], vec![2.0], vec![3.0]]);
        let jko = JKOScheme::new(0.1, 10);
        let traj = jko.flow_to_origin(&initial).unwrap();
        let final_dist = traj.last().unwrap();
        let total: f64 = final_dist.weights.iter().sum();
        assert!((total - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_wasserstein_trajectory() {
        let initial = AgentDistribution::uniform(vec![vec![1.0], vec![-1.0]]);
        let jko = JKOScheme::new(0.1, 3);
        let traj = jko.flow_to_origin(&initial).unwrap();
        let w_traj = jko.wasserstein_trajectory(&traj).unwrap();
        assert_eq!(w_traj.len(), 3);
    }
}
