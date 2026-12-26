//! Optimal transport between weighted point sets: exact Wasserstein distances,
//! log-domain Sinkhorn, entropic barycenters and simple gradient flows.

mod agents;
mod gradient_flow;
mod transport;

pub use agents::AgentDistribution;
pub use gradient_flow::JKOScheme;
pub use transport::{OptimalTransport, OtError, SinkhornSolver, MAX_ENTRIES, MAX_EXACT};
