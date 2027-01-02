//! Reference for tests and benchmarks. Use the very same weights and solver, but exercise
//! the default WorldModel sampling hook, which runs every branch in full.

use folo_core::Tensor;
use folo_nn::Module;
use folo_world::{Result, SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig};

pub struct FullForward<W>(pub W);

impl<W: WorldModel> Module for FullForward<W> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("model", &self.0);
    }
}

impl<W: WorldModel> WorldModel for FullForward<W> {
    fn config(&self) -> &WorldModelConfig {
        self.0.config()
    }

    fn supports_action_history(&self) -> bool {
        self.0.supports_action_history()
    }

    fn memory_shape(&self, batch: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
        self.0.memory_shape(batch, hw)
    }

    fn codec(&self) -> &dyn SpatialCodec {
        self.0.codec()
    }

    fn predict_velocity(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput> {
        self.0.predict_velocity(x, ctx, t, tau, action)
    }

    fn predict_velocity_with_memory(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        self.0.predict_velocity_with_memory(x, ctx, t, tau, action, memory)
    }
}
