//! A GPU-driven renderer for [game-toolkit](https://github.com/sunsided/game-toolkit),
//! ported from [vulkanizer](https://github.com/milkru/vulkanizer) by milkru.
//!
//! It draws many instances of a few meshes, and the GPU does all the per-object work:
//!
//! - Meshes are split into meshlets and simplified into up to 12 levels of detail on load
//!   ([`Geometry`]).
//! - A compute shader culls each object against the frustum and against a depth pyramid
//!   (two-pass occlusion culling), picks a LOD by distance and compacts the survivors into
//!   an indirect-count draw.
//! - With mesh-shader support, task shaders also cull each meshlet by normal cone and
//!   frustum ([`Settings::mesh_shading`]).
//!
//! Native only: indirect-count draws are not in WebGPU.
//!
//! ```ignore
//! use game_toolkit::prelude::*;
//!
//! // In AppConfig:
//! //     msaa_samples: 1,
//! //     required_features: game_toolkit_vulkanizer::REQUIRED_FEATURES,
//! //     device_hook: Some(game_toolkit_vulkanizer::device_hook(true)),
//! use game_toolkit_vulkanizer::{Camera, Geometry, MeshData, Renderer, Settings};
//!
//! let mut geometry = Geometry::default();
//! geometry.add_mesh(&MeshData::torus_knot(2, 3))?;
//! let draws = game_toolkit_vulkanizer::scatter(&mut ctx.rng, 1, 10_000, 100.0);
//! let mut renderer = Renderer::new(ctx.gfx.device(), &geometry, &draws)?;
//!
//! // In `Game::render`:
//! frame.custom(&mut ctx.gfx, |pass| renderer.render(pass, &camera, &camera, &Settings::default()));
//! ```

mod camera;
mod geometry;
pub mod gpu;
mod renderer;

pub use camera::{Camera, frustum_planes};
pub use geometry::{Geometry, GeometryError, MeshData};
pub use renderer::{Renderer, RendererError};

use game_toolkit::prelude::{Rng, wgpu};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

/// Device features that [`Renderer`] needs: draw counts from a buffer, and the draw index
/// in `first_instance`.
pub const REQUIRED_FEATURES: wgpu::Features =
    wgpu::Features::MULTI_DRAW_INDIRECT_COUNT.union(wgpu::Features::INDIRECT_FIRST_INSTANCE);

/// Device features of the mesh-shader path, on top of [`REQUIRED_FEATURES`].
pub const MESH_SHADER_FEATURES: wgpu::Features =
    wgpu::Features::EXPERIMENTAL_MESH_SHADER.union(wgpu::Features::SHADER_DRAW_INDEX);

/// What the renderer culls and how it picks levels of detail.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent switches, like the original's Settings window"
)]
pub struct Settings {
    /// Cull whole meshes against the view frustum.
    pub mesh_frustum_culling: bool,
    /// Cull whole meshes against the depth pyramid (two-pass occlusion culling).
    pub mesh_occlusion_culling: bool,
    /// Cull meshlets that face away from the camera. Mesh-shader path only.
    pub meshlet_cone_culling: bool,
    /// Cull meshlets against the view frustum. Mesh-shader path only.
    pub meshlet_frustum_culling: bool,
    /// Draw with task and mesh shaders when the device supports them, else with the vertex
    /// pipeline.
    pub mesh_shading: bool,
    /// Use this LOD for every mesh (clamped to the mesh's coarsest), or `None` to select
    /// it by distance.
    pub forced_lod: Option<u32>,
    /// Distance in world units where LOD 1 starts.
    pub lod_base: f32,
    /// Distance factor between two LOD transitions; larger than 1.
    pub lod_step: f32,
}

impl Default for Settings {
    /// Everything on, LODs by distance with the original's constants.
    fn default() -> Self {
        Self {
            mesh_frustum_culling: true,
            mesh_occlusion_culling: true,
            meshlet_cone_culling: true,
            meshlet_frustum_culling: true,
            mesh_shading: true,
            forced_lod: None,
            lod_base: 4.0,
            lod_step: 1.25,
        }
    }
}

impl Settings {
    /// The culling switches as [`gpu::flags`] bits.
    fn flags(&self) -> u32 {
        [
            (self.mesh_frustum_culling, gpu::flags::MESH_FRUSTUM),
            (self.mesh_occlusion_culling, gpu::flags::MESH_OCCLUSION),
            (self.meshlet_cone_culling, gpu::flags::MESHLET_CONE),
            (self.meshlet_frustum_culling, gpu::flags::MESHLET_FRUSTUM),
        ]
        .into_iter()
        .filter(|&(on, _)| on)
        .fold(0, |bits, (_, bit)| bits | bit)
    }
}

/// Counts from the GPU, a few frames old.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Number of objects in the scene.
    pub draws: u32,
    /// Objects drawn in the first pass (visible in the last frame).
    pub prepass_draws: u32,
    /// Objects drawn in the second pass (newly visible).
    pub main_draws: u32,
}

/// The type of `AppConfig::device_hook`: edits the device request before game-toolkit
/// sends it.
pub type DeviceHook = Arc<dyn Fn(&wgpu::Adapter, &mut wgpu::DeviceDescriptor<'_>) + Send + Sync>;

/// Storage buffers that one shader stage of the renderer binds at most (the cull shader).
pub const STORAGE_BUFFERS_PER_STAGE: u32 = 8;

/// A device hook for `AppConfig::device_hook` that sets up the device for [`Renderer`].
///
/// It raises `max_storage_buffers_per_shader_stage` to 8 (game-toolkit asks for the
/// downlevel default of 4).
///
/// With `mesh_shaders` true, and only on adapters that support them, it also turns on the
/// mesh-shader path: [`MESH_SHADER_FEATURES`], the adapter's mesh-shader limits and wgpu's
/// unsafe opt-in for experimental features. wgpu warns that experimental features can have
/// bugs. Elsewhere the renderer uses the vertex pipeline.
#[must_use]
pub fn device_hook(mesh_shaders: bool) -> DeviceHook {
    Arc::new(move |adapter, desc| {
        let limits = &mut desc.required_limits;
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .max(STORAGE_BUFFERS_PER_STAGE);
        if !mesh_shaders || !adapter.features().contains(MESH_SHADER_FEATURES) {
            return;
        }

        desc.required_features |= MESH_SHADER_FEATURES;
        desc.required_limits = with_mesh_shader_limits(&desc.required_limits, &adapter.limits());
        desc.experimental_features = experimental_features();
    })
}

/// wgpu's token for experimental features.
#[expect(
    unsafe_code,
    reason = "wgpu marks the opt-in unsafe because experimental features can have bugs; \
              the caller opts in with device_hook(true)"
)]
fn experimental_features() -> wgpu::ExperimentalFeatures {
    // SAFETY: The caller of `ExperimentalFeatures::enabled` accepts that wgpu's
    // experimental features can have bugs. We use only the mesh-shader feature, and only
    // when the caller passes `true` to `device_hook`.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

/// `limits` with the mesh-shader limits of `adapter` (they are zero by default).
fn with_mesh_shader_limits(limits: &wgpu::Limits, adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_task_workgroup_total_count: adapter.max_task_workgroup_total_count,
        max_task_workgroups_per_dimension: adapter.max_task_workgroups_per_dimension,
        max_mesh_workgroup_total_count: adapter.max_mesh_workgroup_total_count,
        max_mesh_workgroups_per_dimension: adapter.max_mesh_workgroups_per_dimension,
        max_task_invocations_per_workgroup: adapter.max_task_invocations_per_workgroup,
        max_task_invocations_per_dimension: adapter.max_task_invocations_per_dimension,
        max_mesh_invocations_per_workgroup: adapter.max_mesh_invocations_per_workgroup,
        max_mesh_invocations_per_dimension: adapter.max_mesh_invocations_per_dimension,
        max_task_payload_size: adapter.max_task_payload_size,
        max_mesh_output_vertices: adapter.max_mesh_output_vertices,
        max_mesh_output_primitives: adapter.max_mesh_output_primitives,
        max_mesh_output_layers: adapter.max_mesh_output_layers,
        ..limits.clone()
    }
}

/// `count` draws spread over `mesh_count` meshes in turn, each at a random place in a cube
/// of `cube_size` units around the origin with a random rotation around +Y (the original's
/// test scene).
///
/// # Panics
///
/// Panics if `mesh_count` is 0.
#[must_use]
pub fn scatter(rng: &mut Rng, mesh_count: u32, count: u32, cube_size: f32) -> Vec<gpu::Draw> {
    assert!(mesh_count > 0, "scatter needs at least one mesh");
    (0..count)
        .map(|i| {
            let position = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()) - 0.5;
            let rotation = Quat::from_rotation_y(std::f32::consts::TAU * rng.next_f32());
            let model = Mat4::from_rotation_translation(rotation, position * cube_size);
            gpu::Draw {
                model: model.to_cols_array_2d(),
                mesh_index: i % mesh_count,
                padding: [0; 3],
            }
        })
        .collect()
}
