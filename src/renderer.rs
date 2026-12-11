//! The GPU-driven renderer: buffers, bind groups and the per-frame command recording.
//!
//! Each frame runs two passes, like the original:
//!
//! ```mermaid
//! flowchart TD
//!     A[cull: draws visible last frame] --> B[draw into the frame's colour + depth]
//!     B --> C[build depth pyramid]
//!     C --> D[cull: everything vs. pyramid, store visibility]
//!     D --> E[draw newly visible on top]
//! ```

mod pipelines;
mod targets;

use crate::camera::{Camera, frustum_planes};
use crate::geometry::Geometry;
use crate::gpu::{self, FrameData, flags};
use crate::{Settings, Stats};
use bytemuck::Pod;
use game_toolkit::prelude::wgpu::util::DeviceExt;
use game_toolkit::prelude::{CustomPass, ReadbackRing, wgpu};
use pipelines::{ComputePipelines, GeometryPipelines};
use targets::Targets;

/// Threads per workgroup of the cull shader.
const CULL_GROUP_SIZE: u32 = 64;

/// Threads per axis of a workgroup of the HZB kernels.
const HZB_GROUP_SIZE: u32 = 8;

/// Size in bytes of one `DrawIndexedIndirectArgs`.
const INDEXED_COMMAND_SIZE: u64 = 20;

/// Size in bytes of one `DispatchIndirectArgs`.
const TASK_COMMAND_SIZE: u64 = 12;

/// Errors from [`Renderer::new`].
#[derive(Debug)]
pub enum RendererError {
    /// The geometry has no meshes or there are no draws.
    Empty,
    /// A draw refers to a mesh that the geometry does not have.
    UnknownMesh(u32),
    /// The device lacks a feature that the renderer needs.
    MissingFeatures(wgpu::Features),
    /// The device allows fewer storage buffers per shader stage than
    /// [`crate::STORAGE_BUFFERS_PER_STAGE`]: the adapter has fewer, or
    /// `AppConfig::required_limits` lowers them.
    TooFewStorageBuffers(u32),
    /// There are more draws than fit into a `u32`.
    TooManyDraws,
}

impl std::fmt::Display for RendererError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "there is nothing to draw"),
            Self::UnknownMesh(i) => write!(f, "a draw refers to mesh {i}, which does not exist"),
            Self::MissingFeatures(missing) => write!(f, "the device lacks {missing:?}"),
            Self::TooFewStorageBuffers(n) => write!(
                f,
                "the device allows {n} storage buffers per shader stage, the renderer needs {}",
                crate::STORAGE_BUFFERS_PER_STAGE
            ),
            Self::TooManyDraws => write!(f, "there are more draws than fit into a u32"),
        }
    }
}

impl std::error::Error for RendererError {}

/// The two passes of a frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Draws what was visible in the last frame.
    Prepass,
    /// Draws what the depth pyramid shows to be newly visible.
    Main,
}

impl Pass {
    /// Index into the per-pass resource pairs.
    fn index(self) -> usize {
        match self {
            Self::Prepass => 0,
            Self::Main => 1,
        }
    }
}

/// Buffers that the geometry and the draw list fill once.
struct SceneBuffers {
    /// [`gpu::Mesh`] per mesh.
    meshes: wgpu::Buffer,
    /// [`gpu::Draw`] per draw.
    draws: wgpu::Buffer,
    /// Quantized [`gpu::Vertex`] data.
    vertices: wgpu::Buffer,
    /// The index buffer of all LODs.
    indices: wgpu::Buffer,
    /// [`gpu::Meshlet`] per meshlet.
    meshlets: wgpu::Buffer,
    /// Meshlet-local to mesh-local vertex indices.
    meshlet_vertices: wgpu::Buffer,
    /// Packed meshlet triangles.
    meshlet_triangles: wgpu::Buffer,
}

/// Buffers that the cull shader writes every frame.
struct CullBuffers {
    /// Indexed-indirect arguments, one per kept draw.
    indexed_commands: wgpu::Buffer,
    /// Task dispatch arguments, one per kept draw.
    task_commands: wgpu::Buffer,
    /// [`gpu::DrawInfo`] per kept draw.
    draw_infos: wgpu::Buffer,
    /// Number of kept draws: one atomic `u32`.
    count: wgpu::Buffer,
    /// Per draw, 1 if it was visible at the end of the last frame.
    visibility: wgpu::Buffer,
    /// The count after each pass, copied for the read-back.
    stats: wgpu::Buffer,
}

/// The size-dependent resources and the bind groups that use them.
struct SizedState {
    /// Depth buffer and pyramid.
    targets: Targets,
    /// Cull bind group per pass.
    cull: [wgpu::BindGroup; 2],
    /// Bind groups of the pyramid kernels per mip: output, and input from the mip before.
    /// Mip 0 has no input group: it reads the frame's depth buffer, whose view game-toolkit
    /// may recreate, so [`Renderer::record_hzb`] binds it every frame.
    hzb: Vec<(wgpu::BindGroup, Option<wgpu::BindGroup>)>,
}

/// A GPU-driven renderer for many instances of a few meshes.
///
/// Draw it inside a game-toolkit custom pass with [`Self::render`]. The device needs
/// [`crate::REQUIRED_FEATURES`] and [`crate::STORAGE_BUFFERS_PER_STAGE`] storage buffers per
/// shader stage. The mesh-shader path also needs [`crate::MESH_SHADER_FEATURES`] and
/// [`crate::experimental_features`].
pub struct Renderer {
    /// Number of draws.
    draw_count: u32,
    /// Whether the device can run the mesh-shader pipeline.
    mesh_shading_supported: bool,
    /// Compute pipelines.
    compute: ComputePipelines,
    /// Geometry pipelines for the last target format; made on first use.
    geometry: Option<GeometryPipelines>,
    /// Per-pass uniform buffers.
    frame: [wgpu::Buffer; 2],
    /// Static scene data.
    scene: SceneBuffers,
    /// Per-frame cull output.
    cull: CullBuffers,
    /// Bind groups of the vertex pipeline, per pass.
    raster_groups: Option<[wgpu::BindGroup; 2]>,
    /// Bind groups of the mesh pipeline, per pass.
    mesh_groups: Option<[wgpu::BindGroup; 2]>,
    /// Size-dependent state; made on first use and on resize.
    sized: Option<SizedState>,
    /// Read-back of the draw counts.
    readback: ReadbackRing<u32>,
    /// The newest statistics.
    stats: Stats,
}

impl Renderer {
    /// Uploads `geometry` and `draws` and compiles the compute shaders.
    ///
    /// # Errors
    ///
    /// [`RendererError::Empty`] without meshes or draws, [`RendererError::UnknownMesh`]
    /// for a draw with a bad mesh index, [`RendererError::TooManyDraws`] past `u32::MAX`
    /// draws, [`RendererError::MissingFeatures`] when the device lacks
    /// [`crate::REQUIRED_FEATURES`], and [`RendererError::TooFewStorageBuffers`] when the
    /// device allows fewer than [`crate::STORAGE_BUFFERS_PER_STAGE`].
    pub fn new(
        device: &wgpu::Device,
        geometry: &Geometry,
        draws: &[gpu::Draw],
    ) -> Result<Self, RendererError> {
        let missing = crate::REQUIRED_FEATURES - device.features();
        if !missing.is_empty() {
            return Err(RendererError::MissingFeatures(missing));
        }

        let storage_buffers = device.limits().max_storage_buffers_per_shader_stage;
        if storage_buffers < crate::STORAGE_BUFFERS_PER_STAGE {
            return Err(RendererError::TooFewStorageBuffers(storage_buffers));
        }

        if geometry.meshes.is_empty() || draws.is_empty() {
            return Err(RendererError::Empty);
        }

        if let Some(bad) = draws
            .iter()
            .find(|d| d.mesh_index as usize >= geometry.meshes.len())
        {
            return Err(RendererError::UnknownMesh(bad.mesh_index));
        }

        let draw_count = u32::try_from(draws.len()).map_err(|_| RendererError::TooManyDraws)?;
        let mesh_shading_supported = device.features().contains(crate::MESH_SHADER_FEATURES);

        Ok(Self {
            draw_count,
            mesh_shading_supported,
            compute: ComputePipelines::new(device),
            geometry: None,
            frame: [0, 1].map(|_| uniform_buffer(device)),
            scene: scene_buffers(device, geometry, draws),
            cull: cull_buffers(device, u64::from(draw_count)),
            raster_groups: None,
            mesh_groups: None,
            sized: None,
            readback: ReadbackRing::new(device, "vulkanizer.stats", 2, 3),
            stats: Stats {
                draws: draw_count,
                ..Stats::default()
            },
        })
    }

    /// Whether the device can run the mesh-shader pipeline ([`Settings::mesh_shading`]).
    #[must_use]
    pub fn mesh_shading_supported(&self) -> bool {
        self.mesh_shading_supported
    }

    /// The newest statistics. The draw counts arrive a few frames late.
    #[must_use]
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Records a frame into `pass`: culls and draws everything over what the frame holds.
    ///
    /// It draws into game-toolkit's colour and depth buffers, so it occludes toolkit meshes
    /// drawn earlier in the frame and they occlude it, and the depth pyramid holds both.
    /// That needs a toolkit `Camera3D` that matches `camera`: the same view, field of view
    /// and near plane, and `far: f32::INFINITY`. The background is the frame's clear colour.
    ///
    /// `camera` is the view that is drawn. `cull_camera` is the view for culling and LOD
    /// selection: pass `camera` again, or a frozen copy to look at the culling from outside.
    ///
    /// # Panics
    ///
    /// Panics unless the frame has a single-sampled, reversed-Z depth buffer of
    /// [`crate::DEPTH_FORMAT`]: set `AppConfig::msaa_samples` to 1,
    /// `AppConfig::depth_format` to `Some(DEPTH_FORMAT)` and `AppConfig::reversed_z`.
    pub fn render(
        &mut self,
        pass: &mut CustomPass<'_>,
        camera: &Camera,
        cull_camera: &Camera,
        settings: &Settings,
    ) {
        assert_eq!(
            pass.multisample().count,
            1,
            "the renderer needs AppConfig::msaa_samples = 1"
        );
        let depth = pass
            .depth_view
            .expect("the renderer needs AppConfig::depth_format = Some(DEPTH_FORMAT)");
        assert_eq!(
            depth.texture().format(),
            crate::DEPTH_FORMAT,
            "the renderer needs AppConfig::depth_format = Some(DEPTH_FORMAT)"
        );
        assert!(
            pass.reversed_z(),
            "the renderer needs AppConfig::reversed_z = true"
        );
        self.take_stats(pass.device);
        self.prepare(pass.device, pass.format(), pass.size());
        let mesh_shading = settings.mesh_shading && self.mesh_shading_supported;
        self.write_frame_data(pass.queue, pass.size(), camera, cull_camera, settings);
        let target = pass.view;

        for kind in [Pass::Prepass, Pass::Main] {
            self.record_cull(pass.encoder, kind);
            self.record_geometry(pass.encoder, target, depth, kind, mesh_shading);
            if kind == Pass::Prepass {
                self.record_hzb(pass.device, pass.encoder, depth);
            }
        }

        // Skipped (returns false) while every slot is still in flight; the stats wait.
        let _requested = self.readback.request(pass.encoder, &self.cull.stats, 0..2);
    }

    /// Takes the newest draw counts that arrived.
    fn take_stats(&mut self, device: &wgpu::Device) {
        while let Some(counts) = self.readback.try_take(device) {
            if let [prepass, main] = counts[..] {
                self.stats.prepass_draws = prepass;
                self.stats.main_draws = main;
            }
        }
    }

    /// Makes the pipelines, bind groups and targets that are missing or out of date.
    fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, size: [u32; 2]) {
        if self.geometry.as_ref().is_none_or(|g| g.format != format) {
            let pipelines = GeometryPipelines::new(device, format, self.mesh_shading_supported);
            self.raster_groups = Some(self.raster_bind_groups(device, &pipelines.raster));
            self.mesh_groups = pipelines
                .mesh
                .as_ref()
                .map(|mesh| self.mesh_bind_groups(device, mesh));
            self.geometry = Some(pipelines);
        }

        if self
            .sized
            .as_ref()
            .is_none_or(|s| s.targets.size != size.map(|n| n.max(1)))
        {
            let targets = Targets::new(device, size);
            self.sized = Some(SizedState {
                cull: self.cull_bind_groups(device, &targets),
                hzb: self.hzb_bind_groups(device, &targets),
                targets,
            });
        }
    }

    /// Writes the uniform data of both passes.
    fn write_frame_data(
        &self,
        queue: &wgpu::Queue,
        size: [u32; 2],
        camera: &Camera,
        cull_camera: &Camera,
        settings: &Settings,
    ) {
        let sized = self.sized.as_ref().expect("prepare made the sized state");
        #[expect(
            clippy::cast_precision_loss,
            reason = "target sizes are far below 2^24, exact in f32"
        )]
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        let projection = camera.projection(aspect);
        let cull_view_projection = cull_camera.projection(aspect) * cull_camera.view();

        let main = FrameData {
            // The pyramid comes from the drawn view, so the occlusion test uses it too.
            view: camera.view().to_cols_array_2d(),
            projection: projection.to_cols_array_2d(),
            frustum_planes: frustum_planes(cull_view_projection).map(|p| p.to_array()),
            cull_camera_position: cull_camera.position.extend(1.0).to_array(),
            camera_position: camera.position.extend(1.0).to_array(),
            draw_count: self.draw_count,
            lod_base: settings.lod_base,
            lod_step: settings.lod_step,
            forced_lod: settings
                .forced_lod
                .map_or(-1, |lod| i32::try_from(lod).unwrap_or(i32::MAX)),
            hzb_size: sized.targets.hzb_size,
            hzb_mips: sized.targets.hzb_mip_count(),
            flags: settings.flags(),
        };
        let prepass = FrameData {
            flags: main.flags | flags::PREPASS,
            ..main
        };

        for (buffer, data) in self.frame.iter().zip([prepass, main]) {
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&data));
        }
    }
}

/// Bind group construction.
impl Renderer {
    /// Cull bind groups, one per pass.
    fn cull_bind_groups(&self, device: &wgpu::Device, targets: &Targets) -> [wgpu::BindGroup; 2] {
        let layout = self.compute.cull.get_bind_group_layout(0);
        self.frame.each_ref().map(|frame| {
            bind_group(
                device,
                &layout,
                &[
                    frame.as_entire_binding(),
                    self.scene.meshes.as_entire_binding(),
                    self.scene.draws.as_entire_binding(),
                    self.cull.indexed_commands.as_entire_binding(),
                    self.cull.task_commands.as_entire_binding(),
                    self.cull.draw_infos.as_entire_binding(),
                    self.cull.count.as_entire_binding(),
                    self.cull.visibility.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&targets.hzb),
                ],
            )
        })
    }

    /// Pyramid bind groups per mip: group 0 is the output mip, group 1 the input (the mip
    /// before; none for mip 0, see [`SizedState::hzb`]).
    fn hzb_bind_groups(
        &self,
        device: &wgpu::Device,
        targets: &Targets,
    ) -> Vec<(wgpu::BindGroup, Option<wgpu::BindGroup>)> {
        targets
            .hzb_mips
            .iter()
            .enumerate()
            .map(|(mip, output)| {
                let previous = mip
                    .checked_sub(1)
                    .map(|previous| &targets.hzb_mips[previous]);
                let pipeline = self.hzb_pipeline(previous.is_none());
                let output_group = bind_group(
                    device,
                    &pipeline.get_bind_group_layout(0),
                    &[wgpu::BindingResource::TextureView(output)],
                );
                let input_group = previous.map(|input| hzb_input_group(device, pipeline, 1, input));
                (output_group, input_group)
            })
            .collect()
    }

    /// The pyramid kernel for mip 0 (from the depth buffer) or for a later mip.
    fn hzb_pipeline(&self, from_depth: bool) -> &wgpu::ComputePipeline {
        if from_depth {
            &self.compute.hzb_from_depth
        } else {
            &self.compute.hzb_downsample
        }
    }

    /// Vertex pipeline bind groups, one per pass.
    fn raster_bind_groups(
        &self,
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
    ) -> [wgpu::BindGroup; 2] {
        let layout = pipeline.get_bind_group_layout(0);
        self.frame.each_ref().map(|frame| {
            bind_group(
                device,
                &layout,
                &[
                    frame.as_entire_binding(),
                    self.scene.vertices.as_entire_binding(),
                    self.scene.draws.as_entire_binding(),
                ],
            )
        })
    }

    /// Mesh pipeline bind groups, one per pass.
    fn mesh_bind_groups(
        &self,
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
    ) -> [wgpu::BindGroup; 2] {
        let layout = pipeline.get_bind_group_layout(0);
        self.frame.each_ref().map(|frame| {
            bind_group(
                device,
                &layout,
                &[
                    frame.as_entire_binding(),
                    self.scene.draws.as_entire_binding(),
                    self.scene.meshes.as_entire_binding(),
                    self.scene.meshlets.as_entire_binding(),
                    self.cull.draw_infos.as_entire_binding(),
                    self.scene.meshlet_vertices.as_entire_binding(),
                    self.scene.meshlet_triangles.as_entire_binding(),
                    self.scene.vertices.as_entire_binding(),
                ],
            )
        })
    }
}

/// Command recording.
impl Renderer {
    /// Resets the command count and runs the cull shader for `kind`. Copies the count for
    /// the statistics.
    fn record_cull(&self, encoder: &mut wgpu::CommandEncoder, kind: Pass) {
        let sized = self.sized.as_ref().expect("prepare made the sized state");
        encoder.clear_buffer(&self.cull.count, 0, None);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(match kind {
                    Pass::Prepass => "vulkanizer.cull.prepass",
                    Pass::Main => "vulkanizer.cull.main",
                }),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute.cull);
            cpass.set_bind_group(0, &sized.cull[kind.index()], &[]);
            cpass.dispatch_workgroups(self.draw_count.div_ceil(CULL_GROUP_SIZE), 1, 1);
        }

        let offset = 4 * kind.index() as u64;
        encoder.copy_buffer_to_buffer(&self.cull.count, 0, &self.cull.stats, offset, Some(4));
    }

    /// Draws the commands that the cull pass for `kind` wrote over the frame's colour and
    /// depth, which game-toolkit cleared.
    fn record_geometry(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        kind: Pass,
        mesh_shading: bool,
    ) {
        let geometry = self.geometry.as_ref().expect("prepare made the pipelines");

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vulkanizer.geometry"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let max_count = self.draw_count;
        match (&geometry.mesh, &self.mesh_groups) {
            (Some(pipeline), Some(groups)) if mesh_shading => {
                rpass.set_pipeline(pipeline);
                rpass.set_bind_group(0, &groups[kind.index()], &[]);
                rpass.multi_draw_mesh_tasks_indirect_count(
                    &self.cull.task_commands,
                    0,
                    &self.cull.count,
                    0,
                    max_count,
                );
            }
            _ => {
                let groups = self
                    .raster_groups
                    .as_ref()
                    .expect("prepare made the bind groups");
                rpass.set_pipeline(&geometry.raster);
                rpass.set_bind_group(0, &groups[kind.index()], &[]);
                rpass.set_index_buffer(self.scene.indices.slice(..), wgpu::IndexFormat::Uint32);
                rpass.multi_draw_indexed_indirect_count(
                    &self.cull.indexed_commands,
                    0,
                    &self.cull.count,
                    0,
                    max_count,
                );
            }
        }
    }

    /// Builds the depth pyramid from `depth`, one dispatch per mip.
    fn record_hzb(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
    ) {
        let sized = self.sized.as_ref().expect("prepare made the sized state");
        let depth_group = hzb_input_group(device, &self.compute.hzb_from_depth, 0, depth);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("vulkanizer.hzb"),
            timestamp_writes: None,
        });

        let [width, height] = sized.targets.hzb_size;
        for (mip, (output, input)) in (0u32..).zip(&sized.hzb) {
            let pipeline = self.hzb_pipeline(mip == 0);
            let input = input.as_ref().unwrap_or(&depth_group);
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, output, &[]);
            cpass.set_bind_group(1, input, &[]);
            cpass.dispatch_workgroups(w.div_ceil(HZB_GROUP_SIZE), h.div_ceil(HZB_GROUP_SIZE), 1);
        }
    }
}

/// The input group (group 1) of a pyramid kernel: `view` at `binding`.
fn hzb_input_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    binding: u32,
    view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vulkanizer.hzb.input"),
        layout: &pipeline.get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        }],
    })
}

/// A bind group whose entries are `resources` at bindings 0, 1, 2, ...
fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (0u32..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding,
            resource: resource.clone(),
        })
        .collect();

    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vulkanizer"),
        layout,
        entries: &entries,
    })
}

/// A uniform buffer for one [`FrameData`].
fn uniform_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vulkanizer.frame"),
        size: size_of::<FrameData>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A buffer with `contents` and `usage`.
fn init_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    contents: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage,
    })
}

/// An uninitialized (zeroed) buffer of `size` bytes.
fn empty_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Uploads the geometry and the draw list.
fn scene_buffers(device: &wgpu::Device, geometry: &Geometry, draws: &[gpu::Draw]) -> SceneBuffers {
    let storage = wgpu::BufferUsages::STORAGE;
    SceneBuffers {
        meshes: init_buffer(device, "vulkanizer.meshes", &geometry.meshes, storage),
        draws: init_buffer(device, "vulkanizer.draws", draws, storage),
        vertices: init_buffer(device, "vulkanizer.vertices", &geometry.vertices, storage),
        indices: init_buffer(
            device,
            "vulkanizer.indices",
            &geometry.indices,
            wgpu::BufferUsages::INDEX,
        ),
        meshlets: init_buffer(device, "vulkanizer.meshlets", &geometry.meshlets, storage),
        meshlet_vertices: init_buffer(
            device,
            "vulkanizer.meshlet_vertices",
            &geometry.meshlet_vertices,
            storage,
        ),
        meshlet_triangles: init_buffer(
            device,
            "vulkanizer.meshlet_triangles",
            &geometry.meshlet_triangles,
            storage,
        ),
    }
}

/// Makes the cull output buffers for `draw_count` draws.
fn cull_buffers(device: &wgpu::Device, draw_count: u64) -> CullBuffers {
    let commands = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT;
    CullBuffers {
        indexed_commands: empty_buffer(
            device,
            "vulkanizer.indexed_commands",
            draw_count * INDEXED_COMMAND_SIZE,
            commands,
        ),
        task_commands: empty_buffer(
            device,
            "vulkanizer.task_commands",
            draw_count * TASK_COMMAND_SIZE,
            commands,
        ),
        draw_infos: empty_buffer(
            device,
            "vulkanizer.draw_infos",
            draw_count * size_of::<gpu::DrawInfo>() as u64,
            wgpu::BufferUsages::STORAGE,
        ),
        count: empty_buffer(
            device,
            "vulkanizer.count",
            4,
            commands | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        ),
        visibility: empty_buffer(
            device,
            "vulkanizer.visibility",
            draw_count * 4,
            wgpu::BufferUsages::STORAGE,
        ),
        stats: empty_buffer(
            device,
            "vulkanizer.stats",
            8,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        ),
    }
}
