//! Shader modules and pipelines. Bind group layouts come from the shaders (automatic
//! layouts), so the WGSL files are the single source of the binding tables.

use super::targets::DEPTH_FORMAT;
use game_toolkit::prelude::wgpu;

/// Declarations that every shader starts with.
const COMMON_WGSL: &str = include_str!("../shaders/common.wgsl");

/// The compute pipelines. They do not depend on the target format.
pub struct ComputePipelines {
    /// Mesh culling and draw compaction.
    pub cull: wgpu::ComputePipeline,
    /// Depth pyramid mip 0 from the depth buffer.
    pub hzb_from_depth: wgpu::ComputePipeline,
    /// Depth pyramid mip n from mip n - 1.
    pub hzb_downsample: wgpu::ComputePipeline,
}

impl ComputePipelines {
    /// Compiles the compute shaders.
    pub fn new(device: &wgpu::Device) -> Self {
        let cull = module(
            device,
            "vulkanizer.cull",
            "",
            include_str!("../shaders/cull.wgsl"),
        );
        let hzb = module(
            device,
            "vulkanizer.hzb",
            "",
            include_str!("../shaders/hzb.wgsl"),
        );

        Self {
            cull: compute(device, &cull, "cull"),
            hzb_from_depth: compute(device, &hzb, "from_depth"),
            hzb_downsample: compute(device, &hzb, "downsample"),
        }
    }
}

/// The geometry pipelines for one colour format.
pub struct GeometryPipelines {
    /// The colour format the pipelines were made for.
    pub format: wgpu::TextureFormat,
    /// Vertex pipeline with programmable vertex fetch.
    pub raster: wgpu::RenderPipeline,
    /// Task and mesh shader pipeline; `None` without mesh-shader support.
    pub mesh: Option<wgpu::RenderPipeline>,
}

impl GeometryPipelines {
    /// Compiles the geometry shaders for `format`, plus the mesh-shader pipeline when
    /// `mesh_shading` is true.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, mesh_shading: bool) -> Self {
        let raster = raster(device, format);
        let mesh = mesh_shading.then(|| mesh(device, format));

        Self {
            format,
            raster,
            mesh,
        }
    }
}

/// Compiles `body` with `header` (for `enable` directives) and the common declarations in
/// front of it.
pub fn module(device: &wgpu::Device, label: &str, header: &str, body: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{header}{COMMON_WGSL}{body}").into()),
    })
}

/// A compute pipeline with an automatic layout.
fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Back-face culling with counter-clockwise front faces, like the original.
fn primitive() -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        cull_mode: Some(wgpu::Face::Back),
        front_face: wgpu::FrontFace::Ccw,
        ..wgpu::PrimitiveState::default()
    }
}

/// Reversed-Z depth test and write: nearer is greater.
fn depth_stencil() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Greater),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// The vertex pipeline.
fn raster(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let module = module(
        device,
        "vulkanizer.geometry",
        "",
        include_str!("../shaders/geometry.wgsl"),
    );
    let targets = color_target(format);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vulkanizer.geometry"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: primitive(),
        depth_stencil: Some(depth_stencil()),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(fragment(&module, &targets)),
        multiview_mask: None,
        cache: None,
    })
}

/// The task and mesh shader pipeline.
fn mesh(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let module = module(
        device,
        "vulkanizer.mesh",
        "enable wgpu_mesh_shader;\nenable draw_index;\n",
        include_str!("../shaders/mesh.wgsl"),
    );
    let targets = color_target(format);
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some("vulkanizer.mesh"),
        layout: None,
        task: Some(wgpu::TaskState {
            module: &module,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &module,
            entry_point: Some("ms_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(fragment(&module, &targets)),
        primitive: primitive(),
        depth_stencil: Some(depth_stencil()),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// The fragment stage: `fs_main` into `targets`.
fn fragment<'a>(
    module: &'a wgpu::ShaderModule,
    targets: &'a [Option<wgpu::ColorTargetState>],
) -> wgpu::FragmentState<'a> {
    wgpu::FragmentState {
        module,
        entry_point: Some("fs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        targets,
    }
}

/// One opaque colour target of `format`.
fn color_target(format: wgpu::TextureFormat) -> [Option<wgpu::ColorTargetState>; 1] {
    [Some(wgpu::ColorTargetState {
        format,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })]
}

#[cfg(test)]
mod tests {
    use super::COMMON_WGSL;

    /// Parses and validates `body` like [`super::module`] would assemble it.
    fn validate(header: &str, body: &str) {
        let source = format!("{header}{COMMON_WGSL}{body}");
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    }

    #[test]
    fn compute_shaders_validate() {
        validate("", include_str!("../shaders/cull.wgsl"));
        validate("", include_str!("../shaders/hzb.wgsl"));
    }

    #[test]
    fn geometry_shaders_validate() {
        validate("", include_str!("../shaders/geometry.wgsl"));
        validate(
            "enable wgpu_mesh_shader;\nenable draw_index;\n",
            include_str!("../shaders/mesh.wgsl"),
        );
    }
}
