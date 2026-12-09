// Shared declarations. The renderer puts this file in front of every other shader.
// The structs mirror `src/gpu.rs`: keep both in step.

const MAX_LODS: u32 = 12u;
const TASK_GROUP_SIZE: u32 = 32u;
const MAX_MESHLET_VERTICES: u32 = 64u;
const MAX_MESHLET_TRIANGLES: u32 = 124u;

const FLAG_MESH_FRUSTUM: u32 = 1u;
const FLAG_MESH_OCCLUSION: u32 = 2u;
const FLAG_MESHLET_CONE: u32 = 4u;
const FLAG_MESHLET_FRUSTUM: u32 = 8u;
const FLAG_PREPASS: u32 = 16u;

struct Vertex {
    position_xy: u32,
    position_z: u32,
    normal: u32,
    tex_coord: u32,
}

struct Meshlet {
    bounds: vec4<f32>,
    vertex_offset: u32,
    triangle_offset: u32,
    vertex_count: u32,
    triangle_count: u32,
    cone: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct MeshLod {
    index_count: u32,
    first_index: u32,
    meshlet_offset: u32,
    meshlet_count: u32,
}

struct Mesh {
    bounds: vec4<f32>,
    vertex_offset: u32,
    lod_count: u32,
    _pad0: u32,
    _pad1: u32,
    lods: array<MeshLod, MAX_LODS>,
}

struct Draw {
    model: mat4x4<f32>,
    mesh_index: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct DrawInfo {
    draw_index: u32,
    lod_index: u32,
}

struct FrameData {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 5>,
    cull_camera_position: vec4<f32>,
    camera_position: vec4<f32>,
    draw_count: u32,
    lod_base: f32,
    lod_step: f32,
    forced_lod: i32,
    hzb_size: vec2<u32>,
    hzb_mips: u32,
    flags: u32,
}

fn has_flag(frame: FrameData, flag: u32) -> bool {
    return (frame.flags & flag) != 0u;
}

fn vertex_position(v: Vertex) -> vec3<f32> {
    return vec3(unpack2x16float(v.position_xy), unpack2x16float(v.position_z).x);
}

fn vertex_normal(v: Vertex) -> vec3<f32> {
    return normalize(unpack4x8unorm(v.normal).xyz * 2.0 - 1.0);
}

// Whether a sphere is outside one of the frustum planes.
fn outside_frustum(frame: FrameData, center: vec3<f32>, radius: f32) -> bool {
    var outside = false;
    for (var i = 0u; i < 5u; i++) {
        outside = outside || dot(frame.frustum_planes[i], vec4(center, 1.0)) + radius < 0.0;
    }
    return outside;
}

// The largest scale factor of a model matrix, to scale bounding spheres.
fn max_scale(model: mat4x4<f32>) -> f32 {
    return sqrt(max(max(dot(model[0].xyz, model[0].xyz), dot(model[1].xyz, model[1].xyz)), dot(model[2].xyz, model[2].xyz)));
}

// The shading of the original: the view-facing ratio times a colour.
fn shade(world_position: vec3<f32>, normal: vec3<f32>, camera_position: vec3<f32>, color: vec3<f32>) -> vec3<f32> {
    return max(dot(normal, normalize(camera_position - world_position)), 0.0) * color;
}
