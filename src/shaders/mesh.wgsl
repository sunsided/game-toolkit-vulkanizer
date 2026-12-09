// The mesh-shader pipeline (the original's geometry.task and geometry.mesh), ported from
// NV mesh shaders to wgpu's EXT-style ones.
//
// One task workgroup handles 32 meshlets of one draw: it culls them by normal cone and
// frustum, and launches one mesh workgroup per survivor. The renderer puts the `enable`
// directives in front of this file.

struct TaskPayload {
    draw_index: u32,
    meshlets: array<u32, TASK_GROUP_SIZE>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
}

struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3<u32>,
}

struct MeshOutput {
    @builtin(vertices) vertices: array<VertexOutput, MAX_MESHLET_VERTICES>,
    @builtin(primitives) primitives: array<PrimitiveOutput, MAX_MESHLET_TRIANGLES>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

@group(0) @binding(0) var<uniform> frame: FrameData;
@group(0) @binding(1) var<storage, read> draws: array<Draw>;
@group(0) @binding(2) var<storage, read> meshes: array<Mesh>;
@group(0) @binding(3) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(4) var<storage, read> draw_infos: array<DrawInfo>;
@group(0) @binding(5) var<storage, read> meshlet_vertices: array<u32>;
@group(0) @binding(6) var<storage, read> meshlet_triangles: array<u32>;
@group(0) @binding(7) var<storage, read> vertices: array<Vertex>;

var<task_payload> payload: TaskPayload;
var<workgroup> visible_count: atomic<u32>;
var<workgroup> mesh_output: MeshOutput;

// Whether the whole meshlet faces away from the camera. Uses the bounding sphere instead
// of the cone apex (see meshopt's `meshopt_computeMeshletBounds`).
fn backfacing(center: vec3<f32>, radius: f32, cone: vec4<f32>) -> bool {
    let to_center = center - frame.cull_camera_position.xyz;
    return dot(to_center, cone.xyz) >= cone.w * length(to_center) + radius;
}

fn meshlet_visible(draw: Draw, meshlet: Meshlet) -> bool {
    let center = (draw.model * vec4(meshlet.bounds.xyz, 1.0)).xyz;
    let radius = meshlet.bounds.w * max_scale(draw.model);
    let cone = unpack4x8snorm(meshlet.cone);
    let axis = normalize((draw.model * vec4(cone.xyz, 0.0)).xyz);

    if has_flag(frame, FLAG_MESHLET_CONE) && backfacing(center, radius, vec4(axis, cone.w)) {
        return false;
    }
    if has_flag(frame, FLAG_MESHLET_FRUSTUM) && outside_frustum(frame, center, radius) {
        return false;
    }
    return true;
}

@task
@payload(payload)
@workgroup_size(32)
fn ts_main(
    @builtin(draw_index) command: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) -> @builtin(mesh_task_size) vec3<u32> {
    let info = draw_infos[command];
    let draw = draws[info.draw_index];
    let lod = meshes[draw.mesh_index].lods[info.lod_index];
    let local = group.x * TASK_GROUP_SIZE + thread;

    if thread == 0u {
        payload.draw_index = info.draw_index;
    }

    if local < lod.meshlet_count {
        let index = lod.meshlet_offset + local;
        if meshlet_visible(draw, meshlets[index]) {
            payload.meshlets[atomicAdd(&visible_count, 1u)] = index;
        }
    }

    let count = workgroupUniformLoad(&visible_count);
    return vec3(count, 1u, 1u);
}

// Byte `i` of the packed meshlet triangle buffer.
fn triangle_byte(i: u32) -> u32 {
    return (meshlet_triangles[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

// A stable random colour per meshlet, from a 32-bit integer hash.
fn meshlet_color(seed: u32) -> vec3<f32> {
    var h = (seed ^ 61u) ^ (seed >> 16u);
    h = h + (h << 3u);
    h = h ^ (h >> 4u);
    h = h * 0x27d4eb2du;
    h = h ^ (h >> 15u);
    return vec3(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0;
}

@mesh(mesh_output)
@payload(payload)
@workgroup_size(32)
fn ms_main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let index = payload.meshlets[group.x];
    let meshlet = meshlets[index];
    let draw = draws[payload.draw_index];
    let base = meshes[draw.mesh_index].vertex_offset;
    let color = meshlet_color(index);
    let normal_matrix = mat3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);

    if thread == 0u {
        mesh_output.vertex_count = meshlet.vertex_count;
        mesh_output.primitive_count = meshlet.triangle_count;
    }

    for (var i = thread; i < meshlet.vertex_count; i += 32u) {
        let v = vertices[base + meshlet_vertices[meshlet.vertex_offset + i]];
        let world = draw.model * vec4(vertex_position(v), 1.0);
        let normal = normalize(normal_matrix * vertex_normal(v));
        mesh_output.vertices[i].position = frame.projection * frame.view * world;
        mesh_output.vertices[i].color = shade(world.xyz, normal, frame.camera_position.xyz, 0.5 * (color + 0.5 * normal + 0.5));
    }

    for (var t = thread; t < meshlet.triangle_count; t += 32u) {
        let b = meshlet.triangle_offset + 3u * t;
        mesh_output.primitives[t].indices = vec3(triangle_byte(b), triangle_byte(b + 1u), triangle_byte(b + 2u));
    }
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4(in.color, 1.0);
}
