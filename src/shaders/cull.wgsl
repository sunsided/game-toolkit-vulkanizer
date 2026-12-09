// Mesh culling, LOD selection and draw compaction (the original's generate_draws.comp).
//
// One thread per draw. A draw that survives appends one indexed-indirect command for the
// vertex pipeline, one task dispatch for the mesh pipeline and its DrawInfo, at the same
// slot. The first pass draws what was visible in the last frame. The second pass tests
// everything against the depth pyramid of the first pass, draws what became visible and
// stores the visibility for the next frame.

struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

struct DispatchIndirect {
    x: u32,
    y: u32,
    z: u32,
}

@group(0) @binding(0) var<uniform> frame: FrameData;
@group(0) @binding(1) var<storage, read> meshes: array<Mesh>;
@group(0) @binding(2) var<storage, read> draws: array<Draw>;
@group(0) @binding(3) var<storage, read_write> indexed_commands: array<DrawIndexedIndirect>;
@group(0) @binding(4) var<storage, read_write> task_commands: array<DispatchIndirect>;
@group(0) @binding(5) var<storage, read_write> draw_infos: array<DrawInfo>;
@group(0) @binding(6) var<storage, read_write> command_count: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> visibility: array<u32>;
@group(0) @binding(8) var hzb: texture_2d<f32>;

// Screen-space bounds of a view-space sphere as (u_min, v_min, u_max, v_max), from
// "2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere" (Mara, McGuire).
// `c` has +Z pointing away from the camera. Returns false when the sphere crosses the
// near plane.
fn sphere_uv_bounds(c: vec3<f32>, r: f32, znear: f32, p00: f32, p11: f32, out: ptr<function, vec4<f32>>) -> bool {
    if c.z < r + znear {
        return false;
    }

    let cr = c * r;
    let czr2 = c.z * c.z - r * r;

    let vx = sqrt(c.x * c.x + czr2);
    let min_x = (vx * c.x - cr.z) / (vx * c.z + cr.x);
    let max_x = (vx * c.x + cr.z) / (vx * c.z - cr.x);

    let vy = sqrt(c.y * c.y + czr2);
    let min_y = (vy * c.y - cr.z) / (vy * c.z + cr.y);
    let max_y = (vy * c.y + cr.z) / (vy * c.z - cr.y);

    // NDC has +Y up, texture space has +V down.
    let ndc = vec4(min_x * p00, min_y * p11, max_x * p00, max_y * p11);
    *out = ndc.xwzy * vec4(0.5, -0.5, 0.5, -0.5) + 0.5;
    return true;
}

// The farthest depth (reversed Z: the smallest value) under a UV box, from a pyramid
// level where the box spans at most two texels per axis.
fn hzb_farthest_depth(bounds: vec4<f32>) -> f32 {
    let size = vec2<f32>(frame.hzb_size);
    let extent = max((bounds.z - bounds.x) * size.x, (bounds.w - bounds.y) * size.y);
    let level = u32(clamp(ceil(log2(max(extent, 1.0))), 0.0, f32(frame.hzb_mips - 1u)));

    let level_size = max(frame.hzb_size >> vec2(level), vec2(1u));
    let last = vec2<i32>(level_size) - 1;
    let lo = clamp(vec2<i32>(floor(bounds.xy * vec2<f32>(level_size))), vec2(0), last);
    let hi = clamp(vec2<i32>(floor(bounds.zw * vec2<f32>(level_size))), vec2(0), last);

    let a = textureLoad(hzb, lo, i32(level)).x;
    let b = textureLoad(hzb, vec2(hi.x, lo.y), i32(level)).x;
    let c = textureLoad(hzb, vec2(lo.x, hi.y), i32(level)).x;
    let d = textureLoad(hzb, hi, i32(level)).x;
    return min(min(a, b), min(c, d));
}

// Whether the depth pyramid proves that the sphere is hidden.
fn occluded(center: vec3<f32>, radius: f32) -> bool {
    let view = (frame.view * vec4(center, 1.0)).xyz;
    let c = vec3(view.x, view.y, -view.z);
    let znear = frame.projection[3][2];

    var bounds: vec4<f32>;
    if !sphere_uv_bounds(c, radius, znear, frame.projection[0][0], frame.projection[1][1], &bounds) {
        return false;
    }

    let nearest_depth = znear / (c.z - radius);
    return hzb_farthest_depth(bounds) > nearest_depth;
}

fn select_lod(mesh: Mesh, center: vec3<f32>) -> u32 {
    if frame.forced_lod >= 0 {
        return min(u32(frame.forced_lod), mesh.lod_count - 1u);
    }

    let distance = distance(center, frame.cull_camera_position.xyz);
    let lod = max(1.0 + log(distance / frame.lod_base) / log(frame.lod_step), 0.0);
    return min(u32(lod), mesh.lod_count - 1u);
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let draw_index = id.x;
    if draw_index >= frame.draw_count {
        return;
    }

    let prepass = has_flag(frame, FLAG_PREPASS);
    let draw = draws[draw_index];
    let mesh = meshes[draw.mesh_index];
    let center = (draw.model * vec4(mesh.bounds.xyz, 1.0)).xyz;
    let radius = mesh.bounds.w * max_scale(draw.model);

    var visible = !prepass || visibility[draw_index] == 1u;
    if visible && has_flag(frame, FLAG_MESH_FRUSTUM) {
        visible = !outside_frustum(frame, center, radius);
    }
    if visible && !prepass && has_flag(frame, FLAG_MESH_OCCLUSION) {
        visible = !occluded(center, radius);
    }

    // The second pass skips what the first pass drew already.
    let emit = visible && (prepass || visibility[draw_index] == 0u);
    if emit {
        let lod_index = select_lod(mesh, center);
        let lod = mesh.lods[lod_index];
        let slot = atomicAdd(&command_count, 1u);
        indexed_commands[slot] = DrawIndexedIndirect(lod.index_count, 1u, lod.first_index, i32(mesh.vertex_offset), draw_index);
        task_commands[slot] = DispatchIndirect((lod.meshlet_count + TASK_GROUP_SIZE - 1u) / TASK_GROUP_SIZE, 1u, 1u);
        draw_infos[slot] = DrawInfo(draw_index, lod_index);
    }

    if !prepass {
        visibility[draw_index] = select(0u, 1u, visible);
    }
}
