// The vertex pipeline (the original's geometry.vert and color.frag), with programmable
// vertex fetch: no vertex buffers, the shader reads the quantized vertices itself.
// The cull pass puts the draw index into `first_instance`.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameData;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> draws: array<Draw>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) draw_index: u32) -> VertexOutput {
    let draw = draws[draw_index];
    let v = vertices[vertex_index];
    let world = draw.model * vec4(vertex_position(v), 1.0);
    let normal = normalize(mat3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz) * vertex_normal(v));

    var out: VertexOutput;
    out.position = frame.projection * frame.view * world;
    out.color = shade(world.xyz, normal, frame.camera_position.xyz, 0.5 + 0.5 * normal);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4(in.color, 1.0);
}
