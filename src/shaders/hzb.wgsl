// Depth pyramid (HZB) construction (the original's hzb_downsample.comp).
//
// Each texel holds the farthest depth under it. With reversed Z that is the minimum. The
// original used a min-reduction sampler. WebGPU has none, so these kernels load the texels
// and take the minimum themselves.

@group(0) @binding(0) var output: texture_storage_2d<r32float, write>;

// Mip 0 from the depth buffer. Mip 0 is the largest power of two at most the depth size
// per axis, so a texel covers between 1 and 2 depth pixels per axis: up to 3 when the
// span is not aligned.
// game-toolkit's depth buffer, bound as unfilterable float (it can be sampled that way).
@group(1) @binding(0) var depth: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn from_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    let out_size = textureDimensions(output);
    if any(id.xy >= out_size) {
        return;
    }

    let in_size = textureDimensions(depth);
    let lo = id.xy * in_size / out_size;
    let hi = min(((id.xy + 1u) * in_size + out_size - 1u) / out_size, in_size);

    var farthest = 1.0;
    for (var y = lo.y; y < hi.y; y++) {
        for (var x = lo.x; x < hi.x; x++) {
            farthest = min(farthest, textureLoad(depth, vec2(x, y), 0).x);
        }
    }
    textureStore(output, id.xy, vec4(farthest));
}

// Mip n from mip n - 1: the minimum of a 2 x 2 block, clamped at the edge for a source
// axis of size 1.
@group(1) @binding(1) var source: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let out_size = textureDimensions(output);
    if any(id.xy >= out_size) {
        return;
    }

    let last = textureDimensions(source) - 1u;
    let p = id.xy * 2u;
    let a = textureLoad(source, min(p, last), 0).x;
    let b = textureLoad(source, min(p + vec2(1u, 0u), last), 0).x;
    let c = textureLoad(source, min(p + vec2(0u, 1u), last), 0).x;
    let d = textureLoad(source, min(p + vec2(1u, 1u), last), 0).x;
    textureStore(output, id.xy, vec4(min(min(a, b), min(c, d))));
}
