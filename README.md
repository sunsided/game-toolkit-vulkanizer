# game-toolkit-vulkanizer

A GPU-driven renderer for [game-toolkit](https://github.com/sunsided/game-toolkit), ported from
[vulkanizer](https://github.com/milkru/vulkanizer) by milkru: meshlets, mesh LODs, GPU frustum
and two-pass occlusion culling with indirect-count draws, and an optional mesh-shader pipeline.

![100 000 torus knots with mesh shading on an RTX 3050; meshlets in random colours](docs/mesh-shading.png)

The original is a C++ and raw Vulkan 1.3 engine. This port keeps its rendering technique and
drops the plumbing that wgpu and game-toolkit already provide (volk, VMA, GLFW, swapchain,
frame pacing, SPIRV-Reflect, descriptor templates, the ImGui backend).

Here, each object has one level of detail. For detail that varies within a single mesh, see
[dynamic-lod](https://github.com/sunsided/dynamic-lod)
([try it in the browser](https://sunsided.github.io/dynamic-lod/)).

## Running the demo

```sh
cargo run --release --example vulkanizer                      # three generated torus knots
cargo run --release --example vulkanizer -- a.obj b.obj        # your own OBJ files
task run:models                                               # Stanford bunny and dragon
cargo run --release --example vulkanizer -- --vertex-pipeline # no mesh shaders
```

Arrow keys or the right mouse button look around, W/A/S/D move, Q/E go down/up, Shift moves
faster. The Settings window toggles each culling stage, forces a LOD and freezes the culling
camera so you can fly out and look at what was culled.

The original ships no models and loads OBJ files from the command line. This port does too, and
falls back to generated torus knots (49 152 triangles each) when you pass none.

`task assets` downloads the Stanford bunny (144k triangles) and dragon (871k triangles) from
[Morgan McGuire's Computer Graphics Archive](https://casual-effects.com/data/) into `assets/`,
which git ignores. The Stanford 3D Scanning Repository's terms apply to both models; do not
commit them.

## Using the renderer

```rust,ignore
use game_toolkit::prelude::*;
use game_toolkit_vulkanizer::{Camera, Geometry, MeshData, Renderer, Settings};

// In AppConfig:
//     msaa_samples: 1,
//     depth_format: Some(game_toolkit_vulkanizer::DEPTH_FORMAT),
//     reversed_z: true,
//     required_features: game_toolkit_vulkanizer::REQUIRED_FEATURES,
//     preferred_features: game_toolkit_vulkanizer::MESH_SHADER_FEATURES,
//     experimental_features: game_toolkit_vulkanizer::experimental_features(),

let mut geometry = Geometry::default();
geometry.add_mesh(&MeshData::load_obj("bunny.obj")?)?;
let draws = game_toolkit_vulkanizer::scatter(&mut ctx.rng, 1, 10_000, 100.0);
let mut renderer = Renderer::new(ctx.gfx.device(), &geometry, &draws)?;

// In Game::render:
frame.custom(&mut ctx.gfx, |pass| renderer.render(pass, &camera, &camera, &Settings::default()));
```

## How it works

Each frame runs two passes:

```mermaid
flowchart TD
    A[cull: draws visible last frame] --> B[draw into the frame's colour + depth]
    B --> C[build depth pyramid]
    C --> D[cull: everything vs. pyramid, store visibility]
    D --> E[draw newly visible on top]
```

- **Preprocessing** (`Geometry::add_mesh`): meshopt deduplicates the vertices, optimizes for
  the vertex cache, overdraw and vertex fetch, simplifies up to 12 LODs (60 % of the indices
  per level) and builds meshlets of at most 64 vertices and 124 triangles per LOD. Vertices are
  quantized to 16 bytes.
- **Cull** (`shaders/cull.wgsl`): one thread per object tests the bounding sphere against the
  frustum and, in the second pass, against the depth pyramid. It picks the LOD by distance and
  appends a draw with an atomic counter.
- **Draw**: either `multi_draw_indexed_indirect_count` with programmable vertex fetch, or
  `multi_draw_mesh_tasks_indirect_count`, where each task workgroup culls 32 meshlets by normal
  cone and frustum before it launches the mesh workgroups.
- **Depth pyramid** (`shaders/hzb.wgsl`): reversed-Z, so each level keeps the minimum depth.

## Requirements

Native only: indirect-count draws are not in WebGPU. The device needs
`MULTI_DRAW_INDIRECT_COUNT` and `INDIRECT_FIRST_INSTANCE`, and 8 storage buffers per shader
stage (game-toolkit asks for 8 wherever the adapter has them). The mesh-shader path also
needs `EXPERIMENTAL_MESH_SHADER` and `SHADER_DRAW_INDEX`: list them in `preferred_features`
and pass `experimental_features()` to turn it on where the adapter has both. That token is
wgpu's unsafe opt-in for experimental features and the crate's only `unsafe` block. Without
it the vertex pipeline runs.

The renderer draws into game-toolkit's own colour and depth buffers, so it needs a
single-sampled, reversed-Z depth buffer of `DEPTH_FORMAT` (`Depth32Float`): set
`msaa_samples: 1`, `depth_format: Some(DEPTH_FORMAT)` and `reversed_z: true`. The background is
the frame's clear colour. Toolkit meshes drawn earlier in the frame end up in the same depth
buffer and depth pyramid. For their depth to agree with the renderer's, the toolkit
`Camera3D` must match the renderer's `Camera`: the same view, field of view and near plane,
and `far: f32::INFINITY`.

Tested on Vulkan:

| Adapter | Mesh shaders | Vertex pipeline |
|---------|--------------|-----------------|
| NVIDIA RTX 3050 Laptop | works | works |
| Intel Iris Xe (Mesa) | not offered by wgpu, falls back | works |
| llvmpipe (Mesa) | offered, but draws nothing (cause unknown) | works |

## Differences from the original

| Original | Port | Why |
|----------|------|-----|
| NV mesh shaders (`GL_NV_mesh_shader`) | wgpu's EXT-style task/mesh shaders in WGSL | what wgpu exposes |
| One `DrawCommand` struct with offsets into it | separate, tightly packed indexed and task argument buffers plus a `DrawInfo` buffer | wgpu's indirect buffers have a fixed stride |
| `gl_DrawID` in the vertex shader | draw index in `first_instance`, read as `instance_index` | no `draw_index` needed for the vertex path |
| Subgroup ballots for compaction | one `atomicAdd` per kept object or meshlet | no subgroup requirement |
| HZB via min-reduction sampler, R16F, square | explicit min of `textureLoad`s, R32F, power of two per axis | WebGPU has no reduction samplers |
| Push constants | one uniform buffer per pass | no `IMMEDIATES` requirement |
| Cone test uses the meshlet centre as apex | meshopt's apex-free sphere formula | the original's test was not conservative |
| Bounding spheres ignore the model scale | scaled by the largest axis of the model matrix | fixes a TODO in the original |
| 14-byte vertices | 16-byte vertices (half position, unorm8 normal, half UV) | WGSL has no 8- or 16-bit storage types |
| Objects rotated around the cube centre | each object rotated in place | a plain random rotation |
| Camera speed 1 / 3 units per second, arrow-key look | 4 / 16 units per second, plus right-mouse look | crossing a 100-unit cube at 1 unit/s takes too long |
| Shading `dot(n, v)` can go negative, blending on | clamped at 0, blending off | opaque geometry |
| GPU timestamps and pipeline statistics, easy_profiler | draw counts read back per pass | not ported |

## Licence

EUPL-1.2 (see `LICENSE`). The shaders and the rendering technique derive from vulkanizer,
© 2022 milkru, under the MIT licence (see `LICENSE-vulkanizer`).
