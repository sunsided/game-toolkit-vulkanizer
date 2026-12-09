//! Plain-old-data types that the CPU and the WGSL shaders share.
//!
//! Every struct here has a twin in `shaders/common.wgsl`. Keep the field order, the sizes
//! and the padding of both in step. The tests at the end of this file check the sizes.

use bytemuck::{Pod, Zeroable};

/// The most vertices one meshlet holds (the mesh shader's `max_vertices`).
pub const MAX_MESHLET_VERTICES: usize = 64;

/// The most triangles one meshlet holds (the mesh shader's `max_primitives`).
///
/// meshopt requires a multiple of 4.
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// The most levels of detail one mesh keeps, including the full-detail level 0.
pub const MAX_LODS: usize = 12;

/// Threads per workgroup of the task shader, and so meshlets per task workgroup.
pub const TASK_GROUP_SIZE: u32 = 32;

/// One vertex, quantized to 16 bytes.
///
/// The shaders unpack it with `unpack2x16float` and `unpack4x8unorm`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    /// Position x and y as two `f16` values (x in the low half).
    pub position_xy: u32,
    /// Position z as an `f16` value in the low half. The high half is zero.
    pub position_z: u32,
    /// Normal as four unorm8 values: `n * 0.5 + 0.5` for x, y and z, and zero for w.
    pub normal: u32,
    /// Texture coordinates u and v as two `f16` values (u in the low half).
    pub tex_coord: u32,
}

/// One meshlet: a small cluster of triangles with its own bounds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Meshlet {
    /// Bounding sphere in mesh space: center in `xyz`, radius in `w`.
    pub bounds: [f32; 4],
    /// Index of the first entry of this meshlet in the meshlet-vertex buffer.
    pub vertex_offset: u32,
    /// Byte offset of the first triangle of this meshlet in the meshlet-triangle buffer.
    pub triangle_offset: u32,
    /// Number of vertices, at most [`MAX_MESHLET_VERTICES`].
    pub vertex_count: u32,
    /// Number of triangles, at most [`MAX_MESHLET_TRIANGLES`].
    pub triangle_count: u32,
    /// Normal cone as four snorm8 values: the axis in x, y and z, and the cutoff in w.
    pub cone: u32,
    /// Padding to a multiple of 16 bytes.
    pub padding: [u32; 3],
}

/// One level of detail of a mesh: a range in the index buffer and one in the meshlet buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MeshLod {
    /// Number of indices of this level.
    pub index_count: u32,
    /// Index of the first index of this level in the index buffer.
    pub first_index: u32,
    /// Index of the first meshlet of this level in the meshlet buffer.
    pub meshlet_offset: u32,
    /// Number of meshlets of this level.
    pub meshlet_count: u32,
}

/// One mesh with all its levels of detail.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Mesh {
    /// Bounding sphere in mesh space: center in `xyz`, radius in `w`.
    pub bounds: [f32; 4],
    /// Index of the first vertex of this mesh in the vertex buffer.
    pub vertex_offset: u32,
    /// Number of valid entries in [`Self::lods`], at least 1.
    pub lod_count: u32,
    /// Padding to a multiple of 16 bytes.
    pub padding: [u32; 2],
    /// The levels of detail, finest first. Only the first [`Self::lod_count`] are valid.
    pub lods: [MeshLod; MAX_LODS],
}

/// One object to draw: a mesh and where it is.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Draw {
    /// Model-to-world matrix, column-major.
    pub model: [[f32; 4]; 4],
    /// Index of the mesh in the renderer's mesh list.
    pub mesh_index: u32,
    /// Padding to a multiple of 16 bytes.
    pub padding: [u32; 3],
}

/// What the cull shader writes for each draw that it keeps, besides the indirect arguments.
///
/// The mesh-shader path reads it with the `draw_index` builtin.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawInfo {
    /// Index of the draw in the draw buffer.
    pub draw_index: u32,
    /// The level of detail that the cull shader selected.
    pub lod_index: u32,
}

/// Bits of [`FrameData::flags`].
pub mod flags {
    /// Cull whole meshes against the view frustum.
    pub const MESH_FRUSTUM: u32 = 1;
    /// Cull whole meshes against the depth pyramid of the first pass.
    pub const MESH_OCCLUSION: u32 = 1 << 1;
    /// Cull meshlets that face away from the camera (mesh-shader path only).
    pub const MESHLET_CONE: u32 = 1 << 2;
    /// Cull meshlets against the view frustum (mesh-shader path only).
    pub const MESHLET_FRUSTUM: u32 = 1 << 3;
    /// This is the first pass: draw what was visible in the last frame.
    pub const PREPASS: u32 = 1 << 4;
}

/// Per-pass uniform data.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FrameData {
    /// World-to-view matrix.
    pub view: [[f32; 4]; 4],
    /// View-to-clip matrix: infinite, reversed-Z perspective.
    pub projection: [[f32; 4]; 4],
    /// Left, right, bottom, top and near planes in world space, normalized so that
    /// `dot(plane.xyz, p) + plane.w` is the signed distance. Inside is positive.
    pub frustum_planes: [[f32; 4]; 5],
    /// Camera position for the culling and LOD selection, in world space. `w` is unused.
    pub cull_camera_position: [f32; 4],
    /// Camera position for the shading, in world space. `w` is unused.
    pub camera_position: [f32; 4],
    /// Number of valid entries in the draw buffer.
    pub draw_count: u32,
    /// Distance in world units at which LOD 1 starts.
    pub lod_base: f32,
    /// Distance factor between two LOD transitions; larger than 1.
    pub lod_step: f32,
    /// LOD to use for every mesh, or -1 to select it by distance.
    pub forced_lod: i32,
    /// Size of mip 0 of the depth pyramid in texels.
    pub hzb_size: [u32; 2],
    /// Number of mips of the depth pyramid.
    pub hzb_mips: u32,
    /// A combination of the bits in [`flags`].
    pub flags: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// The sizes must match the WGSL structs in `shaders/common.wgsl`.
    #[test]
    fn sizes_match_the_wgsl_layout() {
        assert_eq!(size_of::<Vertex>(), 16);
        assert_eq!(size_of::<Meshlet>(), 48);
        assert_eq!(size_of::<MeshLod>(), 16);
        assert_eq!(size_of::<Mesh>(), 32 + 16 * MAX_LODS);
        assert_eq!(size_of::<Draw>(), 80);
        assert_eq!(size_of::<DrawInfo>(), 8);
        assert_eq!(size_of::<FrameData>(), 128 + 80 + 32 + 32);
    }

    /// meshopt needs a triangle limit that is a multiple of 4.
    #[test]
    fn meshlet_triangle_limit_is_a_multiple_of_four() {
        assert_eq!(MAX_MESHLET_TRIANGLES % 4, 0);
    }
}
