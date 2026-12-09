//! Mesh preprocessing on the CPU: vertex deduplication, cache and fetch optimization,
//! level-of-detail simplification, meshlet building and vertex quantization.
//!
//! ```mermaid
//! flowchart LR
//!     A[MeshData] --> B[deduplicate + optimize]
//!     B --> C[LOD 0 indices]
//!     C --> D[meshlets]
//!     C --> E[simplify to 60%]
//!     E -->|changed| C
//!     B --> F[quantize vertices]
//! ```

mod obj;
mod procedural;

use crate::gpu::{self, MAX_LODS, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Each LOD level asks the simplifier for this fraction of the indices of the level before.
const LOD_INDEX_RATIO: f32 = 0.6;

/// The relative error that the simplifier may introduce per level.
const LOD_TARGET_ERROR: f32 = 1e-2;

/// meshopt's trade-off between meshlet size and normal-cone tightness (0 to 1).
const MESHLET_CONE_WEIGHT: f32 = 0.7;

/// Threshold for meshopt's overdraw optimizer: how much worse the vertex cache may become.
const OVERDRAW_THRESHOLD: f32 = 1.01;

/// An indexed triangle mesh, as loaded or generated, before preprocessing.
#[derive(Clone, Debug, Default)]
pub struct MeshData {
    /// Vertex positions in mesh space.
    pub positions: Vec<[f32; 3]>,
    /// Unit vertex normals, one per position.
    pub normals: Vec<[f32; 3]>,
    /// Texture coordinates, one per position.
    pub tex_coords: Vec<[f32; 2]>,
    /// Triangle list: three indices into the vertex arrays per triangle.
    pub indices: Vec<u32>,
}

/// Errors from [`MeshData::validate`] and [`Geometry::add_mesh`].
#[derive(Debug)]
pub enum GeometryError {
    /// The vertex arrays have different lengths.
    MismatchedAttributes,
    /// The index count is zero or not a multiple of 3.
    BadIndexCount(usize),
    /// An index points past the end of the vertex arrays.
    IndexOutOfRange(u32),
    /// The mesh does not fit into 32-bit buffer offsets.
    TooLarge,
}

impl std::fmt::Display for GeometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MismatchedAttributes => write!(f, "the vertex arrays have different lengths"),
            Self::BadIndexCount(n) => {
                write!(f, "index count {n} is zero or not a multiple of 3")
            }
            Self::IndexOutOfRange(i) => write!(f, "index {i} is out of range"),
            Self::TooLarge => write!(f, "the geometry does not fit into 32-bit offsets"),
        }
    }
}

impl std::error::Error for GeometryError {}

impl MeshData {
    /// Checks that the attributes have one length and that every index is in range.
    ///
    /// # Errors
    ///
    /// [`GeometryError::MismatchedAttributes`], [`GeometryError::BadIndexCount`] or
    /// [`GeometryError::IndexOutOfRange`] for the first problem found.
    pub fn validate(&self) -> Result<(), GeometryError> {
        let n = self.positions.len();
        if self.normals.len() != n || self.tex_coords.len() != n {
            return Err(GeometryError::MismatchedAttributes);
        }

        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err(GeometryError::BadIndexCount(self.indices.len()));
        }

        match self
            .indices
            .iter()
            .find(|&&i| usize::try_from(i).map_or(true, |i| i >= n))
        {
            Some(&i) => Err(GeometryError::IndexOutOfRange(i)),
            None => Ok(()),
        }
    }

    /// Replaces the normals with smooth normals: the area-weighted average of the faces
    /// around each vertex. A vertex without faces gets `+Y`.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range; call [`Self::validate`] first.
    pub fn compute_smooth_normals(&mut self) {
        let mut sums = vec![Vec3::ZERO; self.positions.len()];
        for tri in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| i as usize);
            let [pa, pb, pc] = [a, b, c].map(|i| Vec3::from(self.positions[i]));
            let face = (pb - pa).cross(pc - pa);
            for i in [a, b, c] {
                sums[i] += face;
            }
        }

        self.normals = sums
            .into_iter()
            .map(|n| n.try_normalize().unwrap_or(Vec3::Y).to_array())
            .collect();
    }
}

/// A vertex at full precision, in the layout that meshopt reads (position first).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct RawVertex {
    /// Position in mesh space.
    position: [f32; 3],
    /// Unit normal.
    normal: [f32; 3],
    /// Texture coordinates.
    tex_coord: [f32; 2],
}

/// All meshes of a scene, preprocessed and laid out as the GPU buffers want them.
#[derive(Clone, Debug, Default)]
pub struct Geometry {
    /// Quantized vertices of all meshes.
    pub vertices: Vec<gpu::Vertex>,
    /// Index buffer of all LODs of all meshes. Indices are relative to the mesh's first vertex.
    pub indices: Vec<u32>,
    /// Meshlets of all LODs of all meshes.
    pub meshlets: Vec<gpu::Meshlet>,
    /// Per meshlet, its vertices as indices relative to the mesh's first vertex.
    pub meshlet_vertices: Vec<u32>,
    /// Per meshlet, its triangles as three byte-sized indices into the meshlet's vertices,
    /// packed four bytes to a word (little-endian).
    pub meshlet_triangles: Vec<u32>,
    /// The meshes, in the order they were added.
    pub meshes: Vec<gpu::Mesh>,
}

impl Geometry {
    /// Preprocesses `data` and appends it. Returns the index of the new mesh.
    ///
    /// # Errors
    ///
    /// The errors of [`MeshData::validate`], and [`GeometryError::TooLarge`] when an offset
    /// does not fit into 32 bits.
    pub fn add_mesh(&mut self, data: &MeshData) -> Result<u32, GeometryError> {
        data.validate()?;
        let mesh_index = to_u32(self.meshes.len())?;
        let (vertices, indices) = optimize(data);

        let mut mesh = gpu::Mesh {
            bounds: bounding_sphere(&vertices),
            vertex_offset: to_u32(self.vertices.len())?,
            ..gpu::Mesh::default()
        };
        self.vertices.extend(vertices.iter().map(quantize));
        self.add_lods(&mut mesh, &vertices, indices)?;
        self.meshes.push(mesh);

        Ok(mesh_index)
    }

    /// Builds the LOD chain from `indices` and stores each level and its meshlets.
    fn add_lods(
        &mut self,
        mesh: &mut gpu::Mesh,
        vertices: &[RawVertex],
        mut indices: Vec<u32>,
    ) -> Result<(), GeometryError> {
        let adapter = vertex_adapter(vertices);
        for lod in &mut mesh.lods {
            *lod = gpu::MeshLod {
                index_count: to_u32(indices.len())?,
                first_index: to_u32(self.indices.len())?,
                ..self.add_meshlets(&indices, &adapter)?
            };
            self.indices.extend_from_slice(&indices);
            mesh.lod_count += 1;

            match simplify(&indices, &adapter) {
                Some(simpler) => indices = simpler,
                None => break,
            }
        }

        debug_assert!(
            mesh.lod_count as usize <= MAX_LODS,
            "the loop stops at MAX_LODS"
        );
        Ok(())
    }

    /// Builds the meshlets of one LOD level and appends them. Returns a [`gpu::MeshLod`]
    /// with only the meshlet range set.
    fn add_meshlets(
        &mut self,
        indices: &[u32],
        adapter: &meshopt::VertexDataAdapter<'_>,
    ) -> Result<gpu::MeshLod, GeometryError> {
        let built = meshopt::build_meshlets(
            indices,
            adapter,
            MAX_MESHLET_VERTICES,
            MAX_MESHLET_TRIANGLES,
            MESHLET_CONE_WEIGHT,
        );
        let range = gpu::MeshLod {
            meshlet_offset: to_u32(self.meshlets.len())?,
            meshlet_count: to_u32(built.len())?,
            ..gpu::MeshLod::default()
        };

        for (raw, meshlet) in built.meshlets.iter().zip(built.iter()) {
            let bounds = meshopt::compute_meshlet_bounds(meshlet, adapter);
            let vertex_offset = to_u32(self.meshlet_vertices.len())?;
            let triangle_offset = to_u32(self.meshlet_triangles.len() * 4)?;
            self.meshlet_vertices.extend_from_slice(meshlet.vertices);
            self.meshlet_triangles.extend(pack_bytes(meshlet.triangles));
            self.meshlets.push(gpu::Meshlet {
                bounds: [
                    bounds.center[0],
                    bounds.center[1],
                    bounds.center[2],
                    bounds.radius,
                ],
                vertex_offset,
                triangle_offset,
                vertex_count: raw.vertex_count,
                triangle_count: raw.triangle_count,
                cone: pack_cone(bounds.cone_axis_s8, bounds.cone_cutoff_s8),
                padding: [0; 3],
            });
        }

        Ok(range)
    }
}

/// Converts a buffer length or offset to `u32`.
fn to_u32(n: usize) -> Result<u32, GeometryError> {
    u32::try_from(n).map_err(|_| GeometryError::TooLarge)
}

/// Deduplicates the vertices of `data` and optimizes the index order for the vertex cache,
/// overdraw and vertex fetch, like the original's `loadMesh`.
fn optimize(data: &MeshData) -> (Vec<RawVertex>, Vec<u32>) {
    let raw: Vec<RawVertex> = data
        .positions
        .iter()
        .zip(&data.normals)
        .zip(&data.tex_coords)
        .map(|((&position, &normal), &tex_coord)| RawVertex {
            position,
            normal,
            tex_coord,
        })
        .collect();

    let (count, remap) = meshopt::generate_vertex_remap(&raw, Some(&data.indices));
    let vertices = meshopt::remap_vertex_buffer(&raw, count, &remap);
    let mut indices = meshopt::remap_index_buffer(Some(&data.indices), count, &remap);

    meshopt::optimize_vertex_cache_in_place(&mut indices, vertices.len());
    meshopt::optimize_overdraw_in_place(
        &mut indices,
        &vertex_adapter(&vertices),
        OVERDRAW_THRESHOLD,
    );
    let vertices = meshopt::optimize_vertex_fetch(&mut indices, &vertices);

    (vertices, indices)
}

/// A meshopt view of the positions in `vertices`.
fn vertex_adapter(vertices: &[RawVertex]) -> meshopt::VertexDataAdapter<'_> {
    meshopt::VertexDataAdapter::new(bytemuck::cast_slice(vertices), size_of::<RawVertex>(), 0)
        .expect("RawVertex starts with its position and the slice holds whole vertices")
}

/// The next LOD level: about [`LOD_INDEX_RATIO`] of the indices, or `None` when the
/// simplifier cannot remove more triangles.
fn simplify(indices: &[u32], adapter: &meshopt::VertexDataAdapter<'_>) -> Option<Vec<u32>> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a target index count; rounding is fine and the ratio keeps it below len"
    )]
    let target = (indices.len() as f32 * LOD_INDEX_RATIO) as usize;
    let mut simpler = meshopt::simplify(
        indices,
        adapter,
        target,
        LOD_TARGET_ERROR,
        meshopt::SimplifyOptions::None,
        None,
    );
    if simpler.is_empty() || simpler.len() == indices.len() {
        return None;
    }

    meshopt::optimize_vertex_cache_in_place(&mut simpler, adapter.vertex_count);
    Some(simpler)
}

/// The mean of the positions as center and the largest distance to it as radius, like the
/// original. Not the tightest sphere, but cheap and conservative.
fn bounding_sphere(vertices: &[RawVertex]) -> [f32; 4] {
    #[expect(
        clippy::cast_precision_loss,
        reason = "a vertex count; f32 is exact up to 2^24 and close enough above"
    )]
    let count = vertices.len().max(1) as f32;
    let center = vertices
        .iter()
        .map(|v| Vec3::from(v.position))
        .sum::<Vec3>()
        / count;
    let radius = vertices
        .iter()
        .map(|v| center.distance(Vec3::from(v.position)))
        .fold(0.0, f32::max);

    center.extend(radius).to_array()
}

/// Quantizes a vertex to the 16-byte [`gpu::Vertex`] layout.
fn quantize(v: &RawVertex) -> gpu::Vertex {
    let half = meshopt::quantize_half;
    let unorm8 = |x: f32| u32::from(unorm8(x * 0.5 + 0.5));
    let [px, py, pz] = v.position;
    let [nx, ny, nz] = v.normal;
    let [u, tv] = v.tex_coord;

    gpu::Vertex {
        position_xy: u32::from(half(px)) | (u32::from(half(py)) << 16),
        position_z: u32::from(half(pz)),
        normal: unorm8(nx) | (unorm8(ny) << 8) | (unorm8(nz) << 16),
        tex_coord: u32::from(half(u)) | (u32::from(half(tv)) << 16),
    }
}

/// Converts `x` in `0..=1` to an unorm8 value. Values outside the range are clamped, NaN
/// becomes 0.
fn unorm8(x: f32) -> u8 {
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0 <= x * 255 + 0.5 < 256, checked by the clamp above"
    )]
    let byte = (x * 255.0 + 0.5) as u8;
    byte
}

/// Packs the meshopt cone (snorm8 axis and cutoff) into one word, axis x in the low byte.
fn pack_cone(axis: [i8; 3], cutoff: i8) -> u32 {
    u32::from_le_bytes([axis[0], axis[1], axis[2], cutoff].map(|b| b.to_le_bytes()[0]))
}

/// Packs bytes four to a word (little-endian), with zero padding at the end.
fn pack_bytes(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.chunks(4).map(|chunk| {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        u32::from_le_bytes(word)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit quad of two triangles in the XY plane.
    fn quad() -> MeshData {
        MeshData {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            tex_coords: vec![[0.0, 0.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    #[test]
    fn validate_rejects_bad_indices() {
        let mut mesh = quad();
        mesh.indices[5] = 4;
        assert!(matches!(
            mesh.validate(),
            Err(GeometryError::IndexOutOfRange(4))
        ));
        mesh.indices.pop();
        assert!(matches!(
            mesh.validate(),
            Err(GeometryError::BadIndexCount(5))
        ));
    }

    #[test]
    fn a_quad_becomes_one_meshlet_and_one_lod() {
        let mut geometry = Geometry::default();
        assert_eq!(geometry.add_mesh(&quad()).ok(), Some(0));

        let mesh = geometry.meshes[0];
        assert!(mesh.lod_count >= 1);
        assert_eq!(mesh.lods[0].index_count, 6);
        assert_eq!(mesh.lods[0].meshlet_count, 1);
        assert_eq!(geometry.meshlets[0].triangle_count, 2);
        assert_eq!(geometry.meshlets[0].vertex_count, 4);
        assert_eq!(geometry.vertices.len(), 4);
    }

    #[test]
    fn lods_shrink_and_stay_in_range() {
        let mut geometry = Geometry::default();
        let index = geometry
            .add_mesh(&MeshData::torus_knot(2, 3))
            .expect("valid mesh");
        let mesh = geometry.meshes[index as usize];
        assert!(mesh.lod_count > 3, "a dense knot simplifies several times");

        let lods = &mesh.lods[..mesh.lod_count as usize];
        for pair in lods.windows(2) {
            assert!(pair[1].index_count < pair[0].index_count);
        }
        for lod in lods {
            let end = lod.first_index + lod.index_count;
            assert!(end as usize <= geometry.indices.len());
            let meshlets = lod.meshlet_offset..lod.meshlet_offset + lod.meshlet_count;
            for m in &geometry.meshlets[meshlets.start as usize..meshlets.end as usize] {
                assert!(m.vertex_count as usize <= MAX_MESHLET_VERTICES);
                assert!(m.triangle_count as usize <= MAX_MESHLET_TRIANGLES);
                assert_eq!(m.triangle_offset % 4, 0, "each meshlet starts on a word");
            }
        }
    }

    #[test]
    fn quantize_packs_halves_and_unorm_normals() {
        let v = quantize(&RawVertex {
            position: [1.0, -2.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            tex_coord: [0.25, 1.0],
        });
        assert_eq!(v.position_xy, 0x3c00 | (0xc000 << 16));
        assert_eq!(v.position_z, 0x3800);
        assert_eq!(v.normal, 128 | (128 << 8) | (255 << 16));
        assert_eq!(v.tex_coord, 0x3400 | (0x3c00 << 16));
    }

    #[test]
    fn pack_cone_keeps_byte_order() {
        assert_eq!(pack_cone([1, -1, 127], -128), 0x807f_ff01);
    }
}
