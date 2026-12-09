//! Generated meshes, so the demo runs without model files.
//!
//! The original loads OBJ models from the command line and ships none. These meshes are
//! dense enough that the LOD chain and the meshlet culling have work to do.

use super::MeshData;
use glam::Vec3;
use std::f32::consts::TAU;

/// Segments along the knot's curve.
const KNOT_SEGMENTS: u32 = 768;

/// Segments around the knot's tube.
const KNOT_SIDES: u32 = 32;

/// Radius of the knot's tube, in mesh units.
const KNOT_TUBE_RADIUS: f32 = 0.12;

impl MeshData {
    /// A `(p, q)` torus knot with a round tube, about 1 unit in radius.
    ///
    /// `p` is the number of turns around the axis of symmetry and `q` the number of turns
    /// through the hole. Coprime values give one closed curve. The mesh has
    /// 2 × 768 × 32 = 49 152 triangles.
    #[must_use]
    pub fn torus_knot(p: u32, q: u32) -> Self {
        let mut data = Self::default();
        for i in 0..KNOT_SEGMENTS {
            let t = fraction(i, KNOT_SEGMENTS);
            let (center, normal, binormal) = knot_frame(p, q, t * TAU);
            for j in 0..KNOT_SIDES {
                let s = fraction(j, KNOT_SIDES);
                let (sin, cos) = (s * TAU).sin_cos();
                let offset = normal * cos + binormal * sin;
                data.positions
                    .push((center + offset * KNOT_TUBE_RADIUS).to_array());
                data.normals.push(offset.to_array());
                data.tex_coords.push([t, s]);
            }
        }

        data.indices = grid_indices(KNOT_SEGMENTS, KNOT_SIDES);
        data
    }
}

/// `i / n` as a float in `0..1`.
fn fraction(i: u32, n: u32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "i and n are small segment counts, exact in f32"
    )]
    let f = i as f32 / n as f32;
    f
}

/// Point on the knot's curve at angle `phi`, plus two unit vectors normal to the curve.
fn knot_frame(p: u32, q: u32, phi: f32) -> (Vec3, Vec3, Vec3) {
    let curve = |phi: f32| {
        #[expect(
            clippy::cast_precision_loss,
            reason = "p and q are small winding numbers, exact in f32"
        )]
        let (p, q) = (p as f32, q as f32);
        let r = 2.0 + (q * phi).cos();
        Vec3::new(r * (p * phi).cos(), (q * phi).sin(), r * (p * phi).sin()) / 3.0
    };

    let h = 1e-3;
    let center = curve(phi);
    let tangent = (curve(phi + h) - curve(phi - h)).normalize();
    let bend = curve(phi + h) + curve(phi - h) - 2.0 * center;
    let normal = (bend - tangent * bend.dot(tangent)).normalize();
    let binormal = tangent.cross(normal);

    (center, normal, binormal)
}

/// Triangle indices for a `rows` × `cols` vertex grid that wraps in both directions, with
/// counter-clockwise front faces seen from outside.
fn grid_indices(rows: u32, cols: u32) -> Vec<u32> {
    let mut indices = Vec::new();
    for i in 0..rows {
        for j in 0..cols {
            let a = i * cols + j;
            let b = (i + 1) % rows * cols + j;
            let c = (i + 1) % rows * cols + (j + 1) % cols;
            let d = i * cols + (j + 1) % cols;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knot_is_valid_and_faces_outward() {
        let knot = MeshData::torus_knot(2, 3);
        assert!(knot.validate().is_ok());
        assert_eq!(
            knot.indices.len(),
            6 * (KNOT_SEGMENTS * KNOT_SIDES) as usize
        );

        // The geometric normal of each triangle points the same way as its vertex normals.
        let tri = &knot.indices[..3];
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(knot.positions[tri[k] as usize]));
        let face = (b - a).cross(c - a);
        assert!(face.dot(Vec3::from(knot.normals[tri[0] as usize])) > 0.0);
    }
}
