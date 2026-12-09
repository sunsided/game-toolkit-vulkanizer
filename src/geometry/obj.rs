//! Wavefront OBJ loading into [`MeshData`] (the original used `fast_obj`).

use super::MeshData;
use std::path::Path;

impl MeshData {
    /// Loads every object of an OBJ file and merges them into one mesh.
    ///
    /// Faces are triangulated. When the file has no normals, the mesh gets smooth normals
    /// ([`Self::compute_smooth_normals`]). Missing texture coordinates become zero.
    ///
    /// # Errors
    ///
    /// The I/O or parse error from tobj, or a message when the result is not a valid mesh
    /// ([`Self::validate`]).
    pub fn load_obj(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let options = tobj::LoadOptions {
            single_index: true,
            triangulate: true,
            ignore_points: true,
            ignore_lines: true,
        };
        let (models, _materials) = tobj::load_obj(path.as_ref(), &options)?;

        let mut data = Self::default();
        let mut has_normals = true;
        for model in &models {
            has_normals &= data.append(&model.mesh)?;
        }

        if !has_normals {
            data.compute_smooth_normals();
        }

        data.validate()?;
        Ok(data)
    }

    /// Appends one tobj mesh. Returns whether it had normals.
    fn append(&mut self, mesh: &tobj::Mesh) -> Result<bool, super::GeometryError> {
        let base = super::to_u32(self.positions.len())?;
        let count = mesh.positions.len() / 3;
        let has_normals = mesh.normals.len() == mesh.positions.len();
        let has_tex_coords = mesh.texcoords.len() / 2 == count;

        self.positions
            .extend(mesh.positions.as_chunks::<3>().0.iter().copied());
        if has_normals {
            self.normals
                .extend(mesh.normals.as_chunks::<3>().0.iter().copied());
        } else {
            self.normals.resize(self.positions.len(), [0.0, 1.0, 0.0]);
        }

        if has_tex_coords {
            self.tex_coords
                .extend(mesh.texcoords.as_chunks::<2>().0.iter().copied());
        } else {
            self.tex_coords.resize(self.positions.len(), [0.0; 2]);
        }

        for &index in &mesh.indices {
            let index = index
                .checked_add(base)
                .ok_or(super::GeometryError::TooLarge)?;
            self.indices.push(index);
        }

        Ok(has_normals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quad written as one polygon, without normals or texture coordinates.
    const QUAD: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";

    #[test]
    fn loads_a_polygon_and_fills_missing_attributes() {
        let path = std::env::temp_dir().join(format!("vulkanizer-quad-{}.obj", std::process::id()));
        std::fs::write(&path, QUAD).expect("the temp dir is writable");
        let mesh = MeshData::load_obj(&path);
        std::fs::remove_file(&path).expect("the file was just written");

        let mesh = mesh.expect("a valid OBJ");
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.indices.len(), 6, "the quad becomes two triangles");
        assert!(
            mesh.normals.iter().all(|n| (n[2] - 1.0).abs() < 1e-6),
            "smooth normals face +Z"
        );
        assert_eq!(mesh.tex_coords, vec![[0.0; 2]; 4]);
    }
}
