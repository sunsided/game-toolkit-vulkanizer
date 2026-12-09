//! A fly camera with an infinite, reversed-Z perspective projection.

use glam::{Mat4, Vec3, Vec4};

/// A free-flying camera: position plus yaw and pitch, Y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Position in world space.
    pub position: Vec3,
    /// Rotation around +Y in degrees. 0 looks along +X, 90 along +Z.
    pub yaw: f32,
    /// Rotation up from the horizon in degrees, in `-89.99..=89.99`.
    pub pitch: f32,
    /// Vertical field of view in degrees.
    pub fov_y: f32,
    /// Distance of the near plane in world units. Larger than 0.
    pub near: f32,
}

impl Default for Camera {
    /// The original's camera: at the origin, looking along +X, 45° field of view.
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 45.0,
            near: 0.01,
        }
    }
}

impl Camera {
    /// The largest pitch magnitude in degrees; keeps `look_at` away from the up vector.
    const MAX_PITCH: f32 = 89.99;

    /// Unit vector that the camera looks along.
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        let (yaw, pitch) = (self.yaw.to_radians(), self.pitch.to_radians());
        Vec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        )
    }

    /// Unit vector to the camera's right, in the horizontal plane.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize()
    }

    /// Turns the camera by `yaw` and `pitch` degrees. The pitch stays in range.
    pub fn turn(&mut self, yaw: f32, pitch: f32) {
        self.yaw += yaw;
        self.pitch = (self.pitch + pitch).clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    /// World-to-view matrix (right-handed, the camera looks along -Z in view space).
    #[must_use]
    pub fn view(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), Vec3::Y)
    }

    /// View-to-clip matrix: no far plane, depth 1 at the near plane and 0 at infinity.
    #[must_use]
    pub fn projection(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov_y.to_radians(), aspect, self.near)
    }
}

/// The left, right, bottom, top and near planes of `view_projection`, in the space that
/// it transforms from. Each plane is normalized: `dot(plane.xyz, p) + plane.w` is the
/// signed distance, positive inside.
///
/// The far plane is left out: the projection has none.
#[must_use]
pub fn frustum_planes(view_projection: Mat4) -> [Vec4; 5] {
    let rows = view_projection.transpose();
    let (x, y, z, w) = (rows.x_axis, rows.y_axis, rows.z_axis, rows.w_axis);

    // Reversed Z: depth <= 1 at the near plane gives w - z >= 0.
    [w + x, w - x, w + y, w - y, w - z].map(|plane| plane / plane.truncate().length())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_camera_looks_along_x() {
        let camera = Camera::default();
        assert!(camera.forward().abs_diff_eq(Vec3::X, 1e-6));
        assert!(camera.right().abs_diff_eq(Vec3::Z, 1e-6));
    }

    #[test]
    fn frustum_contains_points_in_front_only() {
        let camera = Camera::default();
        let planes = frustum_planes(camera.projection(16.0 / 9.0) * camera.view());
        let inside = |p: Vec3| planes.iter().all(|plane| plane.dot(p.extend(1.0)) >= 0.0);

        assert!(inside(Vec3::new(10.0, 0.0, 0.0)));
        assert!(inside(Vec3::new(1000.0, 1.0, -1.0)));
        assert!(!inside(Vec3::new(-10.0, 0.0, 0.0)), "behind the camera");
        assert!(!inside(Vec3::new(1.0, 5.0, 0.0)), "above the field of view");
        assert!(
            !inside(Vec3::new(0.001, 0.0, 0.0)),
            "in front of the near plane"
        );
    }

    #[test]
    fn projection_maps_near_to_one_and_far_to_zero() {
        let camera = Camera::default();
        let clip = |d: f32| {
            let c = camera.projection(1.0) * Vec4::new(0.0, 0.0, -d, 1.0);
            c.z / c.w
        };

        assert!((clip(camera.near) - 1.0).abs() < 1e-6);
        assert!(clip(1e6) < 1e-6);
    }

    #[test]
    fn pitch_stays_in_range() {
        let mut camera = Camera::default();
        camera.turn(0.0, 500.0);
        assert!((camera.pitch - Camera::MAX_PITCH).abs() < f32::EPSILON);
    }
}
