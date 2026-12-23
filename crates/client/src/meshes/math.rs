#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self.scale(1.0 / len)
        } else {
            Self::Y
        }
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
            self.z + (other.z - self.z) * t,
        )
    }
}

/// Column-major 4x4 matrix compatible with WGSL `mat4x4<f32>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// Right-handed perspective projection mapping depth into wgpu NDC `[0.0, 1.0]`.
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Self {
        let safe_aspect = aspect.max(1e-4);
        let safe_near = z_near.max(1e-4);
        let safe_far = z_far.max(safe_near + 1e-3);
        let f = 1.0 / (fov_y_rad * 0.5).tan().max(1e-4);
        let range = safe_near - safe_far;

        Self {
            cols: [
                [f / safe_aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, safe_far / range, -1.0],
                [0.0, 0.0, (safe_far * safe_near) / range, 0.0],
            ],
        }
    }

    /// Right-handed look-at view matrix.
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);

        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols: out }
    }

    /// Multiplies `self` by `[p.x, p.y, p.z, 1.0]` and performs perspective divide.
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let x =
            self.cols[0][0] * p.x + self.cols[1][0] * p.y + self.cols[2][0] * p.z + self.cols[3][0];
        let y =
            self.cols[0][1] * p.x + self.cols[1][1] * p.y + self.cols[2][1] * p.z + self.cols[3][1];
        let z =
            self.cols[0][2] * p.x + self.cols[1][2] * p.y + self.cols[2][2] * p.z + self.cols[3][2];
        let w =
            self.cols[0][3] * p.x + self.cols[1][3] * p.y + self.cols[2][3] * p.z + self.cols[3][3];
        if w.abs() > 1e-6 {
            Vec3::new(x / w, y / w, z / w)
        } else {
            Vec3::new(x, y, z)
        }
    }

    pub const fn to_cols_array_2d(self) -> [[f32; 4]; 4] {
        self.cols
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec3_basic_operations_and_orthonormal_cross() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, -5.0, 6.0);
        assert_eq!(a.add(b), Vec3::new(5.0, -3.0, 9.0));
        assert_eq!(a.sub(b), Vec3::new(-3.0, 7.0, -3.0));
        assert_eq!(a.scale(2.0), Vec3::new(2.0, 4.0, 6.0));
        assert!((a.dot(b) - 12.0).abs() < 1e-6);

        let c = Vec3::X.cross(Vec3::Y);
        assert!((c.x).abs() < 1e-6 && (c.y).abs() < 1e-6 && (c.z - 1.0).abs() < 1e-6);

        let n = Vec3::new(0.0, 3.0, 4.0).normalize();
        assert!((n.length() - 1.0).abs() < 1e-6);
        assert!((n.y - 0.6).abs() < 1e-6 && (n.z - 0.8).abs() < 1e-6);

        assert_eq!(
            Vec3::ZERO.lerp(Vec3::new(10.0, -4.0, 2.0), 0.25),
            Vec3::new(2.5, -1.0, 0.5)
        );
    }

    #[test]
    fn perspective_rh_maps_near_and_far_to_wgpu_depth_zero_to_one() {
        let z_near = 0.5;
        let z_far = 80.0;
        let proj = Mat4::perspective_rh(36.0_f32.to_radians(), 16.0 / 9.0, z_near, z_far);

        let near_ndc = proj.transform_point(Vec3::new(0.0, 0.0, -z_near));
        let far_ndc = proj.transform_point(Vec3::new(0.0, 0.0, -z_far));
        let mid_ndc = proj.transform_point(Vec3::new(0.0, 0.0, -10.0));

        assert!(
            near_ndc.z.abs() < 1e-5,
            "expected z_near to map to 0.0, got {}",
            near_ndc.z
        );
        assert!(
            (far_ndc.z - 1.0).abs() < 1e-5,
            "expected z_far to map to 1.0, got {}",
            far_ndc.z
        );
        assert!(mid_ndc.z > 0.0 && mid_ndc.z < 1.0);
    }

    #[test]
    fn look_at_rh_projects_point_in_front_of_camera_cleanly() {
        let eye = Vec3::new(2.0, 5.0, 18.0);
        let target = Vec3::new(2.0, 5.0, 0.0);
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(36.0_f32.to_radians(), 16.0 / 9.0, 0.5, 100.0);
        let vp = proj.mul(view);

        let view_target = view.transform_point(target);
        assert!(view_target.x.abs() < 1e-5);
        assert!(view_target.y.abs() < 1e-5);
        assert!((view_target.z - (-18.0)).abs() < 1e-4);

        let ndc_target = vp.transform_point(target);
        assert!(ndc_target.x.abs() < 1e-5);
        assert!(ndc_target.y.abs() < 1e-5);
        assert!(ndc_target.z > 0.0 && ndc_target.z < 1.0);

        let ndc_right = vp.transform_point(Vec3::new(6.0, 5.0, 0.0));
        assert!(ndc_right.x > 0.0 && ndc_right.x < 1.0);
        let ndc_up = vp.transform_point(Vec3::new(2.0, 8.0, 0.0));
        assert!(ndc_up.y > 0.0 && ndc_up.y < 1.0);
    }
}
