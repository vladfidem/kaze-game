pub mod math;

use bytemuck::{Pod, Zeroable};
use kaze_core::{
    CraneSnapshot, WorldSnapshot, CEILING_Y, CRANE_VISUAL_HALF_H, CRANE_VISUAL_HALF_W,
    GATE_PILLAR_HALF_W, LANTERN_RADIUS, WATER_Y,
};

use self::math::Vec3;
use crate::leaderboard::{ema_sway_x, EmaMarker, EMA_Z};
use crate::renderer::effects::{CameraRig, VisualEffects};
use crate::renderer::palette::{
    celestial_state, hex_to_srgb_rgb, srgb_rgb_to_color, wet_paper_rgb, DioramaPalette, EMA_CEDAR,
    SUMI_INK, WASHI_SURFACE,
};

// Procedural WGSL material IDs encoded in `Vertex3D::material[2]`.
pub const MAT_DEFAULT: f32 = 0.0;
pub const MAT_WOOD: f32 = 1.0;
pub const MAT_STONE: f32 = 2.0;
pub const MAT_TERRAIN: f32 = 3.0;
pub const MAT_FOLIAGE: f32 = 4.0;
pub const MAT_PAPER: f32 = 5.0;
pub const MAT_WATER: f32 = 6.0;

/// 3D diorama vertex layout shared between `meshes` and `diorama.wgsl`.
/// `material = [emissive, fog_weight, mat_id, wetness]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub material: [f32; 4],
}

impl Vertex3D {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex3D>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x4
        ],
    };
}

/// 3D textured *ema* plaque front-face vertex layout shared with `ema_plaque.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EmaVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub fog_weight: f32,
}

impl EmaVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<EmaVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32
        ],
    };
}

#[derive(Debug, Clone)]
pub struct EmaDrawItem {
    pub label: String,
    pub is_personal_best: bool,
    pub vertices: [EmaVertex; 6],
}

/// Separated opaque, planar-water, translucent, and textured *ema* buffers.
#[derive(Debug, Default)]
pub struct SceneMesh {
    pub opaque: Vec<Vertex3D>,
    pub water: Vec<Vertex3D>,
    pub translucent: Vec<Vertex3D>,
    pub ema_faces: Vec<EmaDrawItem>,
}

impl SceneMesh {
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.water.clear();
        self.translucent.clear();
        self.ema_faces.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty()
            && self.water.is_empty()
            && self.translucent.is_empty()
            && self.ema_faces.is_empty()
    }
}

struct MeshWriter<'a> {
    out: &'a mut Vec<Vertex3D>,
    is_srgb: bool,
}

impl<'a> MeshWriter<'a> {
    fn new(out: &'a mut Vec<Vertex3D>, is_srgb: bool) -> Self {
        Self { out, is_srgb }
    }

    fn col(&self, rgb: [f32; 3], alpha: f32) -> [f32; 4] {
        srgb_rgb_to_color(rgb, alpha, self.is_srgb)
    }

    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4], material: [f32; 4]) {
        let normal = b.sub(a).cross(c.sub(a)).normalize().to_array();
        self.out.push(Vertex3D {
            pos: a.to_array(),
            normal,
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: b.to_array(),
            normal,
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: c.to_array(),
            normal,
            color,
            material,
        });
    }

    fn tri_n(
        &mut self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        normal: Vec3,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let n = normal.normalize().to_array();
        self.out.push(Vertex3D {
            pos: a.to_array(),
            normal: n,
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: b.to_array(),
            normal: n,
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: c.to_array(),
            normal: n,
            color,
            material,
        });
    }

    fn quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let n = p1.sub(p0).cross(p2.sub(p0)).normalize();
        self.tri_n(p0, p1, p2, n, color, material);
        self.tri_n(p0, p2, p3, n, color, material);
    }

    #[allow(clippy::too_many_arguments)]
    fn quad_grad_y(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        bottom_col: [f32; 4],
        top_col: [f32; 4],
        material: [f32; 4],
    ) {
        self.quad_grad_4(
            p0,
            p1,
            p2,
            p3,
            [bottom_col, bottom_col, top_col, top_col],
            material,
        );
    }

    fn quad_grad_4(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        cols: [[f32; 4]; 4],
        material: [f32; 4],
    ) {
        let n = Vec3::Z.to_array();
        self.out.push(Vertex3D {
            pos: p0.to_array(),
            normal: n,
            color: cols[0],
            material,
        });
        self.out.push(Vertex3D {
            pos: p1.to_array(),
            normal: n,
            color: cols[1],
            material,
        });
        self.out.push(Vertex3D {
            pos: p2.to_array(),
            normal: n,
            color: cols[2],
            material,
        });
        self.out.push(Vertex3D {
            pos: p0.to_array(),
            normal: n,
            color: cols[0],
            material,
        });
        self.out.push(Vertex3D {
            pos: p2.to_array(),
            normal: n,
            color: cols[2],
            material,
        });
        self.out.push(Vertex3D {
            pos: p3.to_array(),
            normal: n,
            color: cols[3],
            material,
        });
    }

    /// Axis-aligned box with outward flat-faceted normals.
    fn box_3d(&mut self, min: Vec3, max: Vec3, color: [f32; 4], material: [f32; 4]) {
        let (x0, y0, z0) = (min.x, min.y, min.z);
        let (x1, y1, z1) = (max.x, max.y, max.z);

        let p000 = Vec3::new(x0, y0, z0);
        let p100 = Vec3::new(x1, y0, z0);
        let p110 = Vec3::new(x1, y1, z0);
        let p010 = Vec3::new(x0, y1, z0);
        let p001 = Vec3::new(x0, y0, z1);
        let p101 = Vec3::new(x1, y0, z1);
        let p111 = Vec3::new(x1, y1, z1);
        let p011 = Vec3::new(x0, y1, z1);

        // Front (+Z)
        self.quad(p001, p101, p111, p011, color, material);
        // Back (-Z)
        self.quad(p100, p000, p010, p110, color, material);
        // Left (-X)
        self.quad(p000, p001, p011, p010, color, material);
        // Right (+X)
        self.quad(p101, p100, p110, p111, color, material);
        // Top (+Y)
        self.quad(p011, p111, p110, p010, color, material);
        // Bottom (-Y)
        self.quad(p000, p100, p101, p001, color, material);
    }

    #[allow(clippy::too_many_arguments)]
    fn tri_smooth(
        &mut self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        na: Vec3,
        nb: Vec3,
        nc: Vec3,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        self.out.push(Vertex3D {
            pos: a.to_array(),
            normal: na.normalize().to_array(),
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: b.to_array(),
            normal: nb.normalize().to_array(),
            color,
            material,
        });
        self.out.push(Vertex3D {
            pos: c.to_array(),
            normal: nc.normalize().to_array(),
            color,
            material,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn quad_smooth(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        n3: Vec3,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        self.tri_smooth(p0, p1, p2, n0, n1, n2, color, material);
        self.tri_smooth(p0, p2, p3, n0, n2, n3, color, material);
    }

    /// Faceted tapered cylinder / prism segment between `a` and `b`.
    #[allow(clippy::too_many_arguments)]
    fn prism_segment(
        &mut self,
        a: Vec3,
        b: Vec3,
        r_a: f32,
        r_b: f32,
        sides: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let axis = b.sub(a);
        let len = axis.length();
        if len < 1e-5 {
            return;
        }
        let dir = axis.scale(1.0 / len);
        let up_ref = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let u = dir.cross(up_ref).normalize();
        let v = dir.cross(u).normalize();

        let step = std::f32::consts::TAU / sides as f32;
        for i in 0..sides {
            let t0 = i as f32 * step;
            let t1 = (i + 1) as f32 * step;
            let (s0, c0) = t0.sin_cos();
            let (s1, c1) = t1.sin_cos();
            let off0 = u.scale(c0).add(v.scale(s0));
            let off1 = u.scale(c1).add(v.scale(s1));

            let p0 = a.add(off0.scale(r_a));
            let p1 = a.add(off1.scale(r_a));
            let p2 = b.add(off1.scale(r_b));
            let p3 = b.add(off0.scale(r_b));
            self.quad(p0, p1, p2, p3, color, material);
        }
    }

    /// Smoothly shaded tapered cylinder / prism segment with radial per-vertex normals.
    #[allow(clippy::too_many_arguments)]
    fn smooth_prism_segment(
        &mut self,
        a: Vec3,
        b: Vec3,
        r_a: f32,
        r_b: f32,
        sides: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let axis = b.sub(a);
        let len = axis.length();
        if len < 1e-5 || sides < 3 {
            return;
        }
        let dir = axis.scale(1.0 / len);
        let up_ref = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let u = dir.cross(up_ref).normalize();
        let v = dir.cross(u).normalize();
        let slope = (r_a - r_b) / len;

        let step = std::f32::consts::TAU / sides as f32;
        for i in 0..sides {
            let t0 = i as f32 * step;
            let t1 = (i + 1) as f32 * step;
            let (s0, c0) = t0.sin_cos();
            let (s1, c1) = t1.sin_cos();
            let off0 = u.scale(c0).add(v.scale(s0));
            let off1 = u.scale(c1).add(v.scale(s1));

            let n0 = off0.add(dir.scale(slope)).normalize();
            let n1 = off1.add(dir.scale(slope)).normalize();

            let p0 = a.add(off0.scale(r_a));
            let p1 = a.add(off1.scale(r_a));
            let p2 = b.add(off1.scale(r_b));
            let p3 = b.add(off0.scale(r_b));
            self.quad_smooth(p0, p1, p2, p3, n0, n1, n1, n0, color, material);
        }
    }

    /// Smooth surface of revolution along `axis_up` from a `(y_offset, radius)` profile
    /// (ordered bottom-to-top) with interpolated ring normals.
    #[allow(clippy::too_many_arguments)]
    fn smooth_lathe(
        &mut self,
        center: Vec3,
        axis_up: Vec3,
        profile: &[(f32, f32)],
        sides: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        self.smooth_lathe_scaled(center, axis_up, profile, 1.0, 1.0, sides, color, material);
    }

    /// Anisotropically scaled smooth surface of revolution with inverse-transpose ring normals.
    #[allow(clippy::too_many_arguments)]
    fn smooth_lathe_scaled(
        &mut self,
        center: Vec3,
        axis_up: Vec3,
        profile: &[(f32, f32)],
        rx_scale: f32,
        rz_scale: f32,
        sides: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        if profile.len() < 2 || sides < 3 {
            return;
        }
        let dir = axis_up.normalize();
        let up_ref = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let u = dir.cross(up_ref).normalize();
        let v = dir.cross(u).normalize();
        let inv_rx = 1.0 / rx_scale.max(1e-4);
        let inv_rz = 1.0 / rz_scale.max(1e-4);

        // Compute smooth ring normal directions `(n_radial, n_up)` along the profile.
        let mut ring_nr: Vec<f32> = Vec::with_capacity(profile.len());
        let mut ring_ny: Vec<f32> = Vec::with_capacity(profile.len());
        for i in 0..profile.len() {
            let prev = profile[i.saturating_sub(1)];
            let next = profile[(i + 1).min(profile.len() - 1)];
            let dy = next.0 - prev.0;
            let dr = next.1 - prev.1;
            let len = (dr * dr + dy * dy).sqrt();
            if profile[i].1 <= 1e-4 {
                ring_nr.push(0.0);
                ring_ny.push(if i == 0 { -1.0 } else { 1.0 });
            } else if len < 1e-5 {
                ring_nr.push(1.0);
                ring_ny.push(0.0);
            } else {
                ring_nr.push(dy / len);
                ring_ny.push(-dr / len);
            }
        }

        let step = std::f32::consts::TAU / sides as f32;
        for r_idx in 0..(profile.len() - 1) {
            let (y0, rad0) = profile[r_idx];
            let (y1, rad1) = profile[r_idx + 1];
            let nr0 = ring_nr[r_idx];
            let ny0 = ring_ny[r_idx];
            let nr1 = ring_nr[r_idx + 1];
            let ny1 = ring_ny[r_idx + 1];

            for i in 0..sides {
                let t0 = i as f32 * step;
                let t1 = (i + 1) as f32 * step;
                let (s0, c0) = t0.sin_cos();
                let (s1, c1) = t1.sin_cos();

                let off0 = u.scale(c0 * rx_scale).add(v.scale(s0 * rz_scale));
                let off1 = u.scale(c1 * rx_scale).add(v.scale(s1 * rz_scale));
                let n_dir0 = u.scale(c0 * inv_rx).add(v.scale(s0 * inv_rz)).normalize();
                let n_dir1 = u.scale(c1 * inv_rx).add(v.scale(s1 * inv_rz)).normalize();

                let p0 = center.add(dir.scale(y0)).add(off0.scale(rad0));
                let p1 = center.add(dir.scale(y0)).add(off1.scale(rad0));
                let p2 = center.add(dir.scale(y1)).add(off1.scale(rad1));
                let p3 = center.add(dir.scale(y1)).add(off0.scale(rad1));

                let n0 = n_dir0.scale(nr0).add(dir.scale(ny0)).normalize();
                let n1 = n_dir1.scale(nr0).add(dir.scale(ny0)).normalize();
                let n2 = n_dir1.scale(nr1).add(dir.scale(ny1)).normalize();
                let n3 = n_dir0.scale(nr1).add(dir.scale(ny1)).normalize();

                if rad0 <= 1e-4 {
                    let p_pole = center.add(dir.scale(y0));
                    let n_pole = dir.scale(ny0);
                    self.tri_smooth(p_pole, p2, p3, n_pole, n2, n3, color, material);
                } else if rad1 <= 1e-4 {
                    let p_pole = center.add(dir.scale(y1));
                    let n_pole = dir.scale(ny1);
                    self.tri_smooth(p0, p1, p_pole, n0, n1, n_pole, color, material);
                } else {
                    self.quad_smooth(p0, p1, p2, p3, n0, n1, n2, n3, color, material);
                }
            }
        }
    }

    /// Flat XY disc/halo for soft lantern glows, celestial disc, and guides.
    #[allow(clippy::too_many_arguments)]
    fn disc_xy(
        &mut self,
        center: Vec3,
        rx: f32,
        ry: f32,
        segments: usize,
        inner_color: [f32; 4],
        outer_color: [f32; 4],
        material: [f32; 4],
    ) {
        let step = std::f32::consts::TAU / segments as f32;
        let n = Vec3::Z.to_array();
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let p1 = Vec3::new(center.x + a0.cos() * rx, center.y + a0.sin() * ry, center.z);
            let p2 = Vec3::new(center.x + a1.cos() * rx, center.y + a1.sin() * ry, center.z);
            self.out.push(Vertex3D {
                pos: center.to_array(),
                normal: n,
                color: inner_color,
                material,
            });
            self.out.push(Vertex3D {
                pos: p1.to_array(),
                normal: n,
                color: outer_color,
                material,
            });
            self.out.push(Vertex3D {
                pos: p2.to_array(),
                normal: n,
                color: outer_color,
                material,
            });
        }
    }

    /// Flat XZ elliptical disc for organic onsen pools and soft pond reflections.
    #[allow(clippy::too_many_arguments)]
    fn disc_xz(
        &mut self,
        center: Vec3,
        rx: f32,
        rz: f32,
        segments: usize,
        inner_color: [f32; 4],
        outer_color: [f32; 4],
        material: [f32; 4],
    ) {
        let step = std::f32::consts::TAU / segments as f32;
        let n = Vec3::Y;
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let p1 = Vec3::new(center.x + a0.cos() * rx, center.y, center.z + a0.sin() * rz);
            let p2 = Vec3::new(center.x + a1.cos() * rx, center.y, center.z + a1.sin() * rz);
            self.out.push(Vertex3D {
                pos: center.to_array(),
                normal: n.to_array(),
                color: inner_color,
                material,
            });
            self.out.push(Vertex3D {
                pos: p2.to_array(),
                normal: n.to_array(),
                color: outer_color,
                material,
            });
            self.out.push(Vertex3D {
                pos: p1.to_array(),
                normal: n.to_array(),
                color: outer_color,
                material,
            });
        }
    }

    /// Smooth rounded river-stone boulder dome for organic onsen pool rings and reeds.
    #[allow(clippy::too_many_arguments)]
    fn boulder(
        &mut self,
        center: Vec3,
        rx: f32,
        ry: f32,
        rz: f32,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let profile = [
            (-ry * 0.25, 0.94),
            (ry * 0.10, 1.00),
            (ry * 0.45, 0.90),
            (ry * 0.76, 0.66),
            (ry * 0.94, 0.34),
            (ry, 0.0),
        ];
        self.smooth_lathe_scaled(center, Vec3::Y, &profile, rx, rz, 16, color, material);
    }

    fn lerp_col(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
        let u = t.clamp(0.0, 1.0);
        [
            a[0] + (b[0] - a[0]) * u,
            a[1] + (b[1] - a[1]) * u,
            a[2] + (b[2] - a[2]) * u,
            a[3] + (b[3] - a[3]) * u,
        ]
    }

    /// Smooth multi-segment rounded rolling ukiyo-e ridge curve with interpolated normals.
    #[allow(clippy::too_many_arguments)]
    fn rolling_ridge(
        &mut self,
        x0: f32,
        x1: f32,
        y_base: f32,
        z_plane: f32,
        peak_h: f32,
        skew: f32,
        segs: usize,
        col_lit: [f32; 4],
        col_shade: [f32; 4],
        material: [f32; 4],
    ) {
        let span = (x1 - x0).max(1e-4);
        let ridge_h = |t: f32| -> f32 {
            // Smooth bell-shaped curve with subtle horizontal asymmetry.
            let skewed = t.clamp(0.0, 1.0).powf(skew);
            let s = (skewed * std::f32::consts::PI).sin().max(0.0);
            y_base + peak_h * s.powf(1.35)
        };
        let ridge_normal = |t: f32, is_top: bool| -> [f32; 3] {
            let eps = 0.015;
            let dh_dt = (ridge_h((t + eps).min(1.0)) - ridge_h((t - eps).max(0.0)))
                / (((t + eps).min(1.0) - (t - eps).max(0.0)).max(1e-4));
            let slope_x = dh_dt / span;
            let ny = if is_top { 0.42 } else { 0.16 };
            Vec3::new(-slope_x * 0.52, ny, 0.90).normalize().to_array()
        };

        for i in 0..segs {
            let t0 = i as f32 / segs as f32;
            let t1 = (i + 1) as f32 / segs as f32;
            let xa = x0 + span * t0;
            let xb = x0 + span * t1;
            let ya = ridge_h(t0);
            let yb = ridge_h(t1);

            let ba = Vec3::new(xa, y_base, z_plane);
            let bb = Vec3::new(xb, y_base, z_plane);
            let ta = Vec3::new(xa, ya, z_plane);
            let tb = Vec3::new(xb, yb, z_plane);
            let ca = Self::lerp_col(col_lit, col_shade, t0);
            let cb = Self::lerp_col(col_lit, col_shade, t1);
            let nba = ridge_normal(t0, false);
            let nbb = ridge_normal(t1, false);
            let nta = ridge_normal(t0, true);
            let ntb = ridge_normal(t1, true);

            self.out.push(Vertex3D {
                pos: ba.to_array(),
                normal: nba,
                color: ca,
                material,
            });
            self.out.push(Vertex3D {
                pos: bb.to_array(),
                normal: nbb,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: tb.to_array(),
                normal: ntb,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: ba.to_array(),
                normal: nba,
                color: ca,
                material,
            });
            self.out.push(Vertex3D {
                pos: tb.to_array(),
                normal: ntb,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: ta.to_array(),
                normal: nta,
                color: ca,
                material,
            });
        }
    }

    /// Flat XZ concentric ring for expanding pond water ripples.
    fn ring_xz(
        &mut self,
        center: Vec3,
        r_inner: f32,
        r_outer: f32,
        segments: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let step = std::f32::consts::TAU / segments as f32;
        let n = Vec3::Y;
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = Vec3::new(center.x + c0 * r_inner, center.y, center.z + s0 * r_inner);
            let p1 = Vec3::new(center.x + c0 * r_outer, center.y, center.z + s0 * r_outer);
            let p2 = Vec3::new(center.x + c1 * r_outer, center.y, center.z + s1 * r_outer);
            let p3 = Vec3::new(center.x + c1 * r_inner, center.y, center.z + s1 * r_inner);
            self.tri_n(p0, p2, p1, n, color, material);
            self.tri_n(p0, p3, p2, n, color, material);
        }
    }

    /// Flat XY concentric ring for expanding golden clean-pass air rings.
    #[allow(clippy::too_many_arguments)]
    fn ring_xy(
        &mut self,
        center: Vec3,
        r_inner: f32,
        r_outer: f32,
        segments: usize,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let step = std::f32::consts::TAU / segments as f32;
        let n = Vec3::Z;
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = Vec3::new(center.x + c0 * r_inner, center.y + s0 * r_inner, center.z);
            let p1 = Vec3::new(center.x + c0 * r_outer, center.y + s0 * r_outer, center.z);
            let p2 = Vec3::new(center.x + c1 * r_outer, center.y + s1 * r_outer, center.z);
            let p3 = Vec3::new(center.x + c1 * r_inner, center.y + s1 * r_inner, center.z);
            self.tri_n(p0, p1, p2, n, color, material);
            self.tri_n(p0, p2, p3, n, color, material);
        }
    }

    /// Layered Japanese cedar (*sugi*) or pine (*matsu*) conifer tree grounded at `base.y`.
    #[allow(clippy::too_many_arguments)]
    fn conifer_tree(
        &mut self,
        base: Vec3,
        height: f32,
        radius: f32,
        tiers: usize,
        trunk_c: [f32; 4],
        foliage_dark: [f32; 4],
        foliage_light: [f32; 4],
        fog_weight: f32,
    ) {
        let trunk_top = Vec3::new(base.x, base.y + height * 0.42, base.z);
        self.smooth_prism_segment(
            base,
            trunk_top,
            radius * 0.14,
            radius * 0.08,
            6,
            trunk_c,
            [0.0, fog_weight, MAT_WOOD, 0.0],
        );

        let crown_start_y = base.y + height * 0.24;
        let crown_span = height * 0.76;
        let tier_count = tiers.max(2);
        for t in 0..tier_count {
            let frac = t as f32 / tier_count as f32;
            let y0 = crown_start_y + crown_span * frac * 0.80;
            let y1 = crown_start_y + crown_span * (frac * 0.78 + 0.42).min(1.0);
            let r0 = radius * (1.0 - frac * 0.56);
            let r1 = if t + 1 == tier_count {
                0.02
            } else {
                radius * (1.0 - frac * 0.62) * 0.18
            };
            let tier_c = Self::lerp_col(foliage_dark, foliage_light, frac);
            self.smooth_prism_segment(
                Vec3::new(base.x, y0, base.z),
                Vec3::new(base.x, y1, base.z),
                r0,
                r1,
                7,
                tier_c,
                [0.0, fog_weight, MAT_FOLIAGE, 0.0],
            );
        }
    }

    /// Small Japanese stone lantern (*tōrō*) flanking shrine terraces.
    fn stone_lantern(
        &mut self,
        base: Vec3,
        scale: f32,
        stone_c: [f32; 4],
        glow_c: [f32; 4],
        lantern_glow: f32,
        fog_weight: f32,
    ) {
        let smat = [0.0, fog_weight, MAT_STONE, 0.0];
        let p = base;
        self.box_3d(
            Vec3::new(p.x - 0.18 * scale, p.y - 0.05, p.z - 0.18 * scale),
            Vec3::new(p.x + 0.18 * scale, p.y + 0.14 * scale, p.z + 0.18 * scale),
            stone_c,
            smat,
        );
        self.smooth_prism_segment(
            Vec3::new(p.x, p.y + 0.14 * scale, p.z),
            Vec3::new(p.x, p.y + 0.52 * scale, p.z),
            0.09 * scale,
            0.075 * scale,
            6,
            stone_c,
            smat,
        );
        // Firebox (*hibukuro*).
        let fb_y0 = p.y + 0.52 * scale;
        let fb_y1 = p.y + 0.78 * scale;
        self.box_3d(
            Vec3::new(p.x - 0.13 * scale, fb_y0, p.z - 0.13 * scale),
            Vec3::new(p.x + 0.13 * scale, fb_y1, p.z + 0.13 * scale),
            glow_c,
            [
                (0.28 + lantern_glow * 0.72).min(1.0),
                fog_weight * 0.6,
                MAT_PAPER,
                0.0,
            ],
        );
        // Pyramid roof (*kasa*).
        self.pagoda_roof(
            Vec3::new(p.x, fb_y1 - 0.02 * scale, p.z),
            0.05 * scale,
            0.05 * scale,
            0.28 * scale,
            0.28 * scale,
            0.20 * scale,
            stone_c,
            smat,
        );
    }

    /// Flared pagoda roof tier with upturned corners.
    #[allow(clippy::too_many_arguments)]
    fn pagoda_roof(
        &mut self,
        center: Vec3,
        inner_w: f32,
        inner_d: f32,
        outer_w: f32,
        outer_d: f32,
        height: f32,
        color: [f32; 4],
        material: [f32; 4],
    ) {
        let y_top = center.y + height;
        let y_eave = center.y;
        let lift = height * 0.24;

        let t0 = Vec3::new(center.x - inner_w, y_top, center.z + inner_d);
        let t1 = Vec3::new(center.x + inner_w, y_top, center.z + inner_d);
        let t2 = Vec3::new(center.x + inner_w, y_top, center.z - inner_d);
        let t3 = Vec3::new(center.x - inner_w, y_top, center.z - inner_d);

        let b0 = Vec3::new(center.x - outer_w, y_eave + lift, center.z + outer_d);
        let b1 = Vec3::new(center.x + outer_w, y_eave + lift, center.z + outer_d);
        let b2 = Vec3::new(center.x + outer_w, y_eave + lift, center.z - outer_d);
        let b3 = Vec3::new(center.x - outer_w, y_eave + lift, center.z - outer_d);

        self.quad(b0, b1, t1, t0, color, material);
        self.quad(b1, b2, t2, t1, color, material);
        self.quad(b2, b3, t3, t2, color, material);
        self.quad(b3, b0, t0, t3, color, material);
        // Underside rim for 3/4 view silhouette depth.
        self.quad(b3, b2, b1, b0, color, material);
    }
}

/// Builds the full 5-layer 2.5D Japanese diorama mesh from `WorldSnapshot` + `VisualEffects`.
pub fn build_diorama_mesh(
    snapshot: &WorldSnapshot,
    fx: &VisualEffects,
    rig: &CameraRig,
    ema_markers: &[EmaMarker],
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    mesh.clear();
    let pal = fx.palette();
    let time_s = fx.time_s();

    let vis_min_x = rig.anchor_x - rig.visible_half_w * 2.4 - 6.0;
    let vis_max_x = rig.anchor_x + rig.visible_half_w * 2.4 + 10.0;

    // ---------------------------------------------------------------------
    // LAYER 1 (z = -18..-11): Sky gradient backdrop, celestial sun/moon, stars, Fuji, flocks, clouds
    // ---------------------------------------------------------------------
    build_layer1_sky_and_mountains(snapshot, fx, &pal, time_s, rig, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 2 (z = -10.4..-4.4): Continuous forested valley, cedar/pine clusters, pagodas, tōrō
    // ---------------------------------------------------------------------
    build_layer2_midground(snapshot, fx, &pal, time_s, rig, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 4 (y = 0.0, z = -16.2..+22): Planar-reflective pond water plane & skim ripples
    // ---------------------------------------------------------------------
    build_layer4_water(fx, &pal, vis_min_x, vis_max_x, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 3 (z = -1.5..+1.5): Bamboo, Onsen, Torii, Lanterns, Mist/Rain, Wind Ribbons, Crane
    // ---------------------------------------------------------------------
    build_layer3_gameplay(
        snapshot, fx, &pal, time_s, vis_min_x, vis_max_x, is_srgb, mesh,
    );

    // Wooden *ema* plaques marking personal-best & rival gates in Layer 3.
    build_ema_markers(ema_markers, &pal, time_s, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 5 (z = +2.6..+4.2): Foreground pine boughs & drifting petals/fireflies
    // ---------------------------------------------------------------------
    build_layer5_foreground(fx, &pal, time_s, vis_min_x, vis_max_x, is_srgb, mesh);
}

/// Builds small authentic 3D wooden *ema* cedar plaques hanging on vermilion cords in Layer 3.
fn build_ema_markers(
    markers: &[EmaMarker],
    pal: &DioramaPalette,
    time_s: f32,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    if markers.is_empty() {
        return;
    }
    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
    let cedar_base = hex_to_srgb_rgb(EMA_CEDAR);
    let washi_hi = hex_to_srgb_rgb(WASHI_SURFACE);
    let cedar_rgb = [
        cedar_base[0] * 0.88 + washi_hi[0] * 0.12,
        cedar_base[1] * 0.88 + washi_hi[1] * 0.12,
        cedar_base[2] * 0.88 + washi_hi[2] * 0.12,
    ];
    let roof_c = op.col(hex_to_srgb_rgb(SUMI_INK), 1.0);
    let rim_c = op.col(
        [
            cedar_base[0] * 0.72,
            cedar_base[1] * 0.68,
            cedar_base[2] * 0.62,
        ],
        1.0,
    );
    let cord_c = op.col(pal.torii, 1.0);
    let mat = [0.06, 0.14, MAT_WOOD, 0.0];
    let mat_cord = [0.12, 0.10, MAT_WOOD, 0.0];

    for marker in markers {
        let cx = marker.world_x + ema_sway_x(time_s, marker.gate_index);
        let cy = marker.world_y;
        let z = EMA_Z;
        let hw = 0.72;
        let body_h = 0.46;
        let ridge_h = 0.24;
        let depth = 0.06;
        let y_bot = cy - body_h * 0.5;
        let y_eave = cy + body_h * 0.5;
        let y_peak = y_eave + ridge_h;
        let plaque_c = if marker.is_personal_best {
            op.col(cedar_rgb, 1.0)
        } else {
            op.col(cedar_base, 1.0)
        };

        // Front & back pentagonal cedar plaque face.
        let z_f = z + depth * 0.5;
        let z_b = z - depth * 0.5;
        let bl = Vec3::new(cx - hw, y_bot, z_f);
        let br = Vec3::new(cx + hw, y_bot, z_f);
        let er = Vec3::new(cx + hw, y_eave, z_f);
        let pk = Vec3::new(cx, y_peak, z_f);
        let el = Vec3::new(cx - hw, y_eave, z_f);
        op.quad(bl, br, er, el, plaque_c, mat);
        op.tri(el, er, pk, plaque_c, mat);

        let bbl = Vec3::new(cx - hw, y_bot, z_b);
        let bbr = Vec3::new(cx + hw, y_bot, z_b);
        let ber = Vec3::new(cx + hw, y_eave, z_b);
        let bpk = Vec3::new(cx, y_peak, z_b);
        let bel = Vec3::new(cx - hw, y_eave, z_b);
        op.quad(bbr, bbl, bel, ber, rim_c, mat);
        op.tri(ber, bel, bpk, rim_c, mat);

        // Cedar edge bevels.
        op.quad(bbl, bbr, br, bl, rim_c, mat);
        op.quad(bbr, ber, er, br, rim_c, mat);
        op.quad(bl, el, bel, bbl, rim_c, mat);

        // Subtle dark-wood gabled roof cap overhanging the plaque.
        let overhang = 0.08;
        let cap_h = 0.05;
        op.smooth_prism_segment(
            Vec3::new(cx - hw - overhang, y_eave - 0.02, z),
            Vec3::new(cx, y_peak + cap_h, z),
            0.055,
            0.055,
            10,
            roof_c,
            mat,
        );
        op.smooth_prism_segment(
            Vec3::new(cx + hw + overhang, y_eave - 0.02, z),
            Vec3::new(cx, y_peak + cap_h, z),
            0.055,
            0.055,
            10,
            roof_c,
            mat,
        );

        // Vermilion hanging cord extending cleanly up off-screen (matching hanging lanterns).
        let anchor = Vec3::new(marker.world_x, 18.0, z);
        let hole = Vec3::new(cx, y_peak - 0.02, z);
        op.smooth_prism_segment(anchor, hole, 0.020, 0.020, 10, cord_c, mat_cord);
        op.box_3d(
            Vec3::new(cx - 0.045, y_peak + 0.05, z - 0.045),
            Vec3::new(cx + 0.045, y_peak + 0.12, z + 0.045),
            cord_c,
            mat_cord,
        );
        if marker.is_personal_best {
            // Warm subtle vermilion bottom trim seal on personal-best plaque.
            op.box_3d(
                Vec3::new(cx - hw * 0.85, y_bot + 0.04, z_f + 0.005),
                Vec3::new(cx + hw * 0.85, y_bot + 0.08, z_f + 0.02),
                cord_c,
                mat_cord,
            );
        }

        // Textured cedar face quad inset cleanly inside bevels with upright UVs.
        let z_tex = z_f + 0.008;
        let hw_in = hw - 0.05;
        let y_bot_in = y_bot + 0.05;
        let y_eave_in = y_eave - 0.03;
        let n_front = [0.0, 0.0, 1.0];
        let v_bl = EmaVertex {
            pos: [cx - hw_in, y_bot_in, z_tex],
            normal: n_front,
            uv: [0.0, 1.0],
            fog_weight: 0.14,
        };
        let v_br = EmaVertex {
            pos: [cx + hw_in, y_bot_in, z_tex],
            normal: n_front,
            uv: [1.0, 1.0],
            fog_weight: 0.14,
        };
        let v_er = EmaVertex {
            pos: [cx + hw_in, y_eave_in, z_tex],
            normal: n_front,
            uv: [1.0, 0.0],
            fog_weight: 0.14,
        };
        let v_el = EmaVertex {
            pos: [cx - hw_in, y_eave_in, z_tex],
            normal: n_front,
            uv: [0.0, 0.0],
            fog_weight: 0.14,
        };
        mesh.ema_faces.push(EmaDrawItem {
            label: marker.label.clone(),
            is_personal_best: marker.is_personal_best,
            vertices: [v_bl, v_br, v_er, v_bl, v_er, v_el],
        });
    }
}

fn build_layer1_sky_and_mountains(
    snapshot: &WorldSnapshot,
    fx: &VisualEffects,
    pal: &DioramaPalette,
    time_s: f32,
    rig: &CameraRig,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
    let scroll_x = snapshot.crane.x + fx.parallax_x_offset;
    let bg_z = -18.0;
    let span_x = rig.visible_half_w * 3.8 + 26.0;
    let x0 = rig.anchor_x - span_x;
    let x1 = rig.anchor_x + span_x;

    // Sky gradient backdrop (pure emissive, generous vertical margin for tall portrait viewports).
    let sky_top_c = op.col(pal.sky_top, 1.0);
    let sky_hor_c = op.col(pal.sky_horizon, 1.0);
    op.quad_grad_y(
        Vec3::new(x0, -8.0, bg_z),
        Vec3::new(x1, -8.0, bg_z),
        Vec3::new(x1, 26.0, bg_z),
        Vec3::new(x0, 26.0, bg_z),
        sky_hor_c,
        sky_top_c,
        [1.0, 0.0, MAT_DEFAULT, 0.0],
    );

    // Distant Mt. Fuji — seamless concave volcanic cone with flush scalloped snow cap.
    let mtn_far_c = op.col(pal.mountain_far, 1.0);
    let mtn_mid_c = op.col(pal.mountain_mid, 1.0);
    let snow_c = op.col(pal.snow_cap, 1.0);
    let snow_shade_c = op.col(
        [
            pal.snow_cap[0] * 0.90,
            pal.snow_cap[1] * 0.92,
            pal.snow_cap[2] * 0.95,
        ],
        1.0,
    );

    // Slow parallax anchored to scroll_x for seamless title->run handoff.
    let para_far = scroll_x * 0.08;
    let fuji_span = 48.0;
    let fuji_base = (((rig.anchor_x + para_far) / fuji_span).round()) * fuji_span - para_far;
    for offset in [-1.0, 0.0, 1.0] {
        let cx = fuji_base + offset * fuji_span;
        let z_fuji = -16.4;
        let y_base = -0.8;
        let y_top = 10.4;
        let body_mat = [0.10, 0.52, MAT_TERRAIN, 0.0];
        let snow_mat = [0.22, 0.36, MAT_TERRAIN, 0.0];

        // Multi-segment smooth concave Mt. Fuji profile with interpolated vertex normals.
        let cols = 18usize;
        let rows = 5usize;
        let crater_hw = 1.15;
        let base_hw = 14.0;
        let fuji_half_w = |v: f32| -> f32 {
            // Concave volcanic skirt curve from wide base (v=0) to crater rim (v=1).
            crater_hw + (base_hw - crater_hw) * (1.0 - v).powf(2.15)
        };
        let snow_edge_v = |u: f32| -> f32 {
            // Scalloped natural snowline dipping gently across the cone.
            0.69 + 0.045 * (u * std::f32::consts::PI * 3.0).cos() - 0.03 * (1.0 - u.abs())
        };
        let fuji_pt = |u: f32, v: f32, z_off: f32| -> Vec3 {
            let hw = fuji_half_w(v);
            let crater_dip = if v > 0.99 { -0.16 * (1.0 - u * u) } else { 0.0 };
            Vec3::new(
                cx + u * hw,
                y_base + (y_top - y_base) * v + crater_dip,
                z_fuji + z_off,
            )
        };
        let fuji_n = |u: f32, v: f32| -> [f32; 3] {
            Vec3::new(u * 0.52, 0.22 + (1.0 - v) * 0.16, 0.86)
                .normalize()
                .to_array()
        };

        for r in 0..rows {
            let va = r as f32 / rows as f32;
            let vb = (r + 1) as f32 / rows as f32;
            for c in 0..cols {
                let ua = -1.0 + 2.0 * (c as f32 / cols as f32);
                let ub = -1.0 + 2.0 * ((c + 1) as f32 / cols as f32);
                let u_mid = (ua + ub) * 0.5;
                let sline = snow_edge_v(u_mid);

                let push_quad =
                    |out: &mut Vec<Vertex3D>, u0: f32, u1: f32, v0: f32, v1: f32, is_snow: bool| {
                        let z_off = if is_snow { 0.02 } else { 0.0 };
                        let mat = if is_snow { snow_mat } else { body_mat };
                        let col_a = if is_snow {
                            MeshWriter::lerp_col(snow_c, snow_shade_c, (u0 + 1.0) * 0.5)
                        } else {
                            MeshWriter::lerp_col(mtn_mid_c, mtn_far_c, (u0 + 1.0) * 0.5)
                        };
                        let col_b = if is_snow {
                            MeshWriter::lerp_col(snow_c, snow_shade_c, (u1 + 1.0) * 0.5)
                        } else {
                            MeshWriter::lerp_col(mtn_mid_c, mtn_far_c, (u1 + 1.0) * 0.5)
                        };
                        let p0 = fuji_pt(u0, v0, z_off).to_array();
                        let p1 = fuji_pt(u1, v0, z_off).to_array();
                        let p2 = fuji_pt(u1, v1, z_off).to_array();
                        let p3 = fuji_pt(u0, v1, z_off).to_array();
                        let n0 = fuji_n(u0, v0);
                        let n1 = fuji_n(u1, v0);
                        let n2 = fuji_n(u1, v1);
                        let n3 = fuji_n(u0, v1);
                        out.push(Vertex3D {
                            pos: p0,
                            normal: n0,
                            color: col_a,
                            material: mat,
                        });
                        out.push(Vertex3D {
                            pos: p1,
                            normal: n1,
                            color: col_b,
                            material: mat,
                        });
                        out.push(Vertex3D {
                            pos: p2,
                            normal: n2,
                            color: col_b,
                            material: mat,
                        });
                        out.push(Vertex3D {
                            pos: p0,
                            normal: n0,
                            color: col_a,
                            material: mat,
                        });
                        out.push(Vertex3D {
                            pos: p2,
                            normal: n2,
                            color: col_b,
                            material: mat,
                        });
                        out.push(Vertex3D {
                            pos: p3,
                            normal: n3,
                            color: col_a,
                            material: mat,
                        });
                    };

                if vb <= sline {
                    push_quad(op.out, ua, ub, va, vb, false);
                } else if va >= sline {
                    push_quad(op.out, ua, ub, va, vb, true);
                } else {
                    push_quad(op.out, ua, ub, va, sline, false);
                    push_quad(op.out, ua, ub, sline, vb, true);
                }
            }
        }
    }

    // Layered rolling misty mountain range with smooth ukiyo-e ridge curves (z = -14..-11.6).
    let para_mid = scroll_x * 0.16;
    let range_span = 11.5;
    let r_start = ((x0 + para_mid) / range_span).floor() as i32 - 1;
    let r_end = ((x1 + para_mid) / range_span).ceil() as i32 + 1;
    for idx in r_start..=r_end {
        let bx = idx as f32 * range_span - para_mid;
        let peak_h = 4.3 + ((idx.abs() * 37) % 11) as f32 * 0.34;
        let z_plane = -12.6 - (idx.abs() % 3) as f32 * 0.85;
        let skew = 0.84 + ((idx.abs() * 17) % 5) as f32 * 0.08;
        op.rolling_ridge(
            bx - 3.8,
            bx + range_span + 3.8,
            -0.5,
            z_plane,
            peak_h + 0.5,
            skew,
            14,
            mtn_mid_c,
            mtn_far_c,
            [0.10, 0.52, MAT_TERRAIN, 0.0],
        );
    }

    // Living celestial bodies, twinkling stars, V-formation bird flocks & drifting clouds.
    let cel = celestial_state(fx.phase_progress());
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);

    // Subtle twinkling starfield in upper sky during dusk/night/early dawn.
    if cel.star_visibility > 0.02 {
        let star_para = scroll_x * 0.03;
        let star_tile = 28.0;
        let s_start = ((x0 + star_para) / star_tile).floor() as i32;
        let s_end = ((x1 + star_para) / star_tile).ceil() as i32;
        let star_rgb = [0.99, 0.96, 0.88];
        for tile in s_start..=s_end {
            let base_x = tile as f32 * star_tile - star_para;
            for i in 0..14usize {
                let h1 = ((i * 73 + tile.unsigned_abs() as usize * 31) % 97) as f32 / 97.0;
                let h2 = ((i * 41 + tile.unsigned_abs() as usize * 17) % 89) as f32 / 89.0;
                let sx = base_x + h1 * star_tile;
                let sy = 5.4 + h2 * 8.2;
                let twinkle = 0.55 + 0.45 * (time_s * (1.8 + h1 * 1.9) + i as f32 * 1.7).sin();
                let alpha = cel.star_visibility * twinkle * (0.48 + h2 * 0.42);
                let r = 0.075 + h1 * 0.065;
                tr.disc_xy(
                    Vec3::new(sx, sy, -17.6),
                    r,
                    r,
                    6,
                    tr.col(star_rgb, alpha),
                    tr.col(star_rgb, 0.0),
                    [1.0, 0.0, MAT_DEFAULT, 0.0],
                );
            }
        }
    }

    // Warm sun arc & soft glow.
    if cel.sun_alpha > 0.02 {
        let sun_pos = Vec3::new(
            rig.anchor_x + cel.sun_offset[0] * 11.5,
            2.6 + cel.sun_offset[1] * 7.4,
            -17.2,
        );
        let halo_inner = tr.col(
            pal.light,
            (0.28 + cel.god_ray_strength * 0.14) * cel.sun_alpha,
        );
        let halo_outer = tr.col(pal.light, 0.0);
        tr.disc_xy(
            sun_pos,
            4.8,
            4.8,
            20,
            halo_inner,
            halo_outer,
            [1.0, 0.0, MAT_DEFAULT, 0.0],
        );
        let disc_col = tr.col(pal.light, 0.90 * cel.sun_alpha);
        tr.disc_xy(
            Vec3::new(sun_pos.x, sun_pos.y, -17.0),
            1.42,
            1.42,
            22,
            disc_col,
            disc_col,
            [1.0, 0.0, MAT_DEFAULT, 0.0],
        );
    }

    // Pale warm-ivory moon arc & soft halo.
    if cel.moon_alpha > 0.02 {
        let moon_rgb = [0.97, 0.95, 0.89];
        let moon_pos = Vec3::new(
            rig.anchor_x + cel.moon_offset[0] * 10.5,
            2.8 + cel.moon_offset[1] * 7.2,
            -17.2,
        );
        let halo_inner = tr.col(moon_rgb, 0.30 * cel.moon_alpha);
        let halo_outer = tr.col(moon_rgb, 0.0);
        tr.disc_xy(
            moon_pos,
            3.8,
            3.8,
            18,
            halo_inner,
            halo_outer,
            [1.0, 0.0, MAT_DEFAULT, 0.0],
        );
        let disc_col = tr.col(moon_rgb, 0.92 * cel.moon_alpha);
        tr.disc_xy(
            Vec3::new(moon_pos.x, moon_pos.y, -17.0),
            1.08,
            1.08,
            20,
            disc_col,
            disc_col,
            [1.0, 0.0, MAT_DEFAULT, 0.0],
        );
    }

    // Distant V-formation bird flocks gently gliding/flapping across the valley horizon.
    let flock_rgb = [
        pal.pagoda_roof[0] * 0.65,
        pal.pagoda_roof[1] * 0.65,
        pal.pagoda_roof[2] * 0.65,
    ];
    let flock_col = tr.col(flock_rgb, (0.58 - pal.night_factor * 0.32).max(0.18));
    let flock_span = 36.0;
    let flock_para = scroll_x * 0.14 - time_s * 0.62;
    let f_start = ((x0 + flock_para) / flock_span).floor() as i32;
    let f_end = ((x1 + flock_para) / flock_span).ceil() as i32;
    for f_idx in f_start..=f_end {
        let fx_base = f_idx as f32 * flock_span - flock_para;
        let fy_base = 6.2 + (f_idx.abs() % 3) as f32 * 1.15;
        let fz = -14.2;
        let count = 5usize;
        for b in 0..count {
            let slot = b as f32 - 2.0;
            let bx = fx_base - slot.abs() * 0.58;
            let by = fy_base + slot * 0.24 + (time_s * 0.8 + b as f32).sin() * 0.08;
            let flap = (time_s * 4.4 + b as f32 * 1.1 + f_idx as f32).sin() * 0.10;
            let tip_l = Vec3::new(bx - 0.22, by + 0.09 + flap, fz);
            let tip_r = Vec3::new(bx + 0.22, by + 0.09 + flap, fz);
            let center = Vec3::new(bx, by, fz);
            let keel = Vec3::new(bx, by - 0.055, fz);
            tr.tri(
                center,
                tip_l,
                keel,
                flock_col,
                [0.4, 0.45, MAT_DEFAULT, 0.0],
            );
            tr.tri(
                center,
                keel,
                tip_r,
                flock_col,
                [0.4, 0.45, MAT_DEFAULT, 0.0],
            );
        }
    }

    // Drifting soft cloud ribbons across Layer 1.
    let cloud_para = scroll_x * 0.12 + time_s * 0.18;
    let cloud_span = 14.0;
    let c_start = ((x0 + cloud_para) / cloud_span).floor() as i32 - 1;
    let c_end = ((x1 + cloud_para) / cloud_span).ceil() as i32 + 1;
    let cloud_col = tr.col(pal.cloud, 0.44 - pal.night_factor * 0.18);
    for idx in c_start..=c_end {
        let cx = idx as f32 * cloud_span - cloud_para;
        let cy = 6.8 + ((idx.abs() * 19) % 7) as f32 * 0.55;
        let cz = -13.4 + (idx.abs() % 3) as f32 * 0.7;
        let w = 2.8 + (idx.abs() % 4) as f32 * 0.65;
        tr.disc_xy(
            Vec3::new(cx, cy, cz),
            w,
            0.52,
            12,
            cloud_col,
            tr.col(pal.cloud, 0.0),
            [0.85, 0.15, MAT_DEFAULT, 0.0],
        );
        tr.disc_xy(
            Vec3::new(cx + w * 0.35, cy + 0.36, cz + 0.05),
            w * 0.58,
            0.44,
            10,
            cloud_col,
            tr.col(pal.cloud, 0.0),
            [0.85, 0.15, MAT_DEFAULT, 0.0],
        );
    }
}

fn build_layer2_midground(
    snapshot: &WorldSnapshot,
    fx: &VisualEffects,
    pal: &DioramaPalette,
    time_s: f32,
    rig: &CameraRig,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let scroll_x = snapshot.crane.x + fx.parallax_x_offset;
    let span_x = rig.visible_half_w * 2.8 + 14.0;
    let x0 = rig.anchor_x - span_x;
    let x1 = rig.anchor_x + span_x;

    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
    let hill_c = op.col(pal.hillside, 1.0);
    let hill_shade_c = op.col(
        [
            pal.hillside[0] * 0.88,
            pal.hillside[1] * 0.90,
            pal.hillside[2] * 0.92,
        ],
        1.0,
    );
    let shoreline_c = op.col(
        [
            pal.hillside[0] * 0.78,
            pal.hillside[1] * 0.84,
            pal.hillside[2] * 0.76,
        ],
        1.0,
    );
    let trunk_c = op.col(
        [
            pal.cedar[0] * 0.56,
            pal.cedar[1] * 0.48,
            pal.cedar[2] * 0.42,
        ],
        1.0,
    );
    let sugi_dark_c = op.col(pal.pine_fg, 1.0);
    let sugi_light_c = op.col(pal.bamboo, 1.0);
    let matsu_light_c = op.col(pal.bamboo_leaf, 1.0);
    let wall_c = op.col(pal.pagoda_wall, 1.0);
    let roof_c = op.col(pal.pagoda_roof, 1.0);
    let torii_c = op.col(pal.torii_shadow, 1.0);
    let stone_c = op.col(pal.stone, 1.0);
    let window_c = op.col(pal.light, 1.0);

    // Continuous back rolling hills (z = -10.4..-9.4).
    let para_hill = scroll_x * 0.34;
    let hill_span = 9.8;
    let h_start = ((x0 + para_hill) / hill_span).floor() as i32 - 1;
    let h_end = ((x1 + para_hill) / hill_span).ceil() as i32 + 1;
    for idx in h_start..=h_end {
        let bx = idx as f32 * hill_span - para_hill;
        let peak_h = 2.2 + ((idx.abs() * 23) % 8) as f32 * 0.30;
        let z_plane = -10.2 + (idx.abs() % 2) as f32 * 0.65;
        let skew = 0.82 + ((idx.abs() * 13) % 5) as f32 * 0.09;
        op.rolling_ridge(
            bx - 2.8,
            bx + hill_span + 2.8,
            -0.45,
            z_plane,
            peak_h + 0.45,
            skew,
            14,
            hill_c,
            hill_shade_c,
            [0.0, 0.38, MAT_TERRAIN, 0.0],
        );
    }

    // Continuous undulating mossy forested shoreline embankment grounded cleanly below WATER_Y.
    let para_bank = scroll_x * 0.42;
    let bank_span = 7.6;
    let b_start = ((x0 + para_bank) / bank_span).floor() as i32 - 1;
    let b_end = ((x1 + para_bank) / bank_span).ceil() as i32 + 1;
    for idx in b_start..=b_end {
        let bx = idx as f32 * bank_span - para_bank;
        let peak_h = 0.95 + ((idx.abs() * 19) % 5) as f32 * 0.22;
        let z_plane = -5.2 - (idx.abs() % 2) as f32 * 0.9;
        let skew = 0.88 + ((idx.abs() * 11) % 4) as f32 * 0.08;
        op.rolling_ridge(
            bx - 2.4,
            bx + bank_span + 2.4,
            -0.45,
            z_plane,
            peak_h + 0.45,
            skew,
            10,
            shoreline_c,
            hill_shade_c,
            [0.0, 0.30, MAT_TERRAIN, 0.0],
        );

        // Soft clusters of tiered Japanese cedar (*sugi*) and pine (*matsu*) trees.
        let t1_x = bx + 1.4;
        let t1_h = 2.6 + ((idx.abs() * 29) % 4) as f32 * 0.45;
        let t1_light = if idx % 2 == 0 {
            sugi_light_c
        } else {
            matsu_light_c
        };
        op.conifer_tree(
            Vec3::new(t1_x, 0.05, -6.9 - (idx.abs() % 3) as f32 * 0.45),
            t1_h,
            0.78,
            3,
            trunk_c,
            sugi_dark_c,
            t1_light,
            0.34,
        );
        let t2_x = bx + 4.4;
        let t2_h = 2.2 + ((idx.abs() * 17) % 5) as f32 * 0.32;
        op.conifer_tree(
            Vec3::new(t2_x, 0.0, -7.4 - (idx.abs() % 2) as f32 * 0.65),
            t2_h,
            0.70,
            3,
            trunk_c,
            sugi_dark_c,
            sugi_light_c,
            0.36,
        );
    }

    // Tiered Japanese pagodas & shrine pavilions on mossy stone terraces flanked by cedars & tōrō.
    let para_arch = para_bank;
    let arch_span = 18.0;
    let a_start = ((x0 + para_arch) / arch_span).floor() as i32 - 1;
    let a_end = ((x1 + para_arch) / arch_span).ceil() as i32 + 1;
    for idx in a_start..=a_end {
        let bx = idx as f32 * arch_span - para_arch;
        let z = -5.6 - (idx.abs() % 2) as f32 * 0.5;
        if idx % 2 == 0 {
            let y = 1.1;
            op.box_3d(
                Vec3::new(bx - 1.48, -0.42, z - 1.15),
                Vec3::new(bx + 1.48, y + 0.02, z + 1.15),
                stone_c,
                [0.0, 0.30, MAT_STONE, 0.0],
            );
            // Flanking cedar trees & tōrō stone lanterns.
            op.conifer_tree(
                Vec3::new(bx - 2.15, -0.1, z - 0.35),
                3.4,
                0.86,
                4,
                trunk_c,
                sugi_dark_c,
                sugi_light_c,
                0.30,
            );
            op.conifer_tree(
                Vec3::new(bx + 2.25, -0.1, z - 0.45),
                3.0,
                0.80,
                3,
                trunk_c,
                sugi_dark_c,
                matsu_light_c,
                0.30,
            );
            op.stone_lantern(
                Vec3::new(bx - 1.18, y + 0.02, z + 0.85),
                0.85,
                stone_c,
                window_c,
                pal.lantern_glow,
                0.28,
            );
            op.stone_lantern(
                Vec3::new(bx + 1.18, y + 0.02, z + 0.85),
                0.85,
                stone_c,
                window_c,
                pal.lantern_glow,
                0.28,
            );

            // 3-tier Japanese pagoda with upturned overhanging eaves & sōrin spire.
            let tiers = 3;
            let mut cur_y = y;
            for t in 0..tiers {
                let s = 1.0 - t as f32 * 0.22;
                let w = 0.72 * s;
                let h = 0.92 * s;
                op.box_3d(
                    Vec3::new(bx - w, cur_y, z - w),
                    Vec3::new(bx + w, cur_y + h, z + w),
                    wall_c,
                    [0.0, 0.28, MAT_WOOD, 0.0],
                );
                if pal.night_factor > 0.10 {
                    op.box_3d(
                        Vec3::new(bx - w * 0.42, cur_y + h * 0.25, z + w + 0.01),
                        Vec3::new(bx + w * 0.42, cur_y + h * 0.72, z + w + 0.04),
                        window_c,
                        [0.85 * pal.night_factor, 0.20, MAT_PAPER, 0.0],
                    );
                }
                op.box_3d(
                    Vec3::new(bx - w * 1.18, cur_y, z - w * 1.18),
                    Vec3::new(bx + w * 1.18, cur_y + 0.14, z + w * 1.18),
                    torii_c,
                    [0.0, 0.28, MAT_WOOD, 0.0],
                );
                op.pagoda_roof(
                    Vec3::new(bx, cur_y + h - 0.06, z),
                    w * 0.85,
                    w * 0.85,
                    w * 1.72,
                    w * 1.72,
                    0.44 * s,
                    roof_c,
                    [0.0, 0.28, MAT_WOOD, 0.0],
                );
                cur_y += h + 0.24 * s;
            }
            op.smooth_prism_segment(
                Vec3::new(bx, cur_y, z),
                Vec3::new(bx, cur_y + 1.05, z),
                0.08,
                0.02,
                16,
                roof_c,
                [0.0, 0.28, MAT_WOOD, 0.0],
            );
        } else {
            let y = 0.9;
            op.box_3d(
                Vec3::new(bx - 1.56, -0.42, z - 1.02),
                Vec3::new(bx + 1.56, y + 0.04, z + 1.02),
                stone_c,
                [0.0, 0.30, MAT_STONE, 0.0],
            );
            op.conifer_tree(
                Vec3::new(bx - 2.35, -0.1, z - 0.25),
                2.8,
                0.78,
                3,
                trunk_c,
                sugi_dark_c,
                matsu_light_c,
                0.30,
            );
            op.stone_lantern(
                Vec3::new(bx + 1.24, y + 0.04, z + 0.72),
                0.78,
                stone_c,
                window_c,
                pal.lantern_glow,
                0.28,
            );
            op.box_3d(
                Vec3::new(bx - 1.15, y, z - 0.8),
                Vec3::new(bx + 1.15, y + 0.95, z + 0.8),
                wall_c,
                [0.0, 0.30, MAT_WOOD, 0.0],
            );
            op.box_3d(
                Vec3::new(bx - 0.9, y + 0.85, z + 0.8),
                Vec3::new(bx + 0.9, y + 1.02, z + 0.88),
                torii_c,
                [0.0, 0.30, MAT_WOOD, 0.0],
            );
            op.pagoda_roof(
                Vec3::new(bx, y + 0.88, z),
                0.95,
                0.65,
                1.75,
                1.25,
                0.68,
                roof_c,
                [0.0, 0.30, MAT_WOOD, 0.0],
            );
        }
    }

    // Soft translucent valley fog strips gliding across Layer 2.
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
    let drift = (time_s * 0.25).sin() * 1.1;
    let fog_low = tr.col(pal.fog, 0.34);
    let fog_high = tr.col(pal.fog, 0.0);
    tr.quad_grad_y(
        Vec3::new(x0, 0.0, -5.0),
        Vec3::new(x1, 0.0, -5.0),
        Vec3::new(x1, 2.7 + drift * 0.15, -5.0),
        Vec3::new(x0, 2.7 + drift * 0.15, -5.0),
        fog_low,
        fog_high,
        [0.75, 0.10, MAT_DEFAULT, 0.0],
    );
    tr.quad_grad_y(
        Vec3::new(x0 + drift, 0.0, -8.5),
        Vec3::new(x1 + drift, 0.0, -8.5),
        Vec3::new(x1 + drift, 3.8, -8.5),
        Vec3::new(x0 + drift, 3.8, -8.5),
        tr.col(pal.fog, 0.28),
        fog_high,
        [0.75, 0.10, MAT_DEFAULT, 0.0],
    );
}

fn build_layer4_water(
    fx: &VisualEffects,
    pal: &DioramaPalette,
    vis_min_x: f32,
    vis_max_x: f32,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let w_writer = MeshWriter::new(&mut mesh.water, is_srgb);
    let shallow_c = w_writer.col(pal.water_shallow, 1.0);
    let deep_c = w_writer.col(pal.water_deep, 1.0);

    // Planar-reflective pond plane pushed into `mesh.water` (excluded from reflection pass).
    let n = Vec3::Y.to_array();
    let mat = [0.05, 0.42, MAT_WATER, 0.0];
    let p0 = Vec3::new(vis_min_x, WATER_Y, 22.0);
    let p1 = Vec3::new(vis_max_x, WATER_Y, 22.0);
    let p2 = Vec3::new(vis_max_x, WATER_Y, -16.2);
    let p3 = Vec3::new(vis_min_x, WATER_Y, -16.2);

    w_writer.out.push(Vertex3D {
        pos: p0.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    w_writer.out.push(Vertex3D {
        pos: p1.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    w_writer.out.push(Vertex3D {
        pos: p2.to_array(),
        normal: n,
        color: shallow_c,
        material: mat,
    });
    w_writer.out.push(Vertex3D {
        pos: p0.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    w_writer.out.push(Vertex3D {
        pos: p2.to_array(),
        normal: n,
        color: shallow_c,
        material: mat,
    });
    w_writer.out.push(Vertex3D {
        pos: p3.to_array(),
        normal: n,
        color: shallow_c,
        material: mat,
    });

    // Expanding translucent concentric skim ripples on water surface.
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
    for ripple in &fx.ripples {
        let t = (ripple.age / ripple.max_age).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * 0.62;
        let radius = 0.25 + t * 2.05;
        let ring_c = tr.col(pal.water_foam, alpha);
        tr.ring_xz(
            Vec3::new(ripple.x, WATER_Y + 0.025, ripple.z),
            radius,
            radius + 0.08 + t * 0.04,
            18,
            ring_c,
            [0.85, 0.08, MAT_DEFAULT, 0.0],
        );
        if t > 0.22 {
            let inner_r = radius * 0.56;
            tr.ring_xz(
                Vec3::new(ripple.x, WATER_Y + 0.028, ripple.z),
                inner_r,
                inner_r + 0.055,
                16,
                tr.col(pal.light, alpha * 0.65),
                [0.85, 0.08, MAT_DEFAULT, 0.0],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_layer3_gameplay(
    snapshot: &WorldSnapshot,
    fx: &VisualEffects,
    pal: &DioramaPalette,
    time_s: f32,
    vis_min_x: f32,
    vis_max_x: f32,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    // 1. Bamboo Groves (3D hexagonal segmented stalks bending smoothly with sway_angle).
    {
        let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
        let stalk_c = op.col(pal.bamboo, 1.0);
        let node_c = op.col(pal.bamboo_leaf, 1.0);
        for bamboo in &snapshot.bamboos {
            if bamboo.x < vis_min_x - 2.0 || bamboo.x > vis_max_x + 2.0 {
                continue;
            }
            let z = if bamboo.id % 2 == 0 { -0.55 } else { 0.48 };
            let segs = 6usize;
            let seg_len = bamboo.height / segs as f32;
            let mut cur = Vec3::new(bamboo.x, WATER_Y, z);
            for i in 0..segs {
                let t = (i + 1) as f32 / segs as f32;
                let angle = bamboo.sway_angle * (t * t);
                let next = Vec3::new(
                    cur.x + angle.sin() * seg_len,
                    cur.y + angle.cos() * seg_len,
                    z,
                );
                let r0 = 0.095 - 0.032 * (i as f32 / segs as f32);
                let r1 = 0.095 - 0.032 * t;
                op.smooth_prism_segment(
                    cur,
                    next,
                    r0,
                    r1,
                    16,
                    stalk_c,
                    [0.0, 0.14, MAT_FOLIAGE, 0.0],
                );
                // Bamboo joint node ring.
                op.smooth_prism_segment(
                    next.add(Vec3::new(0.0, -0.02, 0.0)),
                    next.add(Vec3::new(0.0, 0.03, 0.0)),
                    r1 * 1.24,
                    r1 * 1.18,
                    16,
                    node_c,
                    [0.0, 0.14, MAT_FOLIAGE, 0.0],
                );
                // Faceted leaf tufts on upper segments.
                if i >= 3 {
                    let side = if (i + bamboo.id as usize).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let tip = Vec3::new(next.x + side * 0.62, next.y + 0.24, z + 0.12 * side);
                    let edge = Vec3::new(next.x + side * 0.26, next.y - 0.10, z - 0.10 * side);
                    op.tri(next, tip, edge, node_c, [0.05, 0.14, MAT_FOLIAGE, 0.0]);
                    op.tri(next, edge, tip, node_c, [0.05, 0.14, MAT_FOLIAGE, 0.0]);
                }
                cur = next;
            }
        }
    }

    // 2. Onsen Hot Springs (organic river-stone boulder ring + oval steaming pool).
    for onsen in &snapshot.onsens {
        let x0 = onsen.x;
        let x1 = onsen.x + onsen.width;
        if x1 < vis_min_x - 2.0 || x0 > vis_max_x + 2.0 {
            continue;
        }
        let cx = (x0 + x1) * 0.5;
        let rx = (onsen.width * 0.52).max(1.1);
        let rz = 0.92;
        {
            let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
            let stone_c = op.col(pal.stone, 1.0);
            let stone_alt_c = op.col(
                [
                    pal.stone[0] * 0.88,
                    pal.stone[1] * 0.89,
                    pal.stone[2] * 0.92,
                ],
                1.0,
            );
            let cedar_c = op.col(pal.cedar, 1.0);
            let pool_c = op.col(pal.light, 0.96);

            // Oval cedar apron & warm steaming thermal pool inset (stays in opaque with MAT_DEFAULT).
            op.disc_xz(
                Vec3::new(cx, WATER_Y + 0.11, 0.0),
                rx * 1.06,
                rz * 1.06,
                16,
                cedar_c,
                cedar_c,
                [0.0, 0.12, MAT_WOOD, 0.0],
            );
            op.disc_xz(
                Vec3::new(cx, WATER_Y + 0.15, 0.0),
                rx * 0.92,
                rz * 0.88,
                16,
                pool_c,
                pool_c,
                [0.42, 0.08, MAT_DEFAULT, 0.0],
            );

            // Organic ring of rounded river-stone boulders encircling the oval pool.
            let count = 14usize;
            for i in 0..count {
                let ang =
                    (i as f32 / count as f32) * std::f32::consts::TAU + (onsen.id as f32 * 0.31);
                let jitter = ((i * 37 + onsen.id as usize * 13) % 7) as f32 / 6.0;
                let px = cx + ang.cos() * (rx * (0.98 + jitter * 0.10));
                let pz = ang.sin() * (rz * (0.98 + jitter * 0.10));
                let brx = 0.24 + jitter * 0.12;
                let bry = 0.20 + (1.0 - jitter) * 0.11;
                let brz = 0.22 + jitter * 0.10;
                let col = if i % 2 == 0 { stone_c } else { stone_alt_c };
                op.boulder(
                    Vec3::new(px, WATER_Y + 0.06, pz),
                    brx,
                    bry,
                    brz,
                    col,
                    [0.0, 0.12, MAT_STONE, 0.0],
                );
            }
        }
        {
            let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
            let steam_fade = tr.col(pal.light, 0.0);
            for i in 0..6 {
                let phase = (time_s * 0.55 + onsen.id as f32 * 0.7 + i as f32 * 0.19).fract();
                let frac = (i as f32 + 0.5) / 6.0;
                let cx = x0 + onsen.width * frac + (time_s * 1.1 + i as f32).sin() * 0.22;
                let cy = WATER_Y + 0.5 + phase * 6.0;
                let cz = ((i as f32 * 1.7).sin()) * 0.45;
                let radius = 0.55 + phase * 0.65;
                let alpha = (1.0 - phase) * 0.34;
                tr.disc_xy(
                    Vec3::new(cx, cy, cz),
                    radius,
                    radius * 0.68,
                    12,
                    tr.col(pal.light, alpha),
                    steam_fade,
                    [0.9, 0.08, MAT_DEFAULT, 0.0],
                );
            }
        }
    }

    // 3. 3D Vermilion Torii Gates aligned cleanly to `kaze-core` gate gap coordinates!
    {
        let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
        let torii_c = op.col(pal.torii, 1.0);
        let cap_c = op.col(pal.torii_cap, 1.0);
        let stone_c = op.col(pal.stone, 1.0);
        let z_front = 0.85;
        let z_back = -0.85;
        let hw = GATE_PILLAR_HALF_W;

        for gate in &snapshot.gates {
            if gate.x < vis_min_x - 2.5 || gate.x > vis_max_x + 2.5 {
                continue;
            }
            let gap_top = gate.gap_center_y + gate.gap_half_height;
            let gap_bottom = gate.gap_center_y - gate.gap_half_height;

            // Twin 16-sided smooth tapered cylindrical vermilion pillars forming an authentic 3D Torii arch.
            if gap_bottom > WATER_Y {
                for z in [z_back, z_front] {
                    // Rounded stone base plinth (*kamebara*).
                    op.smooth_prism_segment(
                        Vec3::new(gate.x, WATER_Y - 0.04, z),
                        Vec3::new(gate.x, WATER_Y + 0.38, z),
                        hw * 1.18,
                        hw * 1.02,
                        16,
                        stone_c,
                        [0.0, 0.14, MAT_STONE, 0.0],
                    );
                    op.smooth_prism_segment(
                        Vec3::new(gate.x, WATER_Y + 0.34, z),
                        Vec3::new(gate.x, gap_bottom - 0.22, z),
                        hw * 0.90,
                        hw * 0.78,
                        16,
                        torii_c,
                        [0.0, 0.12, MAT_WOOD, 0.0],
                    );
                }
                // Lower cross-sill with dark trim seated cleanly proud on top (no coplanar z-fighting).
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.14, gap_bottom - 0.24, z_back - 0.26),
                    Vec3::new(gate.x + hw + 0.14, gap_bottom - 0.07, z_front + 0.26),
                    torii_c,
                    [0.0, 0.12, MAT_WOOD, 0.0],
                );
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.18, gap_bottom - 0.07, z_back - 0.30),
                    Vec3::new(gate.x + hw + 0.18, gap_bottom, z_front + 0.30),
                    cap_c,
                    [0.0, 0.12, MAT_WOOD, 0.0],
                );
            }

            if gap_top < CEILING_Y {
                // Upper frame: twin 16-sided smooth tapered pillars rising to a gracefully curved upturned kasagi.
                let beam_top_y = (CEILING_Y + 0.35).max(gap_top + 1.05);
                for z in [z_back, z_front] {
                    op.smooth_prism_segment(
                        Vec3::new(gate.x, gap_top + 0.20, z),
                        Vec3::new(gate.x, beam_top_y - 0.12, z),
                        hw * 0.84,
                        hw * 0.74,
                        16,
                        torii_c,
                        [0.0, 0.12, MAT_WOOD, 0.0],
                    );
                }
                // Lower edge marker beam with dark trim seated cleanly proud underneath (no coplanar z-fighting).
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.26, gap_top, z_back - 0.36),
                    Vec3::new(gate.x + hw + 0.26, gap_top + 0.07, z_front + 0.36),
                    cap_c,
                    [0.0, 0.12, MAT_WOOD, 0.0],
                );
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.24, gap_top + 0.07, z_back - 0.34),
                    Vec3::new(gate.x + hw + 0.24, gap_top + 0.22, z_front + 0.34),
                    torii_c,
                    [0.0, 0.12, MAT_WOOD, 0.0],
                );
                // Gracefully arched upturned multi-segment *kasagi* & dark *shimaki* cap with smooth normals & beveled ends.
                let segs = 12usize;
                let span_z = (z_front + 0.86) - (z_back - 0.86);
                let z0 = z_back - 0.86;
                let hw_k = hw + 0.44;
                let arch_lift = |t: f32| -> f32 {
                    let u = t * 2.0 - 1.0;
                    u * u * u.abs() * 0.06 + u * u * 0.28
                };
                let arch_slope_n = |t: f32, sign_y: f32| -> Vec3 {
                    let eps = 0.02;
                    let dl = arch_lift((t + eps).min(1.0)) - arch_lift((t - eps).max(0.0));
                    let dz = (((t + eps).min(1.0) - (t - eps).max(0.0)).max(1e-4)) * span_z;
                    Vec3::new(0.0, sign_y, -sign_y * (dl / dz)).normalize()
                };
                let mat_t = [0.0, 0.12, MAT_WOOD, 0.0];
                for s in 0..segs {
                    let t0 = s as f32 / segs as f32;
                    let t1 = (s + 1) as f32 / segs as f32;
                    let u0 = (t0 * 2.0 - 1.0).abs();
                    let u1 = (t1 * 2.0 - 1.0).abs();
                    let lift0 = arch_lift(t0);
                    let lift1 = arch_lift(t1);
                    let za = z0 + span_z * t0;
                    let zb = z0 + span_z * t1;
                    let ya = beam_top_y - 0.18 + lift0;
                    let yb = beam_top_y - 0.18 + lift1;
                    let xm0 = gate.x - hw_k;
                    let xm1 = gate.x + hw_k;
                    let h_beam0 = 0.24 - (u0.powf(4.0)) * 0.04;
                    let h_beam1 = 0.24 - (u1.powf(4.0)) * 0.04;
                    let h_cap0 = 0.14 - (u0.powf(4.0)) * 0.03;
                    let h_cap1 = 0.14 - (u1.powf(4.0)) * 0.03;

                    // Vermilion kasagi segment with smooth arch-following normals.
                    let a00 = Vec3::new(xm0, ya, za);
                    let a10 = Vec3::new(xm1, ya, za);
                    let a11 = Vec3::new(xm1, ya + h_beam0, za);
                    let a01 = Vec3::new(xm0, ya + h_beam0, za);
                    let b00 = Vec3::new(xm0, yb, zb);
                    let b10 = Vec3::new(xm1, yb, zb);
                    let b11 = Vec3::new(xm1, yb + h_beam1, zb);
                    let b01 = Vec3::new(xm0, yb + h_beam1, zb);
                    let nb_a = arch_slope_n(t0, -1.0);
                    let nb_b = arch_slope_n(t1, -1.0);
                    op.quad(a00, b00, b01, a01, torii_c, mat_t);
                    op.quad(b10, a10, a11, b11, torii_c, mat_t);
                    op.quad_smooth(a00, a10, b10, b00, nb_a, nb_a, nb_b, nb_b, torii_c, mat_t);
                    if s == 0 {
                        op.quad(a10, a00, a01, a11, torii_c, mat_t);
                    }
                    if s + 1 == segs {
                        op.quad(b00, b10, b11, b01, torii_c, mat_t);
                    }

                    // Dark curved shimaki crown resting seamlessly on top with smooth upturned normals.
                    let c_pad = 0.06;
                    let c00 = Vec3::new(xm0 - c_pad, ya + h_beam0, za);
                    let c10 = Vec3::new(xm1 + c_pad, ya + h_beam0, za);
                    let c11 = Vec3::new(xm1 + c_pad, ya + h_beam0 + h_cap0, za);
                    let c01 = Vec3::new(xm0 - c_pad, ya + h_beam0 + h_cap0, za);
                    let d00 = Vec3::new(xm0 - c_pad, yb + h_beam1, zb);
                    let d10 = Vec3::new(xm1 + c_pad, yb + h_beam1, zb);
                    let d11 = Vec3::new(xm1 + c_pad, yb + h_beam1 + h_cap1, zb);
                    let d01 = Vec3::new(xm0 - c_pad, yb + h_beam1 + h_cap1, zb);
                    let nt_a = arch_slope_n(t0, 1.0);
                    let nt_b = arch_slope_n(t1, 1.0);
                    op.quad(c00, d00, d01, c01, cap_c, mat_t);
                    op.quad(d10, c10, c11, d11, cap_c, mat_t);
                    op.quad_smooth(c01, d01, d11, c11, nt_a, nt_b, nt_b, nt_a, cap_c, mat_t);
                    if s == 0 {
                        // Softly beveled end cap facing -Z.
                        let bevel_z = za - 0.07;
                        let e00 = Vec3::new(xm0 - c_pad * 0.4, ya + h_beam0 + 0.02, bevel_z);
                        let e10 = Vec3::new(xm1 + c_pad * 0.4, ya + h_beam0 + 0.02, bevel_z);
                        let e11 =
                            Vec3::new(xm1 + c_pad * 0.4, ya + h_beam0 + h_cap0 - 0.02, bevel_z);
                        let e01 =
                            Vec3::new(xm0 - c_pad * 0.4, ya + h_beam0 + h_cap0 - 0.02, bevel_z);
                        op.quad(c10, c00, e00, e10, cap_c, mat_t);
                        op.quad(c01, c11, e11, e01, cap_c, mat_t);
                        op.quad(c00, c01, e01, e00, cap_c, mat_t);
                        op.quad(c11, c10, e10, e11, cap_c, mat_t);
                        op.quad(e10, e00, e01, e11, cap_c, mat_t);
                    }
                    if s + 1 == segs {
                        // Softly beveled end cap facing +Z.
                        let bevel_z = zb + 0.07;
                        let e00 = Vec3::new(xm0 - c_pad * 0.4, yb + h_beam1 + 0.02, bevel_z);
                        let e10 = Vec3::new(xm1 + c_pad * 0.4, yb + h_beam1 + 0.02, bevel_z);
                        let e11 =
                            Vec3::new(xm1 + c_pad * 0.4, yb + h_beam1 + h_cap1 - 0.02, bevel_z);
                        let e01 =
                            Vec3::new(xm0 - c_pad * 0.4, yb + h_beam1 + h_cap1 - 0.02, bevel_z);
                        op.quad(d00, d10, e10, e00, cap_c, mat_t);
                        op.quad(d11, d01, e01, e11, cap_c, mat_t);
                        op.quad(d01, d00, e00, e01, cap_c, mat_t);
                        op.quad(d10, d11, e11, e10, cap_c, mat_t);
                        op.quad(e00, e10, e11, e01, cap_c, mat_t);
                    }
                }
            }
        }
    }

    // Subtle waterline contact foam collars beneath Torii pillars (real planar reflection handles water mirroring).
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        let z_front = 0.85;
        let z_back = -0.85;
        let hw = GATE_PILLAR_HALF_W;
        for gate in &snapshot.gates {
            if gate.x < vis_min_x - 2.5 || gate.x > vis_max_x + 2.5 {
                continue;
            }
            let gap_bottom = gate.gap_center_y - gate.gap_half_height;
            if gap_bottom > WATER_Y {
                let foam_c = tr.col(pal.water_foam, 0.28);
                for z in [z_back, z_front] {
                    tr.ring_xz(
                        Vec3::new(gate.x, WATER_Y + 0.022, z),
                        hw * 1.06,
                        hw * 1.56,
                        14,
                        foam_c,
                        [0.55, 0.08, MAT_DEFAULT, 0.0],
                    );
                }
            }
        }
    }

    // Subtle floating center-flow guide inside unpassed Torii gates.
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        for gate in &snapshot.gates {
            if gate.passed || gate.x < vis_min_x - 2.0 || gate.x > vis_max_x + 2.0 {
                continue;
            }
            let pulse = 0.22 + (time_s * 3.0 + gate.id as f32).sin() * 0.07;
            let guide_c = tr.col(pal.light, pulse);
            let center = Vec3::new(gate.x, gate.gap_center_y, 0.0);
            let r = 0.24;
            tr.tri(
                center.add(Vec3::new(0.0, r, 0.0)),
                center.add(Vec3::new(r * 0.7, 0.0, 0.0)),
                center.add(Vec3::new(0.0, -r, 0.0)),
                guide_c,
                [1.0, 0.0, 0.0, 0.0],
            );
            tr.tri(
                center.add(Vec3::new(0.0, r, 0.0)),
                center.add(Vec3::new(0.0, -r, 0.0)),
                center.add(Vec3::new(-r * 0.7, 0.0, 0.0)),
                guide_c,
                [1.0, 0.0, 0.0, 0.0],
            );
        }
    }

    // 4. 3D Hanging Lanterns (*Chōchin*) swinging by `lantern.angle` with cords extending off-screen.
    for lantern in &snapshot.lanterns {
        if lantern.x < vis_min_x - 2.0 || lantern.x > vis_max_x + 2.0 {
            continue;
        }
        let (sa, ca) = lantern.angle.sin_cos();
        let up = Vec3::new(-sa, ca, 0.0);
        let center = Vec3::new(lantern.x, lantern.y, 0.0);
        let top = center.add(up.scale(LANTERN_RADIUS * 0.96));
        let top_hook = top.add(up.scale(0.08));
        let cord_top_y = 18.0_f32;

        {
            let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
            let rope_c = op.col(hex_to_srgb_rgb(SUMI_INK), 1.0);
            let lantern_c = op.col(pal.lantern_body, 1.0);
            let rib_c = op.col(pal.torii_shadow, 1.0);
            let emissive = 0.55 + pal.lantern_glow * 0.45;
            let rope_mat = [0.0, 0.10, MAT_WOOD, 0.0];

            // Gently curved suspension cord running continuously up past viewport top (`y = 18.0`).
            let p0 = top_hook;
            let p1 = Vec3::new(
                lantern.anchor_x,
                lantern.anchor_y.clamp(p0.y + 0.5, cord_top_y - 0.5),
                0.0,
            );
            let p2 = Vec3::new(lantern.anchor_x, cord_top_y, 0.0);
            let cord_segs = 8usize;
            for s in 0..cord_segs {
                let t0 = s as f32 / cord_segs as f32;
                let t1 = (s + 1) as f32 / cord_segs as f32;
                let bez = |t: f32| -> Vec3 {
                    let u = 1.0 - t;
                    p0.scale(u * u)
                        .add(p1.scale(2.0 * u * t))
                        .add(p2.scale(t * t))
                };
                op.smooth_prism_segment(bez(t0), bez(t1), 0.022, 0.022, 16, rope_c, rope_mat);
            }

            // Smooth 16-sided rounded oval *chōchin* paper body via surface of revolution.
            let r = LANTERN_RADIUS;
            let body_profile = [
                (-r * 0.96, r * 0.46),
                (-r * 0.80, r * 0.66),
                (-r * 0.52, r * 0.82),
                (-r * 0.22, r * 0.89),
                (0.0, r * 0.91),
                (r * 0.22, r * 0.89),
                (r * 0.52, r * 0.82),
                (r * 0.80, r * 0.66),
                (r * 0.96, r * 0.46),
            ];
            op.smooth_lathe(
                center,
                up,
                &body_profile,
                16,
                lantern_c,
                [emissive, 0.06, MAT_PAPER, 0.0],
            );

            // Top & bottom dark wooden rims with smooth rounded profiles.
            let top_rim = [
                (r * 0.93, r * 0.52),
                (r * 0.97, r * 0.56),
                (r * 1.05, r * 0.50),
                (r * 1.07, 0.0),
            ];
            let bot_rim = [
                (-r * 1.07, 0.0),
                (-r * 1.05, r * 0.44),
                (-r * 0.97, r * 0.52),
                (-r * 0.93, r * 0.48),
            ];
            op.smooth_lathe(center, up, &top_rim, 16, rope_c, rope_mat);
            op.smooth_lathe(center, up, &bot_rim, 16, rope_c, rope_mat);

            // Subtle warm horizontal bamboo ribs hugging the rounded lantern silhouette.
            let ribs = [
                (-r * 0.48, r * 0.845),
                (0.0, r * 0.925),
                (r * 0.48, r * 0.845),
            ];
            for (ry, rr) in ribs {
                let rib_profile = [(ry - 0.018, rr * 0.985), (ry, rr), (ry + 0.018, rr * 0.985)];
                op.smooth_lathe(
                    center,
                    up,
                    &rib_profile,
                    16,
                    rib_c,
                    [0.22, 0.06, MAT_PAPER, 0.0],
                );
            }
        }

        // Translucent warm amber halo (real planar reflection renders the pond glow).
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        let halo_r = LANTERN_RADIUS * (2.6 + pal.night_factor * 1.4);
        let halo_in = tr.col(pal.light, pal.lantern_glow * 0.48);
        let halo_out = tr.col(pal.light, 0.0);
        tr.disc_xy(
            Vec3::new(center.x, center.y, -0.15),
            halo_r,
            halo_r,
            16,
            halo_in,
            halo_out,
            [1.0, 0.0, MAT_DEFAULT, 0.0],
        );
    }

    // 5. Mist / Rain Zones (translucent atmospheric mist curtains + delicate slanted rain streaks).
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        for mist in &snapshot.mist_zones {
            let x0 = mist.x;
            let x1 = mist.x + mist.width;
            if x1 < vis_min_x - 2.0 || x0 > vis_max_x + 2.0 {
                continue;
            }
            let a = (0.14 + mist.intensity * 0.16).clamp(0.10, 0.34);
            let low = tr.col(pal.mist, a);
            let high = tr.col(pal.mist, a * 0.18);
            let zero = tr.col(pal.mist, 0.0);
            let fade_w = (mist.width * 0.28).clamp(0.5, 1.8);
            let xm0 = (x0 + fade_w).min((x0 + x1) * 0.5);
            let xm1 = (x1 - fade_w).max((x0 + x1) * 0.5);
            let top_y = CEILING_Y + 0.8;
            let mat = [0.7, 0.1, 0.0, 0.0];

            // Soft horizontal fade-in, solid atmospheric center, soft fade-out (no hard vertical seam).
            tr.quad_grad_4(
                Vec3::new(x0, WATER_Y, -1.1),
                Vec3::new(xm0, WATER_Y, -1.1),
                Vec3::new(xm0, top_y, -1.1),
                Vec3::new(x0, top_y, -1.1),
                [zero, low, high, zero],
                mat,
            );
            tr.quad_grad_y(
                Vec3::new(xm0, WATER_Y, -1.1),
                Vec3::new(xm1, WATER_Y, -1.1),
                Vec3::new(xm1, top_y, -1.1),
                Vec3::new(xm0, top_y, -1.1),
                low,
                high,
                mat,
            );
            tr.quad_grad_4(
                Vec3::new(xm1, WATER_Y, -1.1),
                Vec3::new(x1, WATER_Y, -1.1),
                Vec3::new(x1, top_y, -1.1),
                Vec3::new(xm1, top_y, -1.1),
                [low, zero, zero, high],
                mat,
            );

            // Slanted fine rain streaks inside mist zone.
            let streak_col = tr.col(pal.light, (0.18 + mist.intensity * 0.16).min(0.38));
            let drop_count = ((mist.width * 2.2) as usize).clamp(4, 18);
            for i in 0..drop_count {
                let fx = (i as f32 + 0.5) / drop_count as f32;
                let rx = x0 + mist.width * fx;
                let fall = (time_s * 6.5 + i as f32 * 0.37 + mist.id as f32).fract();
                let ry = CEILING_Y + 0.5 - fall * (CEILING_Y + 0.5);
                let rz = -0.3 + ((i % 3) as f32 - 1.0) * 0.55;
                let a0 = Vec3::new(rx, ry, rz);
                let a1 = Vec3::new(rx - 0.14, ry - 0.58, rz);
                let w = Vec3::new(0.016, 0.0, 0.0);
                tr.quad(
                    a0.sub(w),
                    a0.add(w),
                    a1.add(w),
                    a1.sub(w),
                    streak_col,
                    [0.9, 0.05, 0.0, 0.0],
                );
            }
        }
    }

    // 6. Flowing translucent *washi* wind ribbons integrated smoothly in `VisualEffects`.
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        let segs = 18usize;
        let mat = [0.95, 0.05, 0.0, 0.0];

        for ribbon in &fx.wind_ribbons {
            if ribbon.x + ribbon.len < vis_min_x - 2.0 || ribbon.x > vis_max_x + 2.0 {
                continue;
            }
            for s in 0..segs {
                let t0 = s as f32 / segs as f32;
                let t1 = (s + 1) as f32 / segs as f32;
                let x0 = ribbon.x + t0 * ribbon.len;
                let x1 = ribbon.x + t1 * ribbon.len;
                let y0 =
                    ribbon.y + (t0 * std::f32::consts::TAU + ribbon.wave_phase).sin() * ribbon.amp;
                let y1 =
                    ribbon.y + (t1 * std::f32::consts::TAU + ribbon.wave_phase).sin() * ribbon.amp;
                let env0 = (t0 * std::f32::consts::PI).sin().max(0.0);
                let env1 = (t1 * std::f32::consts::PI).sin().max(0.0);
                let half_h0 = 0.042 * env0;
                let half_h1 = 0.042 * env1;
                let c0 = tr.col(pal.light, 0.22 * env0);
                let c1 = tr.col(pal.light, 0.22 * env1);
                tr.quad_grad_4(
                    Vec3::new(x0, y0 - half_h0, ribbon.z),
                    Vec3::new(x1, y1 - half_h1, ribbon.z),
                    Vec3::new(x1, y1 + half_h1, ribbon.z),
                    Vec3::new(x0, y0 + half_h0, ribbon.z),
                    [c0, c1, c1, c0],
                    mat,
                );
            }
        }
    }

    // 7. Silky wingtip wind ribbons, clean-pass golden rings, droplets & drying steam puffs.
    build_wing_trails(fx, pal, is_srgb, mesh);
    build_flight_fx(fx, pal, is_srgb, mesh);

    // 8. 3D Origami Paper Crane (with hinged left/right wings, crease contrast, & wetness shift).
    build_origami_crane(snapshot, pal, time_s, is_srgb, mesh);
}

fn build_wing_trails(
    fx: &VisualEffects,
    pal: &DioramaPalette,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
    let mat = [0.92, 0.04, MAT_DEFAULT, 0.0];
    let trail_rgb = [
        pal.light[0] * 0.72 + pal.crane_upper[0] * 0.28,
        pal.light[1] * 0.72 + pal.crane_upper[1] * 0.28,
        pal.light[2] * 0.72 + pal.crane_upper[2] * 0.28,
    ];

    for trail in [&fx.wing_trail_near, &fx.wing_trail_far] {
        let len = trail.len();
        if len < 2 {
            continue;
        }
        for i in 0..(len - 1) {
            let p0 = trail[i];
            let p1 = trail[i + 1];
            let t0 = i as f32 / (len - 1) as f32;
            let t1 = (i + 1) as f32 / (len - 1) as f32;
            let life0 = (1.0 - p0.age / p0.max_age).clamp(0.0, 1.0);
            let life1 = (1.0 - p1.age / p1.max_age).clamp(0.0, 1.0);
            // Taper smoothly to zero at both tail and tip so no hard caps ever show.
            let env0 = (t0 * std::f32::consts::PI).sin().max(0.0) * life0;
            let env1 = (t1 * std::f32::consts::PI).sin().max(0.0) * life1;

            let dir = p1.pos.sub(p0.pos);
            let seg_len = dir.length();
            if seg_len < 1e-4 {
                continue;
            }
            let side = dir
                .scale(1.0 / seg_len)
                .cross(Vec3::new(0.0, 0.25, 1.0))
                .normalize();
            let w0 = (0.022 + 0.068 * p0.intensity) * env0;
            let w1 = (0.022 + 0.068 * p1.intensity) * env1;
            let a0 = (0.14 + 0.34 * p0.intensity) * env0;
            let a1 = (0.14 + 0.34 * p1.intensity) * env1;
            let c0 = tr.col(trail_rgb, a0);
            let c1 = tr.col(trail_rgb, a1);

            tr.quad_grad_4(
                p0.pos.sub(side.scale(w0)),
                p1.pos.sub(side.scale(w1)),
                p1.pos.add(side.scale(w1)),
                p0.pos.add(side.scale(w0)),
                [c0, c1, c1, c0],
                mat,
            );
        }
    }
}

fn build_flight_fx(fx: &VisualEffects, pal: &DioramaPalette, is_srgb: bool, mesh: &mut SceneMesh) {
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);

    // Expanding golden air rings on clean Torii gate passes.
    let gold_rgb = [
        (pal.light[0] * 0.55 + 0.45 * 0.96).min(1.0),
        (pal.light[1] * 0.55 + 0.45 * 0.80).min(1.0),
        (pal.light[2] * 0.55 + 0.45 * 0.36).min(1.0),
    ];
    for ring in &fx.clean_rings {
        let t = (ring.age / ring.max_age).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * (1.0 - t) * 0.72;
        let radius = 0.55 + t * 2.1;
        let thickness = 0.075 * (1.0 - t * 0.45);
        tr.ring_xy(
            Vec3::new(ring.x, ring.y, 0.12),
            radius,
            radius + thickness,
            24,
            tr.col(gold_rgb, alpha),
            [0.95, 0.04, MAT_DEFAULT, 0.0],
        );
    }

    // Glistening falling water droplets shed from wet crane wings.
    let drop_rgb = [0.84, 0.90, 0.94];
    for drop in &fx.droplets {
        let t = (drop.age / drop.max_age).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * 0.74;
        let center = Vec3::new(drop.x, drop.y, drop.z);
        let half_w = Vec3::new(0.022, 0.0, 0.0);
        let half_h = Vec3::new(drop.vx * 0.012, 0.068, 0.0);
        tr.quad(
            center.sub(half_w).sub(half_h),
            center.add(half_w).sub(half_h),
            center.add(half_w).add(half_h),
            center.sub(half_w).add(half_h),
            tr.col(drop_rgb, alpha),
            [0.65, 0.04, MAT_DEFAULT, 0.0],
        );
    }

    // Soft rising drying steam puffs above the crane.
    let puff_fade = tr.col(pal.light, 0.0);
    for puff in &fx.steam_puffs {
        let t = (puff.age / puff.max_age).clamp(0.0, 1.0);
        let alpha = (1.0 - t) * 0.36;
        tr.disc_xy(
            Vec3::new(puff.x, puff.y, puff.z),
            puff.size,
            puff.size * 0.82,
            10,
            tr.col(pal.light, alpha),
            puff_fade,
            [0.92, 0.06, MAT_DEFAULT, 0.0],
        );
    }
}

struct CraneWingKinematics {
    hw: f32,
    hh: f32,
    sp: f32,
    cp: f32,
    sr: f32,
    cr: f32,
    origin_x: f32,
    origin_y: f32,
    dx1: f32,
    dy1: f32,
    dz1: f32,
    dx2: f32,
    dy2: f32,
    dz2: f32,
    dx3: f32,
    dy3: f32,
    dz3: f32,
    neck_flex: f32,
    tail_flex: f32,
}

impl CraneWingKinematics {
    fn compute(crane: &CraneSnapshot, time_s: f32) -> Self {
        let hw = CRANE_VISUAL_HALF_W * 1.58;
        let hh = CRANE_VISUAL_HALF_H * 1.50;
        let (sp, cp) = crane.pitch.sin_cos();
        let roll = (crane.vy * 0.045).clamp(-0.20, 0.20);
        let (sr, cr) = roll.sin_cos();

        let dive_tuck = if crane.diving { 0.34 } else { 1.0 };
        let flutter = if crane.stalling {
            (time_s * 28.0).sin() * 0.36
        } else {
            0.0
        };
        let vy_trail = (-crane.vy * 0.075).clamp(-0.34, 0.34);
        let a0 = (crane.wing_angle + 0.26) * dive_tuck + flutter;
        let a1 = (crane.wing_angle - 0.28 + vy_trail * 0.65) * dive_tuck + flutter * 1.15;
        let a2 = (crane.wing_angle - 0.55 + vy_trail) * dive_tuck + flutter * 1.32;

        let (seg0, seg1, seg2) = if crane.diving {
            (0.24_f32, 0.22_f32, 0.20_f32)
        } else {
            (0.46_f32, 0.44_f32, 0.38_f32)
        };
        let sweep_mul = if crane.diving { 1.65 } else { 1.0 };
        let dihedral = if crane.diving { 0.03 } else { 0.08 };

        let step_y = |a: f32, l: f32| a.sin() * l * 0.88 + dihedral * l;
        let step_z = |a: f32, l: f32| a.cos().abs().max(0.42) * l * 0.92;

        let dy1 = step_y(a0, seg0);
        let dz1 = step_z(a0, seg0);
        let dx1 = -hw * 0.09 * sweep_mul;

        let dy2 = dy1 + step_y(a1, seg1);
        let dz2 = dz1 + step_z(a1, seg1);
        let dx2 = dx1 - hw * 0.14 * sweep_mul;

        let dy3 = dy2 + step_y(a2, seg2);
        let dz3 = dz2 + step_z(a2, seg2);
        let dx3 = dx2 - hw * 0.22 * sweep_mul;

        let neck_flex =
            (crane.vy * 0.032).clamp(-0.14, 0.14) - (crane.wing_angle * 0.12).sin() * 0.04;
        let tail_flex =
            (-crane.vy * 0.048).clamp(-0.18, 0.18) + (crane.wing_angle * 0.14).sin() * 0.05;

        Self {
            hw,
            hh,
            sp,
            cp,
            sr,
            cr,
            origin_x: crane.x,
            origin_y: crane.y,
            dx1,
            dy1,
            dz1,
            dx2,
            dy2,
            dz2,
            dx3,
            dy3,
            dz3,
            neck_flex,
            tail_flex,
        }
    }

    fn xform(&self, p: Vec3) -> Vec3 {
        let ry = p.y * self.cr - p.z * self.sr;
        let rz = p.y * self.sr + p.z * self.cr;
        Vec3::new(
            self.origin_x + p.x * self.cp - ry * self.sp,
            self.origin_y + p.x * self.sp + ry * self.cp,
            rz,
        )
    }

    fn near_tip(&self) -> Vec3 {
        self.xform(Vec3::new(
            -self.hw * 0.14 + self.dx3,
            self.hh * 0.24 + self.dy3,
            0.20 + self.dz3,
        ))
    }

    fn far_tip(&self) -> Vec3 {
        self.xform(Vec3::new(
            -self.hw * 0.14 + self.dx3,
            self.hh * 0.24 + self.dy3,
            -0.20 - self.dz3,
        ))
    }
}

/// Returns world-space `(near_tip, far_tip)` wingtip positions matching `build_origami_crane` exactly.
pub fn crane_wingtip_positions(crane: &CraneSnapshot, time_s: f32) -> (Vec3, Vec3) {
    let k = CraneWingKinematics::compute(crane, time_s);
    (k.near_tip(), k.far_tip())
}

fn build_origami_crane(
    snapshot: &WorldSnapshot,
    pal: &DioramaPalette,
    time_s: f32,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let crane = &snapshot.crane;
    let wet = snapshot.wetness.clamp(0.0, 1.0);
    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);

    // Apply wetness luminance drop (~22% darker & cooler tint at wetness = 1.0).
    let upper_c = op.col(wet_paper_rgb(pal.crane_upper, wet), 1.0);
    let body_c = op.col(wet_paper_rgb(pal.crane_body, wet), 1.0);
    let far_c = op.col(wet_paper_rgb(pal.crane_far, wet), 1.0);
    let accent_c = op.col(wet_paper_rgb(pal.crane_accent, wet), 1.0);
    let crease_c = op.col(hex_to_srgb_rgb(SUMI_INK), 1.0);

    // Washi paper material with wetness encoded in `material.w`.
    let paper_mat = [0.16, 0.0, MAT_PAPER, wet];

    let k = CraneWingKinematics::compute(crane, time_s);
    let hw = k.hw;
    let hh = k.hh;
    let (dx1, dy1, dz1) = (k.dx1, k.dy1, k.dz1);
    let (dx2, dy2, dz2) = (k.dx2, k.dy2, k.dz2);
    let (neck_flex, tail_flex) = (k.neck_flex, k.tail_flex);

    // Core folded diamond body vertices.
    let nose_base = k.xform(Vec3::new(hw * 0.58, hh * 0.08, 0.0));
    let tail_base = k.xform(Vec3::new(-hw * 0.62, hh * 0.14, 0.0));
    let dorsal = k.xform(Vec3::new(0.0, hh * 0.42, 0.0));
    let belly = k.xform(Vec3::new(0.04, -hh * 0.48, 0.0));
    let flank_near = k.xform(Vec3::new(0.0, hh * 0.02, 0.24));
    let flank_far = k.xform(Vec3::new(0.0, hh * 0.02, -0.24));

    // Near side facets (+Z).
    op.tri(tail_base, dorsal, flank_near, upper_c, paper_mat);
    op.tri(dorsal, nose_base, flank_near, upper_c, paper_mat);
    op.tri(tail_base, flank_near, belly, body_c, paper_mat);
    op.tri(flank_near, nose_base, belly, body_c, paper_mat);

    // Far side facets (-Z).
    op.tri(dorsal, tail_base, flank_far, body_c, paper_mat);
    op.tri(nose_base, dorsal, flank_far, body_c, paper_mat);
    op.tri(flank_far, tail_base, belly, far_c, paper_mat);
    op.tri(nose_base, flank_far, belly, far_c, paper_mat);

    // Elevated folded neck, head & vermilion beak/crown with subtle springy follow-through.
    let neck_tip = k.xform(Vec3::new(hw * 0.96, hh * 0.68 + neck_flex, 0.0));
    let head_back = k.xform(Vec3::new(hw * 0.80, hh * 0.78 + neck_flex, 0.0));
    let beak_tip = k.xform(Vec3::new(hw * 1.32, hh * 0.52 + neck_flex * 1.25, 0.0));

    op.tri(nose_base, neck_tip, flank_near, upper_c, paper_mat);
    op.tri(neck_tip, nose_base, flank_far, far_c, paper_mat);
    op.tri(head_back, beak_tip, neck_tip, accent_c, paper_mat);
    op.tri(beak_tip, head_back, neck_tip, accent_c, paper_mat);

    // Sweeping origami tail fin with gentle springy follow-through.
    let tail_tip = k.xform(Vec3::new(-hw * 1.38, hh * 0.76 + tail_flex * 1.3, 0.0));
    let tail_mid = k.xform(Vec3::new(-hw * 0.92, hh * 0.10 + tail_flex * 0.4, 0.0));
    op.tri(tail_base, tail_mid, tail_tip, body_c, paper_mat);
    op.tri(tail_mid, tail_base, tail_tip, far_c, paper_mat);

    // Hinged near wing (+Z) — 3-segment wave-articulated origami fold (root -> mid -> tip).
    let w0_f = k.xform(Vec3::new(hw * 0.36, hh * 0.12, 0.18));
    let w0_b = k.xform(Vec3::new(-hw * 0.42, hh * 0.10, 0.16));
    let w1_f = k.xform(Vec3::new(hw * 0.20 + dx1, hh * 0.16 + dy1, 0.18 + dz1));
    let w1_b = k.xform(Vec3::new(
        -hw * 0.38 + dx1,
        hh * 0.11 + dy1 * 0.88,
        0.16 + dz1 * 0.94,
    ));
    let w2_f = k.xform(Vec3::new(hw * 0.02 + dx2, hh * 0.20 + dy2, 0.18 + dz2));
    let w2_b = k.xform(Vec3::new(
        -hw * 0.30 + dx2,
        hh * 0.14 + dy2 * 0.92,
        0.16 + dz2 * 0.96,
    ));
    let w_tip = k.near_tip();

    op.quad(w0_b, w0_f, w1_f, w1_b, upper_c, paper_mat);
    op.quad(w1_b, w0_b, w0_f, w1_f, body_c, paper_mat);
    op.quad(w1_b, w1_f, w2_f, w2_b, upper_c, paper_mat);
    op.quad(w2_b, w1_b, w1_f, w2_f, body_c, paper_mat);
    op.tri(w2_b, w2_f, w_tip, upper_c, paper_mat);
    op.tri(w2_f, w2_b, w_tip, body_c, paper_mat);

    // Hinged far wing (-Z) — 3-segment wave-articulated origami fold.
    let fw0_f = k.xform(Vec3::new(hw * 0.36, hh * 0.12, -0.18));
    let fw0_b = k.xform(Vec3::new(-hw * 0.42, hh * 0.10, -0.16));
    let fw1_f = k.xform(Vec3::new(hw * 0.20 + dx1, hh * 0.16 + dy1, -0.18 - dz1));
    let fw1_b = k.xform(Vec3::new(
        -hw * 0.38 + dx1,
        hh * 0.11 + dy1 * 0.88,
        -0.16 - dz1 * 0.94,
    ));
    let fw2_f = k.xform(Vec3::new(hw * 0.02 + dx2, hh * 0.20 + dy2, -0.18 - dz2));
    let fw2_b = k.xform(Vec3::new(
        -hw * 0.30 + dx2,
        hh * 0.14 + dy2 * 0.92,
        -0.16 - dz2 * 0.96,
    ));
    let fw_tip = k.far_tip();

    op.quad(fw0_f, fw0_b, fw1_b, fw1_f, far_c, paper_mat);
    op.quad(fw1_f, fw1_b, fw0_b, fw0_f, far_c, paper_mat);
    op.quad(fw1_f, fw1_b, fw2_b, fw2_f, far_c, paper_mat);
    op.quad(fw2_f, fw2_b, fw1_b, fw1_f, body_c, paper_mat);
    op.tri(fw2_f, fw2_b, fw_tip, far_c, paper_mat);
    op.tri(fw2_b, fw2_f, fw_tip, body_c, paper_mat);

    // Crisp subtle dark sumi fold crease along dorsal ridge & 3-segment leading wing edge
    // so the origami silhouette stays unmistakably legible on `#F4EDE1` Dawn sky.
    op.prism_segment(
        tail_base,
        dorsal,
        0.016,
        0.016,
        4,
        crease_c,
        [0.0, 0.0, MAT_PAPER, wet],
    );
    op.prism_segment(
        dorsal,
        nose_base,
        0.016,
        0.016,
        4,
        crease_c,
        [0.0, 0.0, MAT_PAPER, wet],
    );
    op.prism_segment(
        w0_f,
        w1_f,
        0.012,
        0.012,
        4,
        crease_c,
        [0.0, 0.0, MAT_PAPER, wet],
    );
    op.prism_segment(
        w1_f,
        w2_f,
        0.012,
        0.010,
        4,
        crease_c,
        [0.0, 0.0, MAT_PAPER, wet],
    );
    op.prism_segment(
        w2_f,
        w_tip,
        0.010,
        0.007,
        4,
        crease_c,
        [0.0, 0.0, MAT_PAPER, wet],
    );
}

fn build_layer5_foreground(
    fx: &VisualEffects,
    pal: &DioramaPalette,
    time_s: f32,
    vis_min_x: f32,
    vis_max_x: f32,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    // Grounded foreground mossy river-stone clusters with slender opaque swaying reeds
    // resting directly at WATER_Y (never hovering as translucent ovals in mid-pond).
    let bough_span = 22.0;
    let b_start = ((vis_min_x) / bough_span).floor() as i32 - 1;
    let b_end = ((vis_max_x) / bough_span).ceil() as i32 + 1;
    {
        let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
        let stone_c = op.col(pal.stone, 1.0);
        let stone_dark_c = op.col(
            [
                pal.stone[0] * 0.86,
                pal.stone[1] * 0.88,
                pal.stone[2] * 0.90,
            ],
            1.0,
        );
        let reed_c = op.col(pal.pine_fg, 1.0);
        let reed_tip_c = op.col(pal.bamboo_leaf, 1.0);

        for idx in b_start..=b_end {
            let bx = idx as f32 * bough_span + 6.0;
            let z = 2.65;
            let sway = (time_s * 1.15 + idx as f32 * 0.9).sin() * 0.12;

            // Low grounded river-stone pair sitting squarely on the pond surface.
            op.boulder(
                Vec3::new(bx, WATER_Y + 0.02, z),
                0.56,
                0.24,
                0.38,
                stone_c,
                [0.0, 0.08, MAT_STONE, 0.0],
            );
            op.boulder(
                Vec3::new(bx + 0.52, WATER_Y + 0.01, z + 0.14),
                0.34,
                0.16,
                0.26,
                stone_dark_c,
                [0.0, 0.08, MAT_STONE, 0.0],
            );

            // Graceful slender opaque reed blades rising organically from the stone cluster.
            let blades: [(f32, f32, f32, f32); 5] = [
                (-0.24, 0.92, -0.18, 0.08),
                (-0.08, 1.26, -0.05, 0.05),
                (0.06, 1.12, 0.09, -0.04),
                (0.22, 0.86, 0.18, 0.06),
                (0.46, 0.72, 0.24, 0.12),
            ];
            for (ox, h, lean, oz) in blades {
                let root = Vec3::new(bx + ox, WATER_Y + 0.06, z + oz);
                let tip = Vec3::new(bx + ox + lean + sway * h * 0.65, WATER_Y + h, z + oz);
                let mid = root.lerp(tip, 0.52).add(Vec3::new(sway * 0.18, 0.0, 0.0));
                let w0 = Vec3::new(0.048, 0.0, 0.0);
                let w1 = Vec3::new(0.028, 0.0, 0.0);
                op.quad(
                    root.sub(w0),
                    root.add(w0),
                    mid.add(w1),
                    mid.sub(w1),
                    reed_c,
                    [0.04, 0.08, MAT_FOLIAGE, 0.0],
                );
                op.tri(
                    mid.sub(w1),
                    mid.add(w1),
                    tip,
                    reed_tip_c,
                    [0.04, 0.08, MAT_FOLIAGE, 0.0],
                );
            }
        }
    }

    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
    let foam_c = tr.col(pal.water_foam, 0.24);
    for idx in b_start..=b_end {
        let bx = idx as f32 * bough_span + 6.0;
        let z = 2.65;
        tr.ring_xz(
            Vec3::new(bx + 0.14, WATER_Y + 0.018, z + 0.04),
            0.52,
            0.78,
            14,
            foam_c,
            [0.55, 0.06, 0.0, 0.0],
        );
    }

    // Drifting sakura petals (Dawn) / maple leaves (Sunset) / warm fireflies (Night).
    let is_night = pal.night_factor > 0.55;
    for p in &fx.particles {
        let base_rgb = if p.alt_color {
            pal.petal_alt
        } else {
            pal.petal
        };
        let life_fade = if p.ambient {
            1.0
        } else {
            (1.0 - p.age / p.max_age).clamp(0.0, 1.0)
        };
        if is_night {
            let twinkle = 0.55 + (time_s * 3.8 + p.rot).sin() * 0.40;
            let glow_a = (twinkle * life_fade * 0.85).clamp(0.0, 1.0);
            let center = Vec3::new(p.x, p.y, p.z);
            tr.disc_xy(
                center,
                p.size * 2.2,
                p.size * 2.2,
                8,
                tr.col(base_rgb, glow_a),
                tr.col(base_rgb, 0.0),
                [1.0, 0.0, 0.0, 0.0],
            );
        } else {
            let (s, c) = p.rot.sin_cos();
            let u = Vec3::new(c * p.size, s * p.size, 0.0);
            let v = Vec3::new(-s * p.size * 0.58, c * p.size * 0.58, p.size * 0.25);
            let center = Vec3::new(p.x, p.y, p.z);
            let col = tr.col(base_rgb, 0.82 * life_fade);
            tr.quad(
                center.sub(u),
                center.add(v),
                center.add(u),
                center.sub(v),
                col,
                [0.45, 0.04, 0.0, 0.0],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaze_core::{GameMode, Simulation};

    #[test]
    fn vertex3d_and_ema_vertex_layouts_are_aligned() {
        assert_eq!(std::mem::size_of::<Vertex3D>(), 56);
        assert_eq!(std::mem::size_of::<Vertex3D>() % 4, 0);
        assert_eq!(std::mem::size_of::<EmaVertex>(), 36);
        assert_eq!(std::mem::size_of::<EmaVertex>() % 4, 0);
    }

    #[test]
    fn diorama_mesh_builds_opaque_water_translucent_and_ema_faces() {
        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(1280, 720);

        let markers = [EmaMarker {
            gate_index: 1,
            world_x: snap.crane.x + 6.42,
            world_y: 6.2,
            label: "Олена • 12".to_string(),
            is_personal_best: true,
        }];

        let mut mesh = SceneMesh::default();
        build_diorama_mesh(&snap, &fx, &rig, &markers, true, &mut mesh);

        assert!(
            !mesh.opaque.is_empty(),
            "opaque geometry should be non-empty"
        );
        assert!(!mesh.water.is_empty(), "water geometry should be non-empty");
        assert!(
            !mesh.translucent.is_empty(),
            "translucent geometry should be non-empty"
        );
        assert_eq!(mesh.ema_faces.len(), 1);
        assert_eq!(mesh.ema_faces[0].label, "Олена • 12");
        assert!(mesh.ema_faces[0].is_personal_best);
        assert_eq!(mesh.ema_faces[0].vertices[0].uv, [0.0, 1.0]);
        assert_eq!(mesh.ema_faces[0].vertices[1].uv, [1.0, 1.0]);
        assert_eq!(mesh.ema_faces[0].vertices[2].uv, [1.0, 0.0]);
        assert_eq!(mesh.ema_faces[0].vertices[5].uv, [0.0, 0.0]);

        assert_eq!(mesh.opaque.len() % 3, 0);
        assert_eq!(mesh.water.len() % 3, 0);
        assert_eq!(mesh.translucent.len() % 3, 0);

        for v in mesh
            .opaque
            .iter()
            .chain(mesh.water.iter())
            .chain(mesh.translucent.iter())
        {
            assert!(v.pos.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|c| c.is_finite()));
            assert!(v
                .color
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(v.material.iter().all(|c| c.is_finite()));
        }

        mesh.clear();
        assert!(mesh.is_empty());
    }

    #[test]
    fn water_lives_in_dedicated_buffer_and_extends_for_portrait() {
        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(390, 844);

        let mut mesh = SceneMesh::default();
        build_diorama_mesh(&snap, &fx, &rig, &[], true, &mut mesh);

        assert!(
            mesh.opaque
                .iter()
                .all(|v| (v.material[2] - MAT_WATER).abs() > 0.25),
            "opaque buffer must contain zero MAT_WATER vertices"
        );
        let max_water_z = mesh
            .water
            .iter()
            .filter(|v| (v.material[2] - MAT_WATER).abs() < 0.25)
            .map(|v| v.pos[2])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_water_z >= 20.0,
            "pond water must extend past z=20 for portrait framing, got {max_water_z}"
        );
    }

    #[test]
    fn crane_wingtip_positions_match_mesh_and_stay_symmetric() {
        let sim = Simulation::new(7, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.crane.vy = 0.0;
        snap.crane.wing_angle = 0.28;

        let (near_tip, far_tip) = crane_wingtip_positions(&snap.crane, 0.0);
        assert!((near_tip.z + far_tip.z).abs() < 1e-5);
        assert!((near_tip.x - far_tip.x).abs() < 1e-5);
        assert!((near_tip.y - far_tip.y).abs() < 1e-5);
        assert!(near_tip.z > 0.0 && far_tip.z < 0.0);

        let pal = DioramaPalette::day();
        let mut mesh = SceneMesh::default();
        build_origami_crane(&snap, &pal, 0.0, false, &mut mesh);

        let matches_tip = |tip: Vec3| {
            mesh.opaque
                .iter()
                .any(|v| Vec3::from_array(v.pos).sub(tip).length() < 1e-5)
        };
        assert!(matches_tip(near_tip), "near wingtip must match mesh vertex");
        assert!(matches_tip(far_tip), "far wingtip must match mesh vertex");
        assert!(mesh
            .opaque
            .iter()
            .all(|v| (v.material[2] - MAT_PAPER).abs() < 1e-4));
    }

    #[test]
    fn crane_mesh_darkens_with_wetness_and_tucks_on_dive() {
        let sim = Simulation::new(7, GameMode::Classic);
        let mut dry_snap = sim.snapshot();
        dry_snap.wetness = 0.0;
        let mut wet_snap = dry_snap.clone();
        wet_snap.wetness = 1.0;

        let pal = DioramaPalette::dawn();
        let mut dry_mesh = SceneMesh::default();
        let mut wet_mesh = SceneMesh::default();
        build_origami_crane(&dry_snap, &pal, 0.0, false, &mut dry_mesh);
        build_origami_crane(&wet_snap, &pal, 0.0, false, &mut wet_mesh);

        assert_eq!(dry_mesh.opaque.len(), wet_mesh.opaque.len());
        let dry_luma = dry_mesh.opaque[0].color[1];
        let wet_luma = wet_mesh.opaque[0].color[1];
        assert!(
            wet_luma < dry_luma,
            "wet crane paper must be darker than dry crane"
        );
        assert!((wet_luma / dry_luma - 0.78).abs() < 0.04);

        let mut dive_snap = dry_snap.clone();
        dive_snap.crane.diving = true;
        let mut dive_mesh = SceneMesh::default();
        build_origami_crane(&dive_snap, &pal, 0.0, false, &mut dive_mesh);
        let max_z_glide = dry_mesh
            .opaque
            .iter()
            .map(|v| v.pos[2].abs())
            .fold(0.0_f32, f32::max);
        let max_z_dive = dive_mesh
            .opaque
            .iter()
            .map(|v| v.pos[2].abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_z_dive < max_z_glide,
            "diving crane wings should tuck closer than gliding wings ({max_z_dive} vs {max_z_glide})"
        );
    }

    #[test]
    fn lantern_cords_extend_above_viewport_top() {
        let sim = Simulation::new(42, GameMode::Classic);
        let mut snap = sim.snapshot();
        snap.lanterns.push(kaze_core::LanternSnapshot {
            id: 999,
            anchor_x: snap.crane.x + 4.0,
            anchor_y: 10.0,
            rope_len: 3.8,
            angle: 0.14,
            x: snap.crane.x + 4.35,
            y: 6.2,
        });
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(1280, 720);

        let mut mesh = SceneMesh::default();
        build_diorama_mesh(&snap, &fx, &rig, &[], true, &mut mesh);

        // Lantern cords sit near z=0.0 with fog_weight 0.10, emissive 0.0, and MAT_WOOD.
        let max_cord_y = mesh
            .opaque
            .iter()
            .filter(|v| {
                v.material[0] == 0.0
                    && (v.material[1] - 0.10).abs() < 1e-4
                    && (v.material[2] - MAT_WOOD).abs() < 1e-4
                    && v.pos[2].abs() < 0.1
            })
            .map(|v| v.pos[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_cord_y >= 15.0,
            "lantern suspension cords must extend above y=15.0, got {max_cord_y}"
        );
    }

    #[test]
    fn crane_has_three_segment_wings_and_responds_to_wing_angle_and_vy() {
        let sim = Simulation::new(7, GameMode::Classic);
        let mut base = sim.snapshot();
        base.crane.wing_angle = 0.0;
        base.crane.vy = 0.0;

        let mut flapped = base.clone();
        flapped.crane.wing_angle = 0.72;

        let mut climbing = base.clone();
        climbing.crane.vy = 4.2;

        let pal = DioramaPalette::dawn();
        let mut base_mesh = SceneMesh::default();
        let mut flap_mesh = SceneMesh::default();
        let mut climb_mesh = SceneMesh::default();
        build_origami_crane(&base, &pal, 0.0, false, &mut base_mesh);
        build_origami_crane(&flapped, &pal, 0.0, false, &mut flap_mesh);
        build_origami_crane(&climbing, &pal, 0.0, false, &mut climb_mesh);

        // Body (24) + neck/head (12) + tail (6) + two 3-segment double-sided wings (60)
        // + 5 leading/dorsal crease prisms (120) = 222 vertices (vs 174 for 2-segment wings).
        assert_eq!(base_mesh.opaque.len(), 222);
        assert_eq!(base_mesh.opaque.len(), flap_mesh.opaque.len());
        assert_eq!(base_mesh.opaque.len(), climb_mesh.opaque.len());

        for v in base_mesh
            .opaque
            .iter()
            .chain(flap_mesh.opaque.iter())
            .chain(climb_mesh.opaque.iter())
        {
            assert!(v.normal.iter().all(|c| c.is_finite()));
            let len =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
            assert!((len - 1.0).abs() < 1e-3, "expected unit normal, got {len}");
        }

        let max_y = |m: &SceneMesh| {
            m.opaque
                .iter()
                .map(|v| v.pos[1])
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let wing_delta_flap = base_mesh
            .opaque
            .iter()
            .zip(flap_mesh.opaque.iter())
            .map(|(a, b)| (a.pos[1] - b.pos[1]).abs())
            .fold(0.0_f32, f32::max);
        let wing_delta_vy = base_mesh
            .opaque
            .iter()
            .zip(climb_mesh.opaque.iter())
            .map(|(a, b)| (a.pos[1] - b.pos[1]).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            wing_delta_flap > 0.35 && max_y(&flap_mesh) > max_y(&base_mesh),
            "wing_angle must visibly articulate the 3-segment crane wings (delta={wing_delta_flap})"
        );
        assert!(
            wing_delta_vy > 0.08,
            "vertical velocity must drive bank/roll and wave follow-through (delta={wing_delta_vy})"
        );
    }
}
