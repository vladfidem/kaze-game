pub mod math;

use bytemuck::{Pod, Zeroable};
use kaze_core::{
    WorldSnapshot, CEILING_Y, CRANE_VISUAL_HALF_H, CRANE_VISUAL_HALF_W, GATE_PILLAR_HALF_W,
    LANTERN_RADIUS, WATER_Y,
};

use self::math::Vec3;
use crate::leaderboard::{EmaMarker, EMA_Z};
use crate::renderer::effects::{CameraRig, VisualEffects};
use crate::renderer::palette::{
    hex_to_srgb_rgb, srgb_rgb_to_color, wet_paper_rgb, DioramaPalette, EMA_CEDAR, SUMI_INK,
    WASHI_SURFACE,
};

/// 3D diorama vertex layout shared between `meshes` and `diorama.wgsl`.
/// `material = [emissive, fog_weight, is_water, wetness]`.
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

/// Separated opaque and translucent vertex buffers for proper depth-sorted rendering.
#[derive(Debug, Default)]
pub struct SceneMesh {
    pub opaque: Vec<Vertex3D>,
    pub translucent: Vec<Vertex3D>,
}

impl SceneMesh {
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.translucent.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.translucent.is_empty()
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

    /// Rounded low-poly river-stone boulder dome for organic onsen pool rings.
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
        let sides = 8usize;
        let step = std::f32::consts::TAU / sides as f32;
        let top = Vec3::new(center.x, center.y + ry, center.z);
        for i in 0..sides {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            let b0 = Vec3::new(center.x + c0 * rx, center.y - ry * 0.25, center.z + s0 * rz);
            let b1 = Vec3::new(center.x + c1 * rx, center.y - ry * 0.25, center.z + s1 * rz);
            let m0 = Vec3::new(
                center.x + c0 * rx * 0.82,
                center.y + ry * 0.56,
                center.z + s0 * rz * 0.82,
            );
            let m1 = Vec3::new(
                center.x + c1 * rx * 0.82,
                center.y + ry * 0.56,
                center.z + s1 * rz * 0.82,
            );
            self.quad(b0, b1, m1, m0, color, material);
            self.tri(m0, m1, top, color, material);
        }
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

    #[allow(clippy::too_many_arguments)]
    fn tri_grad_n(
        &mut self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        normal: Vec3,
        ca: [f32; 4],
        cb: [f32; 4],
        cc: [f32; 4],
        material: [f32; 4],
    ) {
        let n = normal.normalize().to_array();
        self.out.push(Vertex3D {
            pos: a.to_array(),
            normal: n,
            color: ca,
            material,
        });
        self.out.push(Vertex3D {
            pos: b.to_array(),
            normal: n,
            color: cb,
            material,
        });
        self.out.push(Vertex3D {
            pos: c.to_array(),
            normal: n,
            color: cc,
            material,
        });
    }

    /// Smooth multi-segment rounded rolling ukiyo-e ridge curve with seamless horizontal shading.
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
        let ridge_h = |t: f32| -> f32 {
            // Smooth bell-shaped curve with subtle horizontal asymmetry.
            let skewed = t.powf(skew).clamp(0.0, 1.0);
            let s = (skewed * std::f32::consts::PI).sin().max(0.0);
            y_base + peak_h * s.powf(1.35)
        };
        let n = Vec3::new(0.0, 0.24, 0.97).normalize().to_array();

        for i in 0..segs {
            let t0 = i as f32 / segs as f32;
            let t1 = (i + 1) as f32 / segs as f32;
            let xa = x0 + (x1 - x0) * t0;
            let xb = x0 + (x1 - x0) * t1;
            let ya = ridge_h(t0);
            let yb = ridge_h(t1);

            let ba = Vec3::new(xa, y_base, z_plane);
            let bb = Vec3::new(xb, y_base, z_plane);
            let ta = Vec3::new(xa, ya, z_plane);
            let tb = Vec3::new(xb, yb, z_plane);
            let ca = Self::lerp_col(col_lit, col_shade, t0);
            let cb = Self::lerp_col(col_lit, col_shade, t1);

            self.out.push(Vertex3D {
                pos: ba.to_array(),
                normal: n,
                color: ca,
                material,
            });
            self.out.push(Vertex3D {
                pos: bb.to_array(),
                normal: n,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: tb.to_array(),
                normal: n,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: ba.to_array(),
                normal: n,
                color: ca,
                material,
            });
            self.out.push(Vertex3D {
                pos: tb.to_array(),
                normal: n,
                color: cb,
                material,
            });
            self.out.push(Vertex3D {
                pos: ta.to_array(),
                normal: n,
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
    // LAYER 1 (z = -18..-11): Sky gradient backdrop, celestial disc, Fuji/mountains, clouds
    // ---------------------------------------------------------------------
    build_layer1_sky_and_mountains(snapshot, &pal, time_s, rig, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 2 (z = -8..-4): Midground cedar hills, tiered pagodas, shrine roofs, valley fog
    // ---------------------------------------------------------------------
    build_layer2_midground(snapshot, &pal, time_s, rig, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 4 (y = 0.0, z = -16..+4): Pond water plane & expanding skim ripples
    // ---------------------------------------------------------------------
    build_layer4_water(fx, &pal, vis_min_x, vis_max_x, is_srgb, mesh);

    // ---------------------------------------------------------------------
    // LAYER 3 (z = -1.5..+1.5): Bamboo, Onsen, Torii, Lanterns, Mist/Rain, Wind Ribbons, Crane
    // ---------------------------------------------------------------------
    build_layer3_gameplay(snapshot, &pal, time_s, vis_min_x, vis_max_x, is_srgb, mesh);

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
    let mat = [0.06, 0.14, 0.0, 0.0];
    let mat_cord = [0.12, 0.10, 0.0, 0.0];

    for marker in markers {
        let sway = (time_s * 1.35 + marker.gate_index as f32 * 0.9).sin() * 0.06;
        let cx = marker.world_x + sway * 0.45;
        let cy = marker.world_y;
        let z = EMA_Z;
        let hw = 0.56;
        let body_h = 0.42;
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
        op.prism_segment(
            Vec3::new(cx - hw - overhang, y_eave - 0.02, z),
            Vec3::new(cx, y_peak + cap_h, z),
            0.055,
            0.055,
            4,
            roof_c,
            mat,
        );
        op.prism_segment(
            Vec3::new(cx + hw + overhang, y_eave - 0.02, z),
            Vec3::new(cx, y_peak + cap_h, z),
            0.055,
            0.055,
            4,
            roof_c,
            mat,
        );

        // Vermilion hanging cord looped above the apex (with delicate brass knot feel).
        let anchor = Vec3::new(marker.world_x, y_peak + 0.56, z);
        let hole = Vec3::new(cx, y_peak - 0.02, z);
        op.prism_segment(anchor, hole, 0.020, 0.020, 5, cord_c, mat_cord);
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
    }
}

fn build_layer1_sky_and_mountains(
    snapshot: &WorldSnapshot,
    pal: &DioramaPalette,
    time_s: f32,
    rig: &CameraRig,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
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
        [1.0, 0.0, 0.0, 0.0],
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

    // Slow parallax anchored to crane.x.
    let para_far = snapshot.crane.x * 0.08;
    let fuji_span = 48.0;
    let fuji_base = (((rig.anchor_x + para_far) / fuji_span).round()) * fuji_span - para_far;
    for offset in [-1.0, 0.0, 1.0] {
        let cx = fuji_base + offset * fuji_span;
        let z_fuji = -16.4;
        let y_base = -0.8;
        let y_mid = 4.2;
        let y_snow = 6.9;
        let y_top = 10.4;

        let base_l = Vec3::new(cx - 14.0, y_base, z_fuji);
        let base_c = Vec3::new(cx, y_base, z_fuji);
        let base_r = Vec3::new(cx + 14.0, y_base, z_fuji);

        let mid_l = Vec3::new(cx - 6.8, y_mid, z_fuji);
        let mid_c = Vec3::new(cx, y_mid, z_fuji);
        let mid_r = Vec3::new(cx + 6.8, y_mid, z_fuji);

        let snow_l = Vec3::new(cx - 3.65, y_snow, z_fuji + 0.02);
        let snow_c_hi = Vec3::new(cx - 0.85, y_snow + 0.25, z_fuji + 0.02);
        let snow_c_mid = Vec3::new(cx, y_snow - 0.55, z_fuji + 0.02);
        let snow_c_lo = Vec3::new(cx + 0.95, y_snow + 0.18, z_fuji + 0.02);
        let snow_r = Vec3::new(cx + 3.65, y_snow, z_fuji + 0.02);

        let crater_l = Vec3::new(cx - 1.15, y_top, z_fuji + 0.02);
        let crater_r = Vec3::new(cx + 1.15, y_top, z_fuji + 0.02);
        let crater_c = Vec3::new(cx, y_top - 0.16, z_fuji + 0.02);

        let body_mat = [0.10, 0.52, 0.0, 0.0];
        let snow_mat = [0.22, 0.36, 0.0, 0.0];
        let fuji_n = Vec3::new(0.0, 0.22, 0.975).normalize();
        let mtn_c_mid = MeshWriter::lerp_col(mtn_mid_c, mtn_far_c, 0.5);
        let snow_c_mid_col = MeshWriter::lerp_col(snow_c, snow_shade_c, 0.5);

        // Lower volcanic skirt with smooth horizontal shading (no vertical center crease).
        op.tri_grad_n(
            base_l, base_c, mid_c, fuji_n, mtn_mid_c, mtn_c_mid, mtn_c_mid, body_mat,
        );
        op.tri_grad_n(
            base_l, mid_c, mid_l, fuji_n, mtn_mid_c, mtn_c_mid, mtn_mid_c, body_mat,
        );
        op.tri_grad_n(
            base_c, base_r, mid_r, fuji_n, mtn_c_mid, mtn_far_c, mtn_far_c, body_mat,
        );
        op.tri_grad_n(
            base_c, mid_r, mid_c, fuji_n, mtn_c_mid, mtn_far_c, mtn_c_mid, body_mat,
        );

        // Middle shoulder meeting snow edge seamlessly.
        op.tri_grad_n(
            mid_l, mid_c, snow_c_mid, fuji_n, mtn_mid_c, mtn_c_mid, mtn_c_mid, body_mat,
        );
        op.tri_grad_n(
            mid_l, snow_c_mid, snow_l, fuji_n, mtn_mid_c, mtn_c_mid, mtn_mid_c, body_mat,
        );
        op.tri_grad_n(
            mid_c, mid_r, snow_r, fuji_n, mtn_c_mid, mtn_far_c, mtn_far_c, body_mat,
        );
        op.tri_grad_n(
            mid_c, snow_r, snow_c_mid, fuji_n, mtn_c_mid, mtn_far_c, mtn_c_mid, body_mat,
        );
        op.tri_grad_n(
            snow_l,
            snow_c_mid,
            snow_c_hi,
            fuji_n,
            mtn_mid_c,
            mtn_c_mid,
            MeshWriter::lerp_col(mtn_mid_c, mtn_far_c, 0.35),
            body_mat,
        );
        op.tri_grad_n(
            snow_c_mid,
            snow_r,
            snow_c_lo,
            fuji_n,
            mtn_c_mid,
            mtn_far_c,
            MeshWriter::lerp_col(mtn_mid_c, mtn_far_c, 0.65),
            body_mat,
        );

        // Flush scalloped snow cap with soft continuous shading across crater rim.
        let s_hi_col = MeshWriter::lerp_col(snow_c, snow_shade_c, 0.32);
        let s_lo_col = MeshWriter::lerp_col(snow_c, snow_shade_c, 0.68);
        op.tri_grad_n(
            snow_l, snow_c_hi, crater_l, fuji_n, snow_c, s_hi_col, snow_c, snow_mat,
        );
        op.tri_grad_n(
            snow_c_hi,
            snow_c_mid,
            crater_c,
            fuji_n,
            s_hi_col,
            snow_c_mid_col,
            snow_c_mid_col,
            snow_mat,
        );
        op.tri_grad_n(
            snow_c_hi,
            crater_c,
            crater_l,
            fuji_n,
            s_hi_col,
            snow_c_mid_col,
            snow_c,
            snow_mat,
        );
        op.tri_grad_n(
            snow_c_mid,
            snow_c_lo,
            crater_c,
            fuji_n,
            snow_c_mid_col,
            s_lo_col,
            snow_c_mid_col,
            snow_mat,
        );
        op.tri_grad_n(
            snow_c_lo,
            crater_r,
            crater_c,
            fuji_n,
            s_lo_col,
            snow_shade_c,
            snow_c_mid_col,
            snow_mat,
        );
        op.tri_grad_n(
            snow_c_lo,
            snow_r,
            crater_r,
            fuji_n,
            s_lo_col,
            snow_shade_c,
            snow_shade_c,
            snow_mat,
        );
    }

    // Layered rolling misty mountain range with smooth ukiyo-e ridge curves (z = -14..-11.6).
    let para_mid = snapshot.crane.x * 0.16;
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
            [0.10, 0.52, 0.0, 0.0],
        );
    }

    // Soft celestial disc + translucent halo + drifting layered clouds.
    let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
    let sun_pos = Vec3::new(rig.anchor_x + 7.2, 8.6, -17.2);
    let halo_outer = tr.col(pal.light, 0.0);
    let halo_inner = tr.col(pal.light, 0.24 + pal.night_factor * 0.10);
    tr.disc_xy(
        sun_pos,
        4.4,
        4.4,
        18,
        halo_inner,
        halo_outer,
        [1.0, 0.0, 0.0, 0.0],
    );
    let disc_col = tr.col(pal.light, 0.88);
    tr.disc_xy(
        Vec3::new(sun_pos.x, sun_pos.y, -17.0),
        1.45,
        1.45,
        20,
        disc_col,
        disc_col,
        [1.0, 0.0, 0.0, 0.0],
    );

    // Drifting soft cloud ribbons across Layer 1.
    let cloud_para = snapshot.crane.x * 0.12 + time_s * 0.18;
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
            [0.85, 0.15, 0.0, 0.0],
        );
        tr.disc_xy(
            Vec3::new(cx + w * 0.35, cy + 0.36, cz + 0.05),
            w * 0.58,
            0.44,
            10,
            cloud_col,
            tr.col(pal.cloud, 0.0),
            [0.85, 0.15, 0.0, 0.0],
        );
    }
}

fn build_layer2_midground(
    snapshot: &WorldSnapshot,
    pal: &DioramaPalette,
    time_s: f32,
    rig: &CameraRig,
    is_srgb: bool,
    mesh: &mut SceneMesh,
) {
    let span_x = rig.visible_half_w * 2.8 + 14.0;
    let x0 = rig.anchor_x - span_x;
    let x1 = rig.anchor_x + span_x;

    let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
    let hill_c = op.col(pal.hillside, 1.0);
    let wall_c = op.col(pal.pagoda_wall, 1.0);
    let roof_c = op.col(pal.pagoda_roof, 1.0);
    let torii_c = op.col(pal.torii_shadow, 1.0);
    let stone_c = op.col(pal.stone, 1.0);
    let window_c = op.col(pal.light, 1.0);

    // Cedar hills & smooth terraced slopes kept cleanly behind pagodas/shrines (z = -9.6..-8.9).
    let hill_shade_c = op.col(
        [
            pal.hillside[0] * 0.90,
            pal.hillside[1] * 0.92,
            pal.hillside[2] * 0.94,
        ],
        1.0,
    );
    let para_hill = snapshot.crane.x * 0.34;
    let hill_span = 9.8;
    let h_start = ((x0 + para_hill) / hill_span).floor() as i32 - 1;
    let h_end = ((x1 + para_hill) / hill_span).ceil() as i32 + 1;
    for idx in h_start..=h_end {
        let bx = idx as f32 * hill_span - para_hill;
        let peak_h = 2.0 + ((idx.abs() * 23) % 8) as f32 * 0.30;
        let z_plane = -9.6 + (idx.abs() % 2) as f32 * 0.65;
        let skew = 0.82 + ((idx.abs() * 13) % 5) as f32 * 0.09;
        op.rolling_ridge(
            bx - 2.6,
            bx + hill_span + 2.6,
            -0.35,
            z_plane,
            peak_h + 0.35,
            skew,
            14,
            hill_c,
            hill_shade_c,
            [0.0, 0.36, 0.0, 0.0],
        );
    }

    // Tiered Japanese pagodas & shrine roofs positioned cleanly in front of midground hills.
    let para_arch = snapshot.crane.x * 0.42;
    let arch_span = 18.0;
    let a_start = ((x0 + para_arch) / arch_span).floor() as i32 - 1;
    let a_end = ((x1 + para_arch) / arch_span).ceil() as i32 + 1;
    for idx in a_start..=a_end {
        let bx = idx as f32 * arch_span - para_arch;
        let z = -5.6 - (idx.abs() % 2) as f32 * 0.5;
        if idx % 2 == 0 {
            // Stone terrace foundation grounded down past pond level (never floating!).
            let y = 1.1;
            op.box_3d(
                Vec3::new(bx - 1.18, -0.35, z - 1.05),
                Vec3::new(bx + 1.18, y + 0.02, z + 1.05),
                stone_c,
                [0.0, 0.30, 0.0, 0.0],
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
                    [0.0, 0.28, 0.0, 0.0],
                );
                // Soft lit shoji window at dusk/night.
                if pal.night_factor > 0.10 {
                    op.box_3d(
                        Vec3::new(bx - w * 0.42, cur_y + h * 0.25, z + w + 0.01),
                        Vec3::new(bx + w * 0.42, cur_y + h * 0.72, z + w + 0.04),
                        window_c,
                        [0.85 * pal.night_factor, 0.20, 0.0, 0.0],
                    );
                }
                // Red railing accent on lower tier.
                op.box_3d(
                    Vec3::new(bx - w * 1.18, cur_y, z - w * 1.18),
                    Vec3::new(bx + w * 1.18, cur_y + 0.14, z + w * 1.18),
                    torii_c,
                    [0.0, 0.28, 0.0, 0.0],
                );
                op.pagoda_roof(
                    Vec3::new(bx, cur_y + h - 0.06, z),
                    w * 0.85,
                    w * 0.85,
                    w * 1.72,
                    w * 1.72,
                    0.44 * s,
                    roof_c,
                    [0.0, 0.28, 0.0, 0.0],
                );
                cur_y += h + 0.24 * s;
            }
            // Roof spire (sōrin).
            op.prism_segment(
                Vec3::new(bx, cur_y, z),
                Vec3::new(bx, cur_y + 1.05, z),
                0.08,
                0.02,
                6,
                roof_c,
                [0.0, 0.28, 0.0, 0.0],
            );
        } else {
            // Smaller hillside shrine pavilion with stone foundation grounded to water.
            let y = 0.9;
            op.box_3d(
                Vec3::new(bx - 1.42, -0.35, z - 0.96),
                Vec3::new(bx + 1.42, y + 0.04, z + 0.96),
                stone_c,
                [0.0, 0.30, 0.0, 0.0],
            );
            op.box_3d(
                Vec3::new(bx - 1.15, y, z - 0.8),
                Vec3::new(bx + 1.15, y + 0.95, z + 0.8),
                wall_c,
                [0.0, 0.30, 0.0, 0.0],
            );
            op.box_3d(
                Vec3::new(bx - 0.9, y + 0.85, z + 0.8),
                Vec3::new(bx + 0.9, y + 1.02, z + 0.88),
                torii_c,
                [0.0, 0.30, 0.0, 0.0],
            );
            op.pagoda_roof(
                Vec3::new(bx, y + 0.88, z),
                0.95,
                0.65,
                1.75,
                1.25,
                0.68,
                roof_c,
                [0.0, 0.30, 0.0, 0.0],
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
        [0.75, 0.10, 0.0, 0.0],
    );
    tr.quad_grad_y(
        Vec3::new(x0 + drift, 0.0, -8.5),
        Vec3::new(x1 + drift, 0.0, -8.5),
        Vec3::new(x1 + drift, 3.8, -8.5),
        Vec3::new(x0 + drift, 3.8, -8.5),
        tr.col(pal.fog, 0.28),
        fog_high,
        [0.75, 0.10, 0.0, 0.0],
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
    let op = MeshWriter::new(&mut mesh.opaque, is_srgb);
    let shallow_c = op.col(pal.water_shallow, 1.0);
    let deep_c = op.col(pal.water_deep, 1.0);

    // 3D pond plane with gentle shallow-to-deep depth gradient (`is_water = 1.0`).
    // Extended generously forward in +Z so mobile portrait views never show a bottom cutoff.
    let n = Vec3::Y.to_array();
    let mat = [0.05, 0.42, 1.0, 0.0];
    let p0 = Vec3::new(vis_min_x, WATER_Y, 22.0);
    let p1 = Vec3::new(vis_max_x, WATER_Y, 22.0);
    let p2 = Vec3::new(vis_max_x, WATER_Y, -16.2);
    let p3 = Vec3::new(vis_min_x, WATER_Y, -16.2);

    op.out.push(Vertex3D {
        pos: p0.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    op.out.push(Vertex3D {
        pos: p1.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    op.out.push(Vertex3D {
        pos: p2.to_array(),
        normal: n,
        color: shallow_c,
        material: mat,
    });
    op.out.push(Vertex3D {
        pos: p0.to_array(),
        normal: n,
        color: deep_c,
        material: mat,
    });
    op.out.push(Vertex3D {
        pos: p2.to_array(),
        normal: n,
        color: shallow_c,
        material: mat,
    });
    op.out.push(Vertex3D {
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
            [0.85, 0.08, 0.0, 0.0],
        );
        if t > 0.22 {
            let inner_r = radius * 0.56;
            tr.ring_xz(
                Vec3::new(ripple.x, WATER_Y + 0.028, ripple.z),
                inner_r,
                inner_r + 0.055,
                16,
                tr.col(pal.light, alpha * 0.65),
                [0.85, 0.08, 0.0, 0.0],
            );
        }
    }
}

fn build_layer3_gameplay(
    snapshot: &WorldSnapshot,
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
                op.prism_segment(cur, next, r0, r1, 6, stalk_c, [0.0, 0.14, 0.0, 0.0]);
                // Bamboo joint node ring.
                op.prism_segment(
                    next.add(Vec3::new(0.0, -0.02, 0.0)),
                    next.add(Vec3::new(0.0, 0.03, 0.0)),
                    r1 * 1.24,
                    r1 * 1.18,
                    6,
                    node_c,
                    [0.0, 0.14, 0.0, 0.0],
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
                    op.tri(next, tip, edge, node_c, [0.05, 0.14, 0.0, 0.0]);
                    op.tri(next, edge, tip, node_c, [0.05, 0.14, 0.0, 0.0]);
                }
                cur = next;
            }
        }
    }

    // Subtle soft mossy reflections beneath bamboo roots.
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        for bamboo in &snapshot.bamboos {
            if bamboo.x < vis_min_x - 2.0 || bamboo.x > vis_max_x + 2.0 {
                continue;
            }
            let z = if bamboo.id % 2 == 0 { -0.55 } else { 0.48 };
            let shimmer = (time_s * 1.4 + bamboo.id as f32 * 0.9).sin() * 0.05;
            let refl_c = tr.col(pal.bamboo, 0.16);
            let refl_fade = tr.col(pal.bamboo, 0.0);
            tr.disc_xz(
                Vec3::new(bamboo.x + shimmer, WATER_Y + 0.014, z + 0.85),
                0.15,
                1.05,
                8,
                refl_c,
                refl_fade,
                [0.45, 0.06, 0.0, 0.0],
            );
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

            // Oval cedar apron & warm steaming thermal pool inset.
            op.disc_xz(
                Vec3::new(cx, WATER_Y + 0.11, 0.0),
                rx * 1.06,
                rz * 1.06,
                16,
                cedar_c,
                cedar_c,
                [0.0, 0.12, 0.0, 0.0],
            );
            op.disc_xz(
                Vec3::new(cx, WATER_Y + 0.15, 0.0),
                rx * 0.92,
                rz * 0.88,
                16,
                pool_c,
                pool_c,
                [0.35, 0.08, 1.0, 0.0],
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
                    [0.0, 0.12, 0.0, 0.0],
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
                    [0.9, 0.08, 0.0, 0.0],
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

            // Twin 12-sided tapered cylindrical vermilion pillars forming an authentic 3D Torii arch.
            if gap_bottom > WATER_Y {
                for z in [z_back, z_front] {
                    // Rounded stone base plinth (*kamebara*).
                    op.prism_segment(
                        Vec3::new(gate.x, WATER_Y - 0.04, z),
                        Vec3::new(gate.x, WATER_Y + 0.38, z),
                        hw * 1.18,
                        hw * 1.02,
                        12,
                        stone_c,
                        [0.0, 0.14, 0.0, 0.0],
                    );
                    op.prism_segment(
                        Vec3::new(gate.x, WATER_Y + 0.34, z),
                        Vec3::new(gate.x, gap_bottom, z),
                        hw * 0.90,
                        hw * 0.78,
                        12,
                        torii_c,
                        [0.0, 0.12, 0.0, 0.0],
                    );
                }
                // Lower cross-sill connecting twin pillars cleanly at exact bottom hitbox edge.
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.14, gap_bottom - 0.22, z_back - 0.26),
                    Vec3::new(gate.x + hw + 0.14, gap_bottom, z_front + 0.26),
                    torii_c,
                    [0.0, 0.12, 0.0, 0.0],
                );
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.18, gap_bottom - 0.08, z_back - 0.30),
                    Vec3::new(gate.x + hw + 0.18, gap_bottom, z_front + 0.30),
                    cap_c,
                    [0.0, 0.12, 0.0, 0.0],
                );
            }

            if gap_top < CEILING_Y {
                // Upper frame: twin 12-sided tapered pillars rising to a gracefully curved upturned kasagi.
                let beam_top_y = (CEILING_Y + 0.35).max(gap_top + 1.05);
                for z in [z_back, z_front] {
                    op.prism_segment(
                        Vec3::new(gate.x, gap_top + 0.16, z),
                        Vec3::new(gate.x, beam_top_y - 0.12, z),
                        hw * 0.84,
                        hw * 0.74,
                        12,
                        torii_c,
                        [0.0, 0.12, 0.0, 0.0],
                    );
                }
                // Lower edge marker beam right at exact `gap_top` hitbox edge.
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.24, gap_top, z_back - 0.34),
                    Vec3::new(gate.x + hw + 0.24, gap_top + 0.22, z_front + 0.34),
                    torii_c,
                    [0.0, 0.12, 0.0, 0.0],
                );
                op.box_3d(
                    Vec3::new(gate.x - hw - 0.26, gap_top, z_back - 0.36),
                    Vec3::new(gate.x + hw + 0.26, gap_top + 0.07, z_front + 0.36),
                    cap_c,
                    [0.0, 0.12, 0.0, 0.0],
                );
                // Gracefully curved upturned multi-segment *kasagi* & dark *shimaki* cap.
                let segs = 7usize;
                let span_z = (z_front + 0.82) - (z_back - 0.82);
                let z0 = z_back - 0.82;
                let hw_k = hw + 0.44;
                for s in 0..segs {
                    let t0 = s as f32 / segs as f32;
                    let t1 = (s + 1) as f32 / segs as f32;
                    let u0 = t0 * 2.0 - 1.0;
                    let u1 = t1 * 2.0 - 1.0;
                    let lift0 = u0 * u0 * 0.28;
                    let lift1 = u1 * u1 * 0.28;
                    let za = z0 + span_z * t0;
                    let zb = z0 + span_z * t1;
                    let ya = beam_top_y - 0.18 + lift0;
                    let yb = beam_top_y - 0.18 + lift1;
                    let xm0 = gate.x - hw_k;
                    let xm1 = gate.x + hw_k;
                    let h_beam = 0.24;
                    let h_cap = 0.14;

                    // Vermilion kasagi segment (front, back, bottom, sides).
                    let a00 = Vec3::new(xm0, ya, za);
                    let a10 = Vec3::new(xm1, ya, za);
                    let a11 = Vec3::new(xm1, ya + h_beam, za);
                    let a01 = Vec3::new(xm0, ya + h_beam, za);
                    let b00 = Vec3::new(xm0, yb, zb);
                    let b10 = Vec3::new(xm1, yb, zb);
                    let b11 = Vec3::new(xm1, yb + h_beam, zb);
                    let b01 = Vec3::new(xm0, yb + h_beam, zb);
                    op.quad(a00, b00, b01, a01, torii_c, [0.0, 0.12, 0.0, 0.0]);
                    op.quad(b10, a10, a11, b11, torii_c, [0.0, 0.12, 0.0, 0.0]);
                    op.quad(a00, a10, b10, b00, torii_c, [0.0, 0.12, 0.0, 0.0]);
                    if s == 0 {
                        op.quad(a10, a00, a01, a11, torii_c, [0.0, 0.12, 0.0, 0.0]);
                    }
                    if s + 1 == segs {
                        op.quad(b00, b10, b11, b01, torii_c, [0.0, 0.12, 0.0, 0.0]);
                    }

                    // Dark curved shimaki crown resting seamlessly on top.
                    let c_pad = 0.06;
                    let c00 = Vec3::new(xm0 - c_pad, ya + h_beam, za);
                    let c10 = Vec3::new(xm1 + c_pad, ya + h_beam, za);
                    let c11 = Vec3::new(xm1 + c_pad, ya + h_beam + h_cap, za);
                    let c01 = Vec3::new(xm0 - c_pad, ya + h_beam + h_cap, za);
                    let d00 = Vec3::new(xm0 - c_pad, yb + h_beam, zb);
                    let d10 = Vec3::new(xm1 + c_pad, yb + h_beam, zb);
                    let d11 = Vec3::new(xm1 + c_pad, yb + h_beam + h_cap, zb);
                    let d01 = Vec3::new(xm0 - c_pad, yb + h_beam + h_cap, zb);
                    op.quad(c00, d00, d01, c01, cap_c, [0.0, 0.12, 0.0, 0.0]);
                    op.quad(d10, c10, c11, d11, cap_c, [0.0, 0.12, 0.0, 0.0]);
                    op.quad(c01, d01, d11, c11, cap_c, [0.0, 0.12, 0.0, 0.0]);
                    if s == 0 {
                        op.quad(c10, c00, c01, c11, cap_c, [0.0, 0.12, 0.0, 0.0]);
                    }
                    if s + 1 == segs {
                        op.quad(d00, d10, d11, d01, cap_c, [0.0, 0.12, 0.0, 0.0]);
                    }
                }
            }
        }
    }

    // Subtle waterline contact foam collars & inverted pond reflections beneath Torii gates.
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
            let shimmer = (time_s * 1.6 + gate.id as f32 * 0.7).sin() * 0.04;
            if gap_bottom > WATER_Y {
                let foam_c = tr.col(pal.water_foam, 0.28);
                for z in [z_back, z_front] {
                    tr.ring_xz(
                        Vec3::new(gate.x, WATER_Y + 0.022, z),
                        hw * 1.06,
                        hw * 1.56,
                        14,
                        foam_c,
                        [0.55, 0.08, 0.0, 0.0],
                    );
                }
            }
            // Soft inverted vermilion Torii reflection shimmering on the pond surface.
            let refl_in = tr.col(pal.torii, 0.18);
            let refl_out = tr.col(pal.torii, 0.0);
            for z in [z_back, z_front] {
                tr.disc_xz(
                    Vec3::new(gate.x + shimmer, WATER_Y + 0.015, z + 1.05),
                    hw * 1.35,
                    1.45,
                    10,
                    refl_in,
                    refl_out,
                    [0.5, 0.06, 0.0, 0.0],
                );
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

    // 4. 3D Hanging Lanterns (*Chōchin*) swinging by `lantern.angle`.
    for lantern in &snapshot.lanterns {
        if lantern.x < vis_min_x - 2.0 || lantern.x > vis_max_x + 2.0 {
            continue;
        }
        let (sa, ca) = lantern.angle.sin_cos();
        let up = Vec3::new(-sa, ca, 0.0);
        let center = Vec3::new(lantern.x, lantern.y, 0.0);
        let anchor = Vec3::new(lantern.anchor_x, lantern.anchor_y, 0.0);
        let top = center.add(up.scale(LANTERN_RADIUS * 0.96));
        let mid_hi = center.add(up.scale(LANTERN_RADIUS * 0.42));
        let mid_lo = center.add(up.scale(-LANTERN_RADIUS * 0.42));
        let bot = center.add(up.scale(-LANTERN_RADIUS * 0.96));

        {
            let mut op = MeshWriter::new(&mut mesh.opaque, is_srgb);
            let rope_c = op.col(hex_to_srgb_rgb(SUMI_INK), 1.0);
            let lantern_c = op.col(pal.lantern_body, 1.0);
            let rib_c = op.col(pal.torii_shadow, 1.0);
            let emissive = 0.55 + pal.lantern_glow * 0.45;

            op.prism_segment(anchor, top, 0.022, 0.022, 5, rope_c, [0.0, 0.10, 0.0, 0.0]);
            // Top & bottom dark wooden rims.
            op.prism_segment(
                top,
                top.add(up.scale(0.09)),
                LANTERN_RADIUS * 0.56,
                LANTERN_RADIUS * 0.48,
                8,
                rope_c,
                [0.0, 0.10, 0.0, 0.0],
            );
            op.prism_segment(
                bot.add(up.scale(-0.09)),
                bot,
                LANTERN_RADIUS * 0.42,
                LANTERN_RADIUS * 0.52,
                8,
                rope_c,
                [0.0, 0.10, 0.0, 0.0],
            );
            // Octagonal ribbed paper body.
            op.prism_segment(
                bot,
                mid_lo,
                LANTERN_RADIUS * 0.54,
                LANTERN_RADIUS * 0.86,
                8,
                lantern_c,
                [emissive, 0.06, 0.0, 0.0],
            );
            op.prism_segment(
                mid_lo,
                mid_hi,
                LANTERN_RADIUS * 0.86,
                LANTERN_RADIUS * 0.86,
                8,
                lantern_c,
                [emissive, 0.06, 0.0, 0.0],
            );
            op.prism_segment(
                mid_hi,
                top,
                LANTERN_RADIUS * 0.86,
                LANTERN_RADIUS * 0.54,
                8,
                lantern_c,
                [emissive, 0.06, 0.0, 0.0],
            );
            // Subtle horizontal bamboo rib accents.
            op.prism_segment(
                mid_lo.add(up.scale(-0.02)),
                mid_lo.add(up.scale(0.02)),
                LANTERN_RADIUS * 0.89,
                LANTERN_RADIUS * 0.89,
                8,
                rib_c,
                [0.2, 0.06, 0.0, 0.0],
            );
            op.prism_segment(
                mid_hi.add(up.scale(-0.02)),
                mid_hi.add(up.scale(0.02)),
                LANTERN_RADIUS * 0.89,
                LANTERN_RADIUS * 0.89,
                8,
                rib_c,
                [0.2, 0.06, 0.0, 0.0],
            );
        }

        // Translucent warm amber halo (restrained soft glow, stronger at Sunset/Night)
        // plus soft shimmering amber reflection on the pond surface below.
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
            [1.0, 0.0, 0.0, 0.0],
        );
        let shimmer = (time_s * 2.2 + lantern.id as f32 * 1.3).sin() * 0.07;
        let refl_alpha = 0.15 + pal.lantern_glow * 0.06;
        tr.disc_xz(
            Vec3::new(center.x + shimmer, WATER_Y + 0.017, 0.85),
            LANTERN_RADIUS * 1.9,
            1.35,
            12,
            tr.col(pal.lantern_body, refl_alpha),
            tr.col(pal.lantern_body, 0.0),
            [0.95, 0.04, 0.0, 0.0],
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

    // 6. Flowing translucent *washi* wind ribbons driven by `snapshot.wind_x`.
    {
        let mut tr = MeshWriter::new(&mut mesh.translucent, is_srgb);
        let speed = 1.6 + snapshot.wind_x.abs() * 0.9;
        let dir = if snapshot.wind_x >= 0.0 { 1.0 } else { -1.0 };
        let ribbon_c = tr.col(pal.light, 0.28);
        let ribbon_fade = tr.col(pal.light, 0.0);

        for i in 0..4 {
            let phase = (time_s * speed * 0.16 * dir + i as f32 * 0.27).rem_euclid(1.0);
            let rx = vis_min_x + phase * (vis_max_x - vis_min_x);
            let base_y = 2.0 + i as f32 * 2.1;
            let rz = -0.65 + (i % 2) as f32 * 1.45;
            let segs = 10;
            let len = 3.2;
            for s in 0..segs {
                let t0 = s as f32 / segs as f32;
                let t1 = (s + 1) as f32 / segs as f32;
                let x0 = rx + t0 * len;
                let x1 = rx + t1 * len;
                let y0 =
                    base_y + (t0 * std::f32::consts::TAU + time_s * 2.4 + i as f32).sin() * 0.24;
                let y1 =
                    base_y + (t1 * std::f32::consts::TAU + time_s * 2.4 + i as f32).sin() * 0.24;
                let half_h = 0.055 * (t0 * std::f32::consts::PI).sin().max(0.2);
                let c = if s == 0 || s + 1 == segs {
                    ribbon_fade
                } else {
                    ribbon_c
                };
                tr.quad(
                    Vec3::new(x0, y0 - half_h, rz),
                    Vec3::new(x1, y1 - half_h, rz),
                    Vec3::new(x1, y1 + half_h, rz),
                    Vec3::new(x0, y0 + half_h, rz),
                    c,
                    [0.95, 0.05, 0.0, 0.0],
                );
            }
        }
    }

    // 7. 3D Origami Paper Crane (with hinged left/right wings, crease contrast, & wetness shift).
    build_origami_crane(snapshot, pal, time_s, is_srgb, mesh);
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

    // Subtle crisp material so paper facets catch directional sunlight sharply.
    let paper_mat = [0.16, 0.0, 0.0, wet];

    let hw = CRANE_VISUAL_HALF_W * 1.58;
    let hh = CRANE_VISUAL_HALF_H * 1.50;
    let (sp, cp) = crane.pitch.sin_cos();

    // Local crane coords: +X nose/forward, +Y up, +Z toward viewer (left wing near, right wing far).
    let xform = |p: Vec3| -> Vec3 {
        Vec3::new(
            crane.x + p.x * cp - p.y * sp,
            crane.y + p.x * sp + p.y * cp,
            p.z,
        )
    };

    // Wing articulation: dynamic flap + slight upward dihedral for crisp readability + dive tuck + stall flutter.
    let dive_tuck = if crane.diving { 0.34 } else { 1.0 };
    let flutter = if crane.stalling {
        (time_s * 28.0).sin() * 0.36
    } else {
        0.0
    };
    let raw_flap = (crane.wing_angle + 0.28) * dive_tuck + flutter;
    let wing_span = if crane.diving { 0.68 } else { 1.24 };
    let sweep_back = if crane.diving { -hw * 0.65 } else { -hw * 0.26 };

    let wing_lift = raw_flap.sin() * wing_span * 0.88 + if crane.diving { 0.05 } else { 0.18 };
    let wing_z = raw_flap.cos().abs().max(0.38) * wing_span * 0.90;

    // Core folded diamond body vertices.
    let nose_base = xform(Vec3::new(hw * 0.58, hh * 0.08, 0.0));
    let tail_base = xform(Vec3::new(-hw * 0.62, hh * 0.14, 0.0));
    let dorsal = xform(Vec3::new(0.0, hh * 0.42, 0.0));
    let belly = xform(Vec3::new(0.04, -hh * 0.48, 0.0));
    let flank_near = xform(Vec3::new(0.0, hh * 0.02, 0.24));
    let flank_far = xform(Vec3::new(0.0, hh * 0.02, -0.24));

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

    // Elevated folded neck, head & vermilion beak/crown.
    let neck_tip = xform(Vec3::new(hw * 0.96, hh * 0.68, 0.0));
    let head_back = xform(Vec3::new(hw * 0.80, hh * 0.78, 0.0));
    let beak_tip = xform(Vec3::new(hw * 1.32, hh * 0.52, 0.0));

    op.tri(nose_base, neck_tip, flank_near, upper_c, paper_mat);
    op.tri(neck_tip, nose_base, flank_far, far_c, paper_mat);
    op.tri(head_back, beak_tip, neck_tip, accent_c, paper_mat);
    op.tri(beak_tip, head_back, neck_tip, accent_c, paper_mat);

    // Sweeping origami tail fin.
    let tail_tip = xform(Vec3::new(-hw * 1.38, hh * 0.76, 0.0));
    let tail_mid = xform(Vec3::new(-hw * 0.92, hh * 0.10, 0.0));
    op.tri(tail_base, tail_mid, tail_tip, body_c, paper_mat);
    op.tri(tail_mid, tail_base, tail_tip, far_c, paper_mat);

    // Hinged near wing (+Z) — 2-segment origami fold.
    let w_root_f = xform(Vec3::new(hw * 0.36, hh * 0.12, 0.18));
    let w_root_b = xform(Vec3::new(-hw * 0.42, hh * 0.10, 0.16));
    let w_mid_f = xform(Vec3::new(
        hw * 0.10 + sweep_back * 0.25,
        hh * 0.18 + wing_lift * 0.58,
        0.18 + wing_z * 0.52,
    ));
    let w_mid_b = xform(Vec3::new(
        -hw * 0.36 + sweep_back * 0.25,
        hh * 0.12 + wing_lift * 0.48,
        0.16 + wing_z * 0.48,
    ));
    let w_tip = xform(Vec3::new(sweep_back, hh * 0.24 + wing_lift, 0.20 + wing_z));

    op.quad(w_root_b, w_root_f, w_mid_f, w_mid_b, upper_c, paper_mat);
    op.quad(w_mid_b, w_root_b, w_root_f, w_mid_f, body_c, paper_mat);
    op.tri(w_mid_b, w_mid_f, w_tip, upper_c, paper_mat);
    op.tri(w_mid_f, w_mid_b, w_tip, body_c, paper_mat);

    // Hinged far wing (-Z).
    let fw_root_f = xform(Vec3::new(hw * 0.36, hh * 0.12, -0.18));
    let fw_root_b = xform(Vec3::new(-hw * 0.42, hh * 0.10, -0.16));
    let fw_mid_f = xform(Vec3::new(
        hw * 0.10 + sweep_back * 0.25,
        hh * 0.18 + wing_lift * 0.58,
        -0.18 - wing_z * 0.52,
    ));
    let fw_mid_b = xform(Vec3::new(
        -hw * 0.36 + sweep_back * 0.25,
        hh * 0.12 + wing_lift * 0.48,
        -0.16 - wing_z * 0.48,
    ));
    let fw_tip = xform(Vec3::new(sweep_back, hh * 0.24 + wing_lift, -0.20 - wing_z));

    op.quad(fw_root_f, fw_root_b, fw_mid_b, fw_mid_f, far_c, paper_mat);
    op.quad(fw_mid_f, fw_mid_b, fw_root_b, fw_root_f, far_c, paper_mat);
    op.tri(fw_mid_f, fw_mid_b, fw_tip, far_c, paper_mat);
    op.tri(fw_mid_b, fw_mid_f, fw_tip, body_c, paper_mat);

    // Crisp subtle dark sumi fold crease along dorsal ridge & leading wing edge
    // so the origami silhouette stays unmistakably legible on `#F4EDE1` Dawn sky.
    op.prism_segment(
        tail_base,
        dorsal,
        0.016,
        0.016,
        4,
        crease_c,
        [0.0, 0.0, 0.0, 0.0],
    );
    op.prism_segment(
        dorsal,
        nose_base,
        0.016,
        0.016,
        4,
        crease_c,
        [0.0, 0.0, 0.0, 0.0],
    );
    op.prism_segment(
        w_root_f,
        w_mid_f,
        0.012,
        0.012,
        4,
        crease_c,
        [0.0, 0.0, 0.0, 0.0],
    );
    op.prism_segment(
        w_mid_f,
        w_tip,
        0.012,
        0.008,
        4,
        crease_c,
        [0.0, 0.0, 0.0, 0.0],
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
                [0.0, 0.08, 0.0, 0.0],
            );
            op.boulder(
                Vec3::new(bx + 0.52, WATER_Y + 0.01, z + 0.14),
                0.34,
                0.16,
                0.26,
                stone_dark_c,
                [0.0, 0.08, 0.0, 0.0],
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
                    [0.04, 0.08, 0.0, 0.0],
                );
                op.tri(
                    mid.sub(w1),
                    mid.add(w1),
                    tip,
                    reed_tip_c,
                    [0.04, 0.08, 0.0, 0.0],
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
    fn vertex3d_layout_is_56_bytes_and_aligned() {
        assert_eq!(std::mem::size_of::<Vertex3D>(), 56);
        assert_eq!(std::mem::size_of::<Vertex3D>() % 4, 0);
    }

    #[test]
    fn diorama_mesh_builds_opaque_and_translucent_triangles_with_finite_values() {
        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(1280, 720);

        let mut mesh = SceneMesh::default();
        build_diorama_mesh(&snap, &fx, &rig, &[], true, &mut mesh);

        assert!(
            !mesh.opaque.is_empty(),
            "opaque geometry should be non-empty"
        );
        assert!(
            !mesh.translucent.is_empty(),
            "translucent geometry should be non-empty"
        );
        assert_eq!(mesh.opaque.len() % 3, 0);
        assert_eq!(mesh.translucent.len() % 3, 0);

        for v in mesh.opaque.iter().chain(mesh.translucent.iter()) {
            assert!(v.pos.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|c| c.is_finite()));
            assert!(v
                .color
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(v.material.iter().all(|c| c.is_finite()));
        }
    }

    #[test]
    fn water_extends_for_portrait_and_midground_architecture_is_grounded() {
        let sim = Simulation::new(42, GameMode::Classic);
        let snap = sim.snapshot();
        let mut fx = VisualEffects::new(false);
        fx.reset(&snap);
        let rig = fx.camera_rig(390, 844);

        let mut mesh = SceneMesh::default();
        build_diorama_mesh(&snap, &fx, &rig, &[], true, &mut mesh);

        let max_water_z = mesh
            .opaque
            .iter()
            .filter(|v| v.material[2] > 0.5)
            .map(|v| v.pos[2])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_water_z >= 20.0,
            "pond water must extend past z=20 for portrait framing, got {max_water_z}"
        );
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
}
