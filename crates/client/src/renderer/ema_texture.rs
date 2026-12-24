//! Procedural *ema* cedar plaque texture cache (256x128 RGBA).
//!
//! On `wasm32`, plaques are rendered onto an offscreen 2D `<canvas>` with warm cedar grain,
//! a subtle inner border, optional vermilion personal-best *hanko* accent, and centered sumi ink
//! serif text (Cyrillic & Latin friendly). On native targets and as an error fallback, a pure-Rust
//! deterministic cedar RGBA generator produces the exact `256 * 128 * 4` byte layout.

pub const EMA_TEX_W: u32 = 256;
pub const EMA_TEX_H: u32 = 128;
/// Bytes per texture row (`256 * 4 = 1024`, aligned to `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` = 256).
pub const EMA_BYTES_PER_ROW: u32 = EMA_TEX_W * 4;

const MAX_CACHE_ENTRIES: usize = 16;

struct CachedEma {
    key: (String, bool),
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

/// Bounded LRU cache of GPU cedar *ema* textures keyed by `(label, is_personal_best)`.
pub struct EmaTextureCache {
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    entries: Vec<CachedEma>,
}

impl EmaTextureCache {
    pub fn new(device: &wgpu::Device, bgl: wgpu::BindGroupLayout) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("kaze-ema-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Self {
            bgl,
            sampler,
            entries: Vec::with_capacity(MAX_CACHE_ENTRIES),
        }
    }

    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        is_personal_best: bool,
    ) -> &wgpu::BindGroup {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.key.0 == label && entry.key.1 == is_personal_best)
        {
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
            return &self.entries[self.entries.len() - 1].bind_group;
        }

        if self.entries.len() >= MAX_CACHE_ENTRIES {
            self.entries.remove(0);
        }

        let rgba = render_ema_rgba(label, is_personal_best);
        let size = wgpu::Extent3d {
            width: EMA_TEX_W,
            height: EMA_TEX_H,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kaze-ema-plaque-tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(EMA_BYTES_PER_ROW),
                rows_per_image: Some(EMA_TEX_H),
            },
            size,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kaze-ema-plaque-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.entries.push(CachedEma {
            key: (label.to_owned(), is_personal_best),
            _texture: texture,
            bind_group,
        });
        &self.entries[self.entries.len() - 1].bind_group
    }
}

/// Computes an auto-fitted serif font size (`18.0..=30.0` px) for Cyrillic/Latin labels
/// centered inside the `256x128` *ema* cedar plaque.
pub fn compute_ema_font_px(label: &str) -> f32 {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return 28.0;
    }

    let mut units = 0.0_f32;
    for ch in trimmed.chars() {
        let w = match ch {
            'i' | 'l' | 'I' | '!' | '.' | ',' | ':' | ';' | '\'' | ' ' | '-' | 'і' | 'ї' | 'І'
            | 'Ї' => 0.38,
            'W' | 'M' | 'Ш' | 'Щ' | 'Ж' | 'Ю' | 'Ф' | 'М' | 'Д' | 'm' | 'w' | 'ш' | 'щ' | 'ж'
            | 'ю' => 0.88,
            c if c.is_uppercase() => 0.70,
            _ => 0.56,
        };
        units += w;
    }

    // Keep text comfortably inside horizontal cedar margins (~208px usable width).
    let usable_width = 208.0_f32;
    let ideal = if units > 0.0 {
        usable_width / units
    } else {
        28.0
    };
    ideal.clamp(18.0, 30.0)
}

fn stable_hash(seed: u64) -> u64 {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn label_seed(label: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for b in label.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// Deterministic warm cedar plaque RGBA (`256 * 128 * 4` bytes) used on native targets
/// and when the browser 2D canvas context is unavailable.
pub fn generate_cedar_fallback_rgba(label: &str, is_personal_best: bool) -> Vec<u8> {
    let total_bytes = (EMA_TEX_W * EMA_TEX_H * 4) as usize;
    let mut rgba = vec![0_u8; total_bytes];
    let seed = label_seed(label);
    let phase = ((seed & 0xFF) as f32) * 0.024;
    let char_count = label.trim().chars().count().min(14) as u32;

    for y in 0..EMA_TEX_H {
        let yf = y as f32 / EMA_TEX_H as f32;
        // Subtle vertical wood warmth gradient (slightly warmer across the center).
        let center_glow = 1.0 - (yf - 0.5).abs() * 0.14;
        for x in 0..EMA_TEX_W {
            let xf = x as f32 / EMA_TEX_W as f32;
            let warp = ((xf * 4.8 + phase).sin() * 0.45 + (xf * 11.3 - phase).cos() * 0.25) * 0.04;
            let ring = (((yf + warp) * 28.0).sin() * 0.5 + 0.5).powf(0.8);
            let fine = ((stable_hash((x as u64) * 31 + (y as u64) * 977 + (seed & 0xFFF)) & 0xFF)
                as f32)
                / 255.0;
            let grain = ring * 0.72 + fine * 0.28;

            // Warm unbleached washi-cedar tone around #E9D8BE..#D4B994.
            let mut r = (206.0 + grain * 30.0) * center_glow;
            let mut g = (182.0 + grain * 29.0) * center_glow;
            let mut b = (146.0 + grain * 26.0) * center_glow;

            // Subtle dark cedar inner border (inset 7..9 px).
            let dx = x.min(EMA_TEX_W - 1 - x);
            let dy = y.min(EMA_TEX_H - 1 - y);
            let d_edge = dx.min(dy);
            if d_edge <= 1 {
                r *= 0.62;
                g *= 0.58;
                b *= 0.54;
            } else if (6..=8).contains(&d_edge) {
                r *= 0.70;
                g *= 0.65;
                b *= 0.60;
            }

            // Quiet hanging-cord eyelet dot near top center.
            let hx = x as f32 - (EMA_TEX_W as f32 * 0.5);
            let hy = y as f32 - 18.0;
            if hx * hx + hy * hy <= 28.0 {
                r = 66.0;
                g = 56.0;
                b = 46.0;
            }

            // Simple deterministic sumi-ink glyph hint centered on the plaque.
            if char_count > 0 && (56..=72).contains(&y) {
                let total_w = (char_count * 12).min(184);
                let start_x = (EMA_TEX_W - total_w) / 2;
                if x >= start_x && x < start_x + total_w {
                    let local_x = x - start_x;
                    let cell = local_x / 12;
                    let within = local_x % 12;
                    let glyph_bits = stable_hash(seed ^ (cell as u64).wrapping_mul(131));
                    let row_band = (y - 56) / 4;
                    let stroke_on = (2..=8).contains(&within)
                        && ((glyph_bits >> (row_band * 3 + (within % 3))) & 1 == 1);
                    if stroke_on {
                        r = 42.0;
                        g = 38.0;
                        b = 34.0;
                    }
                }
            }

            // Optional vermilion personal-best hanko stamp in bottom-right corner.
            if is_personal_best {
                let in_outer = (212..=236).contains(&x) && (86..=110).contains(&y);
                let in_inner = (216..=232).contains(&x) && (90..=106).contains(&y);
                let in_mark =
                    (x == 224 && (92..=104).contains(&y)) || (y == 98 && (218..=230).contains(&x));
                if in_outer && (!in_inner || in_mark) {
                    r = 200.0;
                    g = 75.0;
                    b = 49.0;
                }
            }

            let idx = ((y * EMA_TEX_W + x) * 4) as usize;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }

    rgba
}

fn render_ema_rgba(label: &str, is_personal_best: bool) -> Vec<u8> {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(bytes) = render_ema_rgba_wasm(label, is_personal_best) {
            return bytes;
        }
    }
    generate_cedar_fallback_rgba(label, is_personal_best)
}

#[cfg(target_arch = "wasm32")]
fn render_ema_rgba_wasm(label: &str, is_personal_best: bool) -> Option<Vec<u8>> {
    use wasm_bindgen::JsCast;

    let window = web_sys::window()?;
    let document = window.document()?;
    let canvas: web_sys::HtmlCanvasElement =
        document.create_element("canvas").ok()?.dyn_into().ok()?;
    canvas.set_width(EMA_TEX_W);
    canvas.set_height(EMA_TEX_H);

    let ctx: web_sys::CanvasRenderingContext2d = canvas.get_context("2d").ok()??.dyn_into().ok()?;

    let w = EMA_TEX_W as f64;
    let h = EMA_TEX_H as f64;

    // Warm cedar wood background.
    ctx.set_fill_style_str("#E5D1B3");
    ctx.fill_rect(0.0, 0.0, w, h);

    // Horizontal organic cedar grain lines.
    let seed = label_seed(label);
    for i in 0..22_u32 {
        let base_y = (i as f64 / 22.0) * h + 2.0;
        let phase = ((seed.wrapping_add(u64::from(i) * 97)) & 0xFF) as f64 * 0.05;
        let shade = if i % 3 == 0 {
            "rgba(138, 104, 68, 0.16)"
        } else {
            "rgba(164, 126, 86, 0.10)"
        };
        ctx.set_stroke_style_str(shade);
        ctx.set_line_width(if i % 4 == 0 { 2.0 } else { 1.1 });
        ctx.begin_path();
        ctx.move_to(0.0, base_y + phase.sin() * 2.5);
        ctx.quadratic_curve_to(
            w * 0.5,
            base_y - phase.cos() * 3.0,
            w,
            base_y + (phase + 1.2).sin() * 2.0,
        );
        ctx.stroke();
    }

    // Subtle dark cedar inner border.
    ctx.set_stroke_style_str("#8E6E4A");
    ctx.set_line_width(3.0);
    ctx.stroke_rect(7.0, 7.0, w - 14.0, h - 14.0);

    ctx.set_stroke_style_str("rgba(92, 68, 44, 0.45)");
    ctx.set_line_width(1.0);
    ctx.stroke_rect(12.0, 12.0, w - 24.0, h - 24.0);

    // Quiet hanging-cord eyelet near top center.
    ctx.set_fill_style_str("#44392E");
    ctx.begin_path();
    let _ = ctx.arc(w * 0.5, 21.0, 4.5, 0.0, std::f64::consts::TAU);
    ctx.fill();

    // Optional vermilion personal-best hanko stamp.
    if is_personal_best {
        ctx.set_fill_style_str("#C84B31");
        ctx.fill_rect(210.0, 84.0, 26.0, 26.0);
        ctx.set_stroke_style_str("#FAF5EC");
        ctx.set_line_width(2.0);
        ctx.stroke_rect(214.0, 88.0, 18.0, 18.0);
        ctx.begin_path();
        ctx.move_to(223.0, 91.0);
        ctx.line_to(223.0, 103.0);
        ctx.move_to(217.0, 97.0);
        ctx.line_to(229.0, 97.0);
        ctx.stroke();
    }

    // Centered sumi ink text in warm serif stack (Cyrillic + Latin).
    let font_px = compute_ema_font_px(label);
    let font = format!(
        "600 {font_px:.1}px \"Iowan Old Style\", \"Palatino Linotype\", \"Book Antiqua\", \"Noto Serif\", Georgia, serif"
    );
    ctx.set_font(&font);
    ctx.set_fill_style_str("#2A2622");
    ctx.set_text_align("center");
    ctx.set_text_baseline("middle");
    let display = label.trim();
    let text_y = if is_personal_best { h * 0.52 } else { h * 0.55 };
    let _ = ctx.fill_text_with_max_width(display, w * 0.5, text_y, 208.0);

    let img_data = ctx.get_image_data(0.0, 0.0, w, h).ok()?;
    let bytes = img_data.data().0;
    if bytes.len() == (EMA_TEX_W * EMA_TEX_H * 4) as usize {
        Some(bytes)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_and_row_alignment_are_wgpu_safe() {
        assert_eq!(EMA_TEX_W, 256);
        assert_eq!(EMA_TEX_H, 128);
        assert_eq!(EMA_BYTES_PER_ROW, 1024);
        assert_eq!(EMA_BYTES_PER_ROW % 256, 0);
    }

    #[test]
    fn font_size_auto_fits_latin_and_cyrillic_labels() {
        let empty = compute_ema_font_px("");
        let short = compute_ema_font_px("KAZE");
        let cyrillic = compute_ema_font_px("Олександр");
        let very_long = compute_ema_font_px("ШляхетнийЖуравельНадВодою");

        assert!((18.0..=30.0).contains(&empty));
        assert!((18.0..=30.0).contains(&short));
        assert!((18.0..=30.0).contains(&cyrillic));
        assert!((18.0..=30.0).contains(&very_long));
        assert!(short >= cyrillic);
        assert!(cyrillic >= very_long);
    }

    #[test]
    fn fallback_rgba_is_exact_length_and_deterministic() {
        let a = generate_cedar_fallback_rgba("Sora", false);
        let b = generate_cedar_fallback_rgba("Sora", false);
        let c = generate_cedar_fallback_rgba("Sora", true);
        let d = generate_cedar_fallback_rgba("Кірі", false);

        assert_eq!(a.len(), (EMA_TEX_W * EMA_TEX_H * 4) as usize);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        // All pixels should be opaque.
        assert!(a.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        // Personal best stamp pixel at (213, 87) is vermilion #C84B31.
        let idx = ((87 * EMA_TEX_W + 213) * 4) as usize;
        assert_eq!(&c[idx..idx + 4], &[200, 75, 49, 255]);
    }
}
