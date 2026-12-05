// Modified by Longbridge for gpui-fast.
//! Pixel tests, on Metal, of color sprites drawn through a transformation
//! (`gpui::fast::transformed_images`, `transformed_sprite_shader`): a
//! sprite's bounds go through it, and its content mask, axis-aligned in the
//! window, cuts what it covers then.

use std::borrow::Cow;

use gpui::{
    AtlasKey, AtlasTile, Bounds, ContentMask, DevicePixels, ImageId, PlatformAtlas as _,
    PolychromeSprite, RenderImageParams, ScaledPixels, Scene, TransformationMatrix, point, size,
};

use crate::fast::layers::tests::{Harness, pixel};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
/// What the harness clears the window to.
const NOTHING: [u8; 4] = [0, 0, 0, 255];
const SIDE: usize = 60;

/// A 20 × 20 picture: its left half red, its right half green.
fn halves(harness: &Harness) -> AtlasTile {
    let key = AtlasKey::Image(RenderImageParams {
        image_id: ImageId(9_998),
        frame_index: 0,
    });
    // The atlas keeps images as BGRA.
    let bytes: Vec<u8> = (0..20 * 20)
        .flat_map(|i: usize| {
            if i % 20 < 10 {
                [0, 0, 255, 255]
            } else {
                [0, 255, 0, 255]
            }
        })
        .collect();
    harness
        .renderer
        .sprite_atlas()
        .get_or_insert_with(key, &mut || {
            Ok(Some((
                size(DevicePixels(20), DevicePixels(20)),
                Cow::Owned(bytes.clone()),
            )))
        })
        .expect("image uploaded")
        .expect("image tile")
}

fn sp(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: size(ScaledPixels(w), ScaledPixels(h)),
    }
}

/// The picture at (20, 20)–(40, 40) through `transformation`, cut to
/// `mask`; the pixels of the 60 × 60 window drawing it.
fn draw(transformation: TransformationMatrix, mask: Bounds<ScaledPixels>) -> Option<Vec<u8>> {
    let mut harness = Harness::new()?;
    let tile = halves(&harness);
    let mut scene = Scene::default();
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        grayscale: false.into(),
        opacity: 1.,
        bounds: sp(20., 20., 20., 20.),
        content_mask: ContentMask { bounds: mask },
        corner_radii: Default::default(),
        tile,
        fast_transformation: transformation,
    });
    scene.finish();
    Some(harness.render(
        &scene,
        size(DevicePixels(SIDE as i32), DevicePixels(SIDE as i32)),
    ))
}

fn everywhere() -> Bounds<ScaledPixels> {
    sp(0., 0., SIDE as f32, SIDE as f32)
}

/// About the picture's center, (30, 30): `R·p + t` with `t = c − R·c`.
fn about_center(rotation_scale: [[f32; 2]; 2]) -> TransformationMatrix {
    let [[a, b], [c, d]] = rotation_scale;
    TransformationMatrix {
        rotation_scale,
        translation: [30. - (a * 30. + b * 30.), 30. - (c * 30. + d * 30.)],
    }
}

fn at(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    pixel(pixels, SIDE, x, y)
}

#[test]
fn the_unit_transformation_draws_the_picture_upright() {
    let Some(pixels) = draw(TransformationMatrix::unit(), everywhere()) else {
        return;
    };
    assert_eq!(at(&pixels, 24, 30), RED);
    assert_eq!(at(&pixels, 36, 30), GREEN);
    assert_eq!(at(&pixels, 18, 30), NOTHING);
    assert_eq!(at(&pixels, 30, 18), NOTHING);
}

#[test]
fn a_quarter_turn_shows_the_left_half_at_the_top() {
    // `(x, y)` shows at `(−y, x)` about the center.
    let Some(pixels) = draw(about_center([[0., -1.], [1., 0.]]), everywhere()) else {
        return;
    };
    assert_eq!(at(&pixels, 30, 24), RED, "the left half, turned to the top");
    assert_eq!(
        at(&pixels, 30, 36),
        GREEN,
        "the right half, turned to the bottom"
    );
    assert_eq!(at(&pixels, 30, 18), NOTHING);
}

#[test]
fn a_scaled_picture_covers_its_scaled_bounds() {
    let Some(pixels) = draw(about_center([[1.5, 0.], [0., 1.5]]), everywhere()) else {
        return;
    };
    // (20, 20)–(40, 40) scaled by 1.5 about (30, 30): (15, 15)–(45, 45).
    assert_eq!(at(&pixels, 17, 30), RED);
    assert_eq!(at(&pixels, 43, 30), GREEN);
    assert_eq!(at(&pixels, 20, 16), RED);
    assert_eq!(at(&pixels, 13, 30), NOTHING);
    assert_eq!(at(&pixels, 47, 30), NOTHING);
}

#[test]
fn the_content_mask_cuts_a_turned_picture_where_it_shows() {
    // Turned, the red half is at the top; a mask over the window's top half
    // keeps it and cuts the green one.
    let Some(pixels) = draw(about_center([[0., -1.], [1., 0.]]), sp(0., 0., 60., 30.)) else {
        return;
    };
    assert_eq!(at(&pixels, 30, 24), RED);
    assert_eq!(at(&pixels, 30, 36), NOTHING);
}
