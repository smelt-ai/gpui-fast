// Modified by Longbridge for gpui-fast.
//! Build-time injection, as in `rounded_clip_shader_build`, that draws a
//! color sprite through its `fast_transformation`
//! (`gpui::fast::transformed_images`) and keeps the upstream HLSL unchanged.
//!
//! A transformed sprite's corners go through the transformation as a
//! monochrome sprite's do (`to_device_position_transformed`), and the
//! content mask, axis-aligned in the window, clips it as it clips a
//! monochrome sprite (`SV_ClipDistance`), since the corners no longer bound a
//! rectangle to cut the quad to. The unit transformation keeps the upstream
//! path: the quad cut to the mask.

/// `source`, with LF line ends, with the color sprite's vertex shader
/// taking the transformation.
pub fn source(source: &str) -> String {
    let mut source = source.to_owned();
    replace(
        &mut source,
        "    Corners corner_radii;
};

struct PolychromeSpriteFragmentInput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float opacity: TEXCOORD1;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
};",
        "    Corners corner_radii;
    TransformationMatrix fast_transformation;
};

struct PolychromeSpriteFragmentInput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float opacity: TEXCOORD1;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
    float4 fast_clip_distance: SV_ClipDistance;
};

bool fast_transformed(TransformationMatrix m) {
    return m.rotation_scale[0][0] != 1.0 || m.rotation_scale[0][1] != 0.0
        || m.rotation_scale[1][0] != 0.0 || m.rotation_scale[1][1] != 1.0
        || m.translation.x != 0.0 || m.translation.y != 0.0;
}",
    );
    replace(
        &mut source,
        "    PolychromeSprite sprite = poly_sprites[sprite_id];
    ClippedVertex vertex = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);",
        "    PolychromeSprite sprite = poly_sprites[sprite_id];
    if (fast_transformed(sprite.fast_transformation)) {
        PolychromeSpriteFragmentInput transformed;
        transformed.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.fast_transformation);
        transformed.tile_position = to_tile_position(unit_vertex, sprite.tile);
        transformed.sprite_id = sprite_id | SIMPLE_PRIMITIVE_FLAG;
        transformed.opacity = sprite.opacity;
        transformed.tile_texel_centers = tile_texel_centers(sprite.tile);
        transformed.fast_clip_distance = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.fast_transformation);
        return transformed;
    }
    ClippedVertex vertex = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);",
    );
    replace(
        &mut source,
        "    output.opacity = sprite.opacity;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    return output;",
        "    output.opacity = sprite.opacity;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    output.fast_clip_distance = float4(1.0, 1.0, 1.0, 1.0);
    return output;",
    );
    source
}

/// Replaces the one occurrence of `upstream` in `source`; the build fails
/// when upstream's shader no longer has it.
fn replace(source: &mut String, upstream: &str, ours: &str) {
    assert_eq!(
        source.matches(upstream).count(),
        1,
        "upstream HLSL changed: {upstream}"
    );
    *source = source.replacen(upstream, ours, 1);
}
