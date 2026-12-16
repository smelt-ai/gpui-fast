// Modified by Longbridge for gpui-fast.
//! A color sprite drawn through its `fast_transformation`
//! (`gpui::fast::transformed_images`), injected into the upstream WGSL at
//! load time as `rounded_clip` injects its clips, so the upstream shader
//! files stay unchanged.
//!
//! A transformed sprite's corners go through the transformation as a
//! monochrome sprite's do (`to_device_position_transformed`), and the
//! content mask, axis-aligned in the window, clips it per fragment
//! (`distance_from_clip_rect_transformed`), since the corners no longer
//! bound a rectangle to cut the quad to. The unit transformation keeps the
//! upstream path: the quad cut to the mask.

/// The 32-bit words of a `PolychromeSprite`, upstream's 24 and the six of
/// its `fast_transformation`: the record stride of the texture transport.
pub(crate) const POLY_SPRITE_WORDS: usize = 30;

/// `source` with the color sprite's shaders taking the transformation.
pub(crate) fn shader(source: &str) -> String {
    let mut source = source.to_owned();
    if !source.contains("fn vs_poly_sprite(") {
        return source;
    }
    replace(
        &mut source,
        "    content_mask: Bounds,
    corner_radii: Corners,
}


struct PolySpriteVarying {",
        "    content_mask: Bounds,
    corner_radii: Corners,
    fast_transformation: TransformationMatrix,
}


struct PolySpriteVarying {",
    );
    replace(
        &mut source,
        "    @location(6) @interpolate(flat) grayscale: u32,
}",
        "    @location(6) @interpolate(flat) grayscale: u32,
    @location(7) fast_clip_distances: vec4<f32>,
}",
    );
    replace(
        &mut source,
        "    var out = PolySpriteVarying();
    let clipped = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);",
        "    var out = PolySpriteVarying();
    if (fast_transformed(sprite.fast_transformation)) {
        out.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.fast_transformation);
        out.tile_position = to_tile_position(unit_vertex, sprite.tile);
        out.sprite_id = instance_id | SIMPLE_PRIMITIVE_FLAG;
        out.opacity = sprite.opacity;
        out.tile_texel_centers = tile_texel_centers(sprite.tile);
        out.fast_clip_distances = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.fast_transformation);
        return out;
    }
    out.fast_clip_distances = vec4<f32>(1.0);
    let clipped = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);",
    );
    replace(
        &mut source,
        "fn fs_poly_sprite(input: PolySpriteVarying) -> @location(0) vec4<f32> {
    // An image drawn bigger",
        "fn fs_poly_sprite(input: PolySpriteVarying) -> @location(0) vec4<f32> {
    if (any(input.fast_clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }
    // An image drawn bigger",
    );
    // The texture transport reads a sprite word by word: its stride, and
    // the transformation after the corners.
    if source.contains(
        "fn load_poly_sprite(instance_id: u32) -> PolychromeSprite {
    var cursor = instance_cursor(instance_id * 24u);",
    ) {
        replace(
            &mut source,
            "fn load_poly_sprite(instance_id: u32) -> PolychromeSprite {
    var cursor = instance_cursor(instance_id * 24u);",
            &format!(
                "fn load_poly_sprite(instance_id: u32) -> PolychromeSprite {{
    var cursor = instance_cursor(instance_id * {POLY_SPRITE_WORDS}u);"
            ),
        );
        replace(
            &mut source,
            "        read_bounds(&cursor),
        read_corners(&cursor),
    );",
            "        read_bounds(&cursor),
        read_corners(&cursor),
        read_transformation(&cursor),
    );",
        );
    }
    source.push_str(
        "
fn fast_transformed(m: TransformationMatrix) -> bool {
    return any(m.rotation_scale[0] != vec2<f32>(1.0, 0.0))
        || any(m.rotation_scale[1] != vec2<f32>(0.0, 1.0))
        || any(m.translation != vec2<f32>(0.0));
}
",
    );
    source
}

/// Replaces the one occurrence of `upstream` in `source`; panics when
/// upstream's shader no longer has it.
fn replace(source: &mut String, upstream: &str, ours: &str) {
    assert_eq!(
        source.matches(upstream).count(),
        1,
        "upstream WGSL changed: {upstream}"
    );
    *source = source.replacen(upstream, ours, 1);
}

#[cfg(test)]
mod tests {
    fn validate(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader validates");
    }

    /// Both instance transports, through this injection and then the
    /// rounded clip's, as the renderer loads them.
    #[test]
    fn transformed_sprite_shaders_validate() {
        for transport in [
            include_str!("../shaders_storage.wgsl"),
            include_str!("../shaders_webgl.wgsl"),
        ] {
            let source = format!("{}\n{transport}", include_str!("../shaders.wgsl"));
            let loaded = crate::fast::rounded_clip::shader(&source);
            assert!(loaded.contains("fast_transformation: TransformationMatrix"));
            validate(&loaded, naga::valid::Capabilities::empty());
        }
        let subpixel = format!(
            "enable dual_source_blending;\n{}\n{}\n{}",
            include_str!("../shaders.wgsl"),
            include_str!("../shaders_storage.wgsl"),
            include_str!("../shaders_subpixel.wgsl")
        );
        validate(
            &crate::fast::rounded_clip::shader(&subpixel),
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }
}
