// Modified by Longbridge for gpui-fast.
//! Build-time injection, as in `rounded_clip_shader`, that draws a color
//! sprite through its `fast_transformation` (`gpui::fast::transformed_images`)
//! and keeps the upstream Metal shader source unchanged.
//!
//! A transformed sprite's corners go through the transformation as a
//! monochrome sprite's do (`to_device_position_transformed`); the content
//! mask, axis-aligned in the window, then clips it per fragment
//! (`distance_from_clip_rect_transformed`), since the corners no longer
//! bound a rectangle to cut the quad to. The unit transformation keeps the
//! upstream path: the quad cut to the mask.

/// `source` with the color sprite's vertex shader taking the
/// transformation.
pub fn source(source: &str) -> String {
    let mut source = source.to_owned();
    replace(
        &mut source,
        "  uint sprite_id [[flat]];\n  float opacity [[flat]];\n};",
        "  uint sprite_id [[flat]];\n  float opacity [[flat]];\n  float4 fast_clip_distance;\n};",
    );
    replace(
        &mut source,
        "  PolychromeSprite sprite = sprites[sprite_id];
  ClippedVertex clipped =",
        "  PolychromeSprite sprite = sprites[sprite_id];
  if (fast_transformed(sprite.fast_transformation)) {
    return PolychromeSpriteFragmentInput{
        to_device_position_transformed(unit_vertex, sprite.bounds,
                                       sprite.fast_transformation,
                                       viewport_size),
        to_tile_position(unit_vertex, sprite.tile, atlas_size),
        sprite_id | SIMPLE_PRIMITIVE_FLAG,
        sprite.opacity,
        distance_from_clip_rect_transformed(unit_vertex, sprite.bounds,
                                            sprite.content_mask.bounds,
                                            sprite.fast_transformation)};
  }
  ClippedVertex clipped =",
    );
    replace(
        &mut source,
        "      sprite_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u),
      sprite.opacity};",
        "      sprite_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u),
      sprite.opacity,
      float4(1.0)};",
    );
    replace(
        &mut source,
        "    texture2d<float> atlas_texture [[texture(SpriteInputIndex_AtlasTexture)]]) {
  constexpr sampler atlas_texture_sampler(mag_filter::linear,
                                          min_filter::linear);
  float4 color =
      atlas_texture.sample(atlas_texture_sampler, input.tile_position);
  if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
    return float4(color.rgb, color.a * input.opacity);",
        "    texture2d<float> atlas_texture [[texture(SpriteInputIndex_AtlasTexture)]]) {
  if (any(input.fast_clip_distance < float4(0.0))) {
    return float4(0.0);
  }
  constexpr sampler atlas_texture_sampler(mag_filter::linear,
                                          min_filter::linear);
  float4 color =
      atlas_texture.sample(atlas_texture_sampler, input.tile_position);
  if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
    return float4(color.rgb, color.a * input.opacity);",
    );
    let helper = "
bool fast_transformed(TransformationMatrix m) {
  return m.rotation_scale[0][0] != 1.0 || m.rotation_scale[0][1] != 0.0 ||
         m.rotation_scale[1][0] != 0.0 || m.rotation_scale[1][1] != 1.0 ||
         m.translation[0] != 0.0 || m.translation[1] != 0.0;
}
";
    let offset = source
        .find("using namespace metal;")
        .expect("upstream namespace")
        + "using namespace metal;".len();
    source.insert_str(offset, helper);
    source
}

/// Replaces the one occurrence of `upstream` in `source`; the build fails
/// when upstream's shader no longer has it.
fn replace(source: &mut String, upstream: &str, ours: &str) {
    assert_eq!(
        source.matches(upstream).count(),
        1,
        "upstream Metal shader changed: {upstream}"
    );
    *source = source.replacen(upstream, ours, 1);
}
