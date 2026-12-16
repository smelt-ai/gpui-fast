// Modified by Longbridge for gpui-fast.
//! Images and dynamic textures painted through a 2D affine transformation.
//!
//! GPUI's monochrome sprites carry a transformation (`paint_svg`); its color
//! sprites did not, so a picture under a rotation, or one whose scale is
//! animated, had to be resampled (or its content drawn again) every frame. A
//! color sprite's `fast_transformation` maps window positions as a
//! monochrome sprite's does, `R·p + t` in device pixels: the renderers draw
//! the sprite's bounds through it (`to_device_position_transformed`) and clip
//! the result to its content mask. The unit transformation draws it as
//! before, clipped as before.
//!
//! What is painted here has square corners and no grayscale: those are
//! worked out on the window's pixels, which no longer line up with the
//! sprite's once it is turned.

use std::{borrow::Cow, sync::Arc};

use anyhow::{Context as _, Result};

use crate::{
    Bounds, DynamicTexture, Pixels, PolychromeSprite, RenderImage, RenderImageParams,
    TransformationMatrix, Window,
};

impl Window {
    /// Paints frame `frame_index` of `data` into `bounds`, seen through
    /// `transformation`: a window position `p` it covers, in device pixels,
    /// shows at `R·p + t`, as for [`Window::paint_svg`]. The window's
    /// content mask clips what it covers then; its opacity and painter
    /// order apply as for [`Window::paint_image`].
    ///
    /// This method should only be called as part of the paint phase of
    /// element drawing.
    pub fn paint_image_transformed(
        &mut self,
        bounds: Bounds<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        transformation: TransformationMatrix,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();
        if bounds.size.width <= Pixels::ZERO || bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }
        let params = RenderImageParams {
            image_id: data.id,
            frame_index,
        };
        let bytes = data
            .as_bytes(frame_index)
            .context("no such frame in the image")?;
        let size = data.size(frame_index);
        let tile = self
            .sprite_atlas
            .get_or_insert_with(params.into(), &mut || {
                Ok(Some((size, Cow::Borrowed(bytes))))
            })?
            .context("the image was not added to the atlas")?;
        let sprite = PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            bounds: self.snap_bounds(bounds),
            content_mask: self.snapped_content_mask(),
            corner_radii: Default::default(),
            tile,
            opacity: self.element_opacity(),
            fast_transformation: transformation,
        };
        self.next_frame.scene.insert_primitive(sprite);
        Ok(())
    }

    /// Paints the current contents of a mutable texture into `bounds`, seen
    /// through `transformation` as in [`Window::paint_image_transformed`].
    ///
    /// This method should only be called as part of the paint phase of
    /// element drawing.
    pub fn paint_dynamic_texture_transformed(
        &mut self,
        bounds: Bounds<Pixels>,
        texture: DynamicTexture,
        transformation: TransformationMatrix,
    ) -> Result<()> {
        crate::fast::dynamic_textures::paint(self, bounds, texture, transformation)
    }
}
