// Modified by Longbridge for gpui-fast.
//! Dynamic texture support for the Metal renderer.
//!
//! The core's [`gpui::DynamicTexturePlatform`] contract arrives here with
//! tightly packed BGRA8 rows. Each texture is its own `MTLTexture` — outside
//! the sprite atlas — so an in-place sub-region upload can never disturb the
//! glyphs and icons sharing an atlas texture, and the renderer resolves a
//! dynamic texture id through [`metal_texture`] before it consults the atlas.
//!
//! Updates never overwrite a texture on the CPU: [`update_texture`] stages
//! the rows in a buffer, and [`encode_uploads`] copies them into the texture
//! with a blit on the sampling frame's own command buffer. Encoders on a
//! command buffer run in order, and command buffers on one queue run in the
//! order committed, so a frame never samples a region an in-flight
//! predecessor is still overwriting.
//!
//! A GPU producer writes a [`MetalDynamicTexture`] instead: a texture on the
//! renderer's device that it renders into with its own command buffers,
//! committed on the queue [`metal_context`] hands out. That is the queue
//! every frame is committed on, so the frame committed after them samples
//! what they wrote with no fence, wait or copy.

use std::{collections::HashMap, ffi::c_void, ptr::NonNull, sync::Arc};

use anyhow::{Context as _, Result};
use gpui::{
    Bounds, DevicePixels, DynamicTexture, DynamicTextureId, DynamicTexturePlatform, Pixels, Size,
    Window, set_dynamic_texture_platform,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBlitOption, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLDevice, MTLOrigin, MTLPixelFormat, MTLRegion, MTLResourceOptions, MTLSize,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::{Mutex, RwLock};

/// The Metal objects kept alive for the life of the process.
type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The textures one renderer's device owns, looked up by the draw path.
static METAL_TEXTURES: RwLock<Option<Arc<MetalDynamicTextures>>> = RwLock::new(None);

/// Installs the dynamic texture backend for `device`.
///
/// Called from the renderer's constructor. The first call wins: every
/// renderer in the process selects the same Metal device, and textures must
/// stay on the device that draws them.
///
/// `supports_shared_storage` is the renderer's own answer, not a guess from
/// the device: only Apple GPUs can create shared textures on macOS, and an
/// Intel Mac reports unified memory it cannot back a shared texture with.
pub(crate) fn init(device: Device, supports_shared_storage: bool) {
    let mut textures = METAL_TEXTURES.write();
    if textures.is_none() {
        *textures = Some(Arc::new(MetalDynamicTextures {
            device,
            supports_shared_storage,
            textures: Mutex::new(HashMap::new()),
            pending_uploads: Mutex::new(Vec::new()),
        }));
        set_dynamic_texture_platform(textures.as_ref().unwrap().clone());
    }
}

/// The command queue every renderer in the process shares.
///
/// Each renderer used to own a queue, which left an upload staged for one
/// window unordered against another window's committed frames sampling the
/// same texture: queues only order their own command buffers. One process
/// queue restores the order — buffers run in the order committed, and a
/// frame's blits precede its passes in the same buffer — so no frame samples
/// a region an in-flight upload is overwriting, whatever window encodes it.
pub(crate) fn command_queue(device: &ProtocolObject<dyn MTLDevice>) -> Result<CommandQueue> {
    static SHARED_QUEUE: RwLock<Option<(u64, CommandQueue)>> = RwLock::new(None);
    let registry_id = device.registryID();
    let mut shared = SHARED_QUEUE.write();
    if let Some((installed_for, queue)) = shared.as_ref() {
        if *installed_for == registry_id {
            return Ok(queue.clone());
        }
    }
    let queue = device.newCommandQueue().context("creating command queue")?;
    *shared = Some((registry_id, queue.clone()));
    Ok(queue)
}

/// The Metal texture behind an atlas texture id the scene carries, if it is
/// one of this process's dynamic textures and it belongs to `device`.
pub(crate) fn metal_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    id: gpui::AtlasTextureId,
) -> Option<Texture> {
    let dynamic_id = DynamicTextureId::from_atlas_texture_id(id)?;
    let textures = METAL_TEXTURES.read().clone()?;
    if textures.device.registryID() != device.registryID() {
        return None;
    }
    textures
        .textures
        .lock()
        .get(&dynamic_id)
        .map(|(texture, _)| texture.clone())
}

/// The Metal device the window renderer draws with, and the command queue
/// every renderer commits its frames on; `None` until a renderer has come
/// up.
///
/// A producer writing a [`MetalDynamicTexture`] commits its command buffers
/// on this queue: buffers on one queue run in the order committed, so the
/// frame committed after them samples what they wrote.
pub fn metal_context() -> Option<(Device, CommandQueue)> {
    let textures = METAL_TEXTURES.read().clone()?;
    let queue = command_queue(&textures.device).ok()?;
    Some((textures.device.clone(), queue))
}

/// A texture a GPU producer writes on the window renderer's device, which
/// the ordinary sprite pipeline samples where it is painted: no upload, no
/// copy.
///
/// It is `RGBA8Unorm` in private storage, for render passes and for shader
/// reads and writes (a compute producer stores into it), and holds straight,
/// not premultiplied, alpha, as sprites are blended. Its contents start
/// undefined. Commit the writes on [`metal_context`]'s queue within
/// [`Self::render`], then [`Self::paint`] it; dropping it releases the
/// texture.
pub struct MetalDynamicTexture {
    texture: DynamicTexture,
    metal: Texture,
}

impl MetalDynamicTexture {
    /// Allocates a texture on the renderer's device. Fails before a renderer
    /// has come up, and for a size the device cannot back.
    pub fn new(size: Size<DevicePixels>) -> Result<Self> {
        let textures = METAL_TEXTURES
            .read()
            .clone()
            .context("no Metal renderer has come up")?;
        let texture = DynamicTexture::new_gpu(size)?;
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: `new_gpu` refused non-positive dimensions, so both
        // properties name a real texture size.
        unsafe {
            descriptor.setWidth(size.width.0 as usize);
            descriptor.setHeight(size.height.0 as usize);
        }
        descriptor.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        descriptor.setUsage(
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget,
        );
        descriptor.setStorageMode(MTLStorageMode::Private);
        let Some(metal) = textures.device.newTextureWithDescriptor(&descriptor) else {
            texture.remove();
            anyhow::bail!(
                "the device could not allocate a {}x{} dynamic texture",
                size.width.0,
                size.height.0
            );
        };
        textures
            .textures
            .lock()
            .insert(texture.id(), (metal.clone(), size));
        Ok(Self { texture, metal })
    }

    /// The Metal texture, for a producer that wraps it once in its own GPU
    /// API's texture type.
    pub fn metal_texture(&self) -> &Retained<ProtocolObject<dyn MTLTexture>> {
        &self.metal
    }

    /// Writes new contents with `render` and refreshes the window only after
    /// it succeeds.
    ///
    /// `render` commits its writes on [`metal_context`]'s queue before it
    /// returns, and does not return an error after committing part of them.
    /// Outside paint, success requests a redraw; during paint it updates the
    /// frame being painted.
    pub fn render<T>(
        &self,
        window: &mut Window,
        render: impl FnOnce(&ProtocolObject<dyn MTLTexture>) -> Result<T>,
    ) -> Result<T> {
        let result = render(&self.metal)?;
        window.refresh_dynamic_texture(self.texture)?;
        Ok(result)
    }

    /// Paints the texture with the window's current clipping, opacity and
    /// painter order. Call during paint.
    pub fn paint(&self, window: &mut Window, bounds: Bounds<Pixels>) -> Result<()> {
        window.paint_dynamic_texture(bounds, self.texture)
    }

    /// Paints the texture into `bounds` seen through `transformation`
    /// (`Window::paint_dynamic_texture_transformed`). Call during paint.
    pub fn paint_transformed(
        &self,
        window: &mut Window,
        bounds: Bounds<Pixels>,
        transformation: gpui::TransformationMatrix,
    ) -> Result<()> {
        window.paint_dynamic_texture_transformed(bounds, self.texture, transformation)
    }
}

impl Drop for MetalDynamicTexture {
    fn drop(&mut self) {
        if let Some(textures) = METAL_TEXTURES.read().clone() {
            textures.textures.lock().remove(&self.texture.id());
        }
        self.texture.remove();
    }
}

/// Copies the staged texture updates into their textures on `command_buffer`.
///
/// Called with each frame's command buffer, before the frame encodes any
/// pass that samples the textures. A staged update whose texture is gone is
/// dropped with its buffer; the command buffer retains the rest until it
/// completes, so the buffers may be released here.
pub(crate) fn encode_uploads(command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) {
    let Some(textures) = METAL_TEXTURES.read().clone() else {
        return;
    };
    // Most frames stage nothing, and most apps never create a dynamic
    // texture, so the empty check comes before the encoder: a blit encoder
    // with no work is still a real object Metal allocates and validates,
    // and the frame's passes would wait behind it for nothing. A staged
    // upload that slips in after the check stays queued for the next frame.
    if textures.pending_uploads.lock().is_empty() {
        return;
    }
    // The staged updates stay queued when the buffer cannot hand out an
    // encoder, so nothing a caller was told had reached the GPU is lost;
    // the next frame tries again.
    let Some(encoder) = command_buffer.blitCommandEncoder() else {
        return;
    };
    let pending = textures
        .pending_uploads
        .lock()
        .drain(..)
        .collect::<Vec<_>>();
    for upload in pending {
        let Some((texture, _)) = textures.textures.lock().get(&upload.id).cloned() else {
            continue;
        };
        // SAFETY: the region lies inside the texture (checked when the upload
        // was staged), the source buffer holds exactly the region's rows
        // tightly packed, and both outlive the command buffer.
        unsafe {
            encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                &upload.buffer,
                0,
                upload.bytes_per_row,
                0,
                MTLSize {
                    width: upload.region.size.width,
                    height: upload.region.size.height,
                    depth: 1,
                },
                &texture,
                0,
                0,
                MTLOrigin {
                    x: upload.region.origin.x,
                    y: upload.region.origin.y,
                    z: 0,
                },
                MTLBlitOption::None,
            );
        }
    }
    encoder.endEncoding();
}

struct MetalDynamicTextures {
    device: Device,
    supports_shared_storage: bool,
    textures: Mutex<HashMap<DynamicTextureId, (Texture, Size<DevicePixels>)>>,
    /// Updates staged by [`update_texture`], copied into their textures by
    /// the frame that samples them (see [`encode_uploads`]). Bounded per
    /// texture by bytes; see the budget in [`update_texture`].
    pending_uploads: Mutex<Vec<PendingUpload>>,
}

// SAFETY: every field that mutates is behind a parking_lot mutex, and the
// Metal handles on the other side (device, queue, textures, buffers) are
// documented as thread-safe to use from any thread; sharing them through the
// core's platform slot therefore adds no race the mutexes do not cover.
unsafe impl Send for MetalDynamicTextures {}
unsafe impl Sync for MetalDynamicTextures {}

/// One staged update: tightly packed rows for a region of a texture, in a
/// buffer the CPU wrote and a frame's blit copies from.
struct PendingUpload {
    id: DynamicTextureId,
    buffer: Buffer,
    bytes_per_row: usize,
    region: MTLRegion,
}

/// A region in device pixels, for the blit paths.
fn region(origin: (i32, i32), width: i32, height: i32) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin {
            x: origin.0 as usize,
            y: origin.1 as usize,
            z: 0,
        },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    }
}

impl MetalDynamicTextures {
    /// A standalone BGRA8 texture, shared storage when the device allows it.
    fn new_texture(&self, size: Size<DevicePixels>) -> Option<Texture> {
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: every caller refuses non-positive dimensions first, so both
        // properties name a real texture size.
        unsafe {
            descriptor.setWidth(size.width.0 as usize);
            descriptor.setHeight(size.height.0 as usize);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        // A blit copy into the texture writes it on the GPU, which needs the
        // write usage alongside the shader reads the draw path performs.
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        descriptor.setStorageMode(if self.supports_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        self.device.newTextureWithDescriptor(&descriptor)
    }
}

impl DynamicTexturePlatform for MetalDynamicTextures {
    fn create_texture(
        &self,
        id: DynamicTextureId,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<()> {
        let expected = size.width.0 as usize * size.height.0 as usize * 4;
        anyhow::ensure!(
            bytes.len() == expected,
            "dynamic texture payload does not match its dimensions"
        );

        // `newTextureWithDescriptor:` answers nil when the device cannot back
        // the descriptor — a texture past its size limit, or a storage mode it
        // does not support. Refuse here instead of storing nothing under this
        // id, which would draw empty sprites with no error anywhere.
        let texture = self.new_texture(size).with_context(|| {
            format!(
                "the device could not allocate a {}x{} dynamic texture",
                size.width.0, size.height.0
            )
        })?;

        // The initial upload happens before any frame can reference the
        // texture's never-reused id, so no in-flight frame samples it.
        // SAFETY: `bytes` holds exactly one tightly packed frame for this
        // texture, and the region covers all of it.
        unsafe {
            texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region((0, 0), size.width.0, size.height.0),
                0,
                NonNull::new_unchecked(bytes.as_ptr() as *mut c_void),
                size.width.0 as usize * 4,
            );
        }
        self.textures.lock().insert(id, (texture, size));
        Ok(())
    }

    fn update_texture(
        &self,
        id: DynamicTextureId,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) -> Result<()> {
        let entry = self
            .textures
            .lock()
            .get(&id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown dynamic texture {id:?}"))?;
        let (_, texture_size) = entry;

        // The core validates the region against the created size; re-check
        // the region against this texture so a stale id cannot write past it.
        anyhow::ensure!(
            bounds.origin.x.0 + bounds.size.width.0 <= texture_size.width.0
                && bounds.origin.y.0 + bounds.size.height.0 <= texture_size.height.0,
            "dynamic texture update is outside the texture"
        );

        // Stage the rows in a buffer instead of `replaceRegion`, which would
        // overwrite a texture a committed frame may still be sampling.
        let options = if self.supports_shared_storage {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        // A buffer the device refuses comes back empty, so there is no null
        // `contents()` to write the rows through.
        let buffer = self
            .device
            .newBufferWithLength_options(bytes.len(), options)
            .with_context(|| {
                format!(
                    "the device could not stage a {} byte dynamic texture update",
                    bytes.len()
                )
            })?;
        // SAFETY: the buffer is `bytes.len()` long and `bytes` is live and
        // distinct from it for the copy.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().as_ptr() as *mut u8,
                bytes.len(),
            );
        }
        if !self.supports_shared_storage {
            // Managed storage: tell Metal the CPU touched the whole buffer
            // before it is read.
            buffer.didModifyRange(NSRange {
                location: 0,
                length: bytes.len(),
            });
        }
        // Bound the staging queue per texture by bytes, not by update
        // count: a producer that splits a frame into many small dirty
        // regions pushes a legitimate same-tick burst, which a fixed
        // count would truncate. What needs bounding is a stream into a
        // window that stopped drawing, where nothing drains the queue.
        // At the budget's edge the update reports failure instead of
        // dropping an older staged region: the caller learns the pixels
        // have not reached the GPU, and the core does not advance the
        // texture's version, so no cached tile re-renders against
        // contents it will not get.
        const MAX_STAGED_FULL_FRAMES: usize = 4;
        let frame_bytes = texture_size.width.0 as usize * texture_size.height.0 as usize * 4;
        let mut pending = self.pending_uploads.lock();
        let staged_bytes = pending
            .iter()
            .filter(|upload| upload.id == id)
            .map(|upload| upload.buffer.length())
            .sum::<usize>();
        anyhow::ensure!(
            staged_bytes + bytes.len() <= frame_bytes.saturating_mul(MAX_STAGED_FULL_FRAMES),
            "dynamic texture {id:?}'s staging queue is full; draw the window to drain it"
        );
        pending.push(PendingUpload {
            id,
            buffer,
            bytes_per_row: bounds.size.width.0 as usize * 4,
            region: region(
                (bounds.origin.x.0, bounds.origin.y.0),
                bounds.size.width.0,
                bounds.size.height.0,
            ),
        });
        Ok(())
    }

    fn remove_texture(&self, id: DynamicTextureId) {
        self.textures.lock().remove(&id);
        // Drop the staged updates of a texture that is gone; their buffers
        // would otherwise wait for a frame that will never sample them.
        self.pending_uploads.lock().retain(|upload| upload.id != id);
    }
}

#[cfg(test)]
mod tests {
    use super::{MetalDynamicTexture, MetalDynamicTextures, PendingUpload, metal_context};
    use gpui::{
        AtlasTextureId, AtlasTextureKind, Bounds, DevicePixels, DynamicTextureId,
        DynamicTexturePlatform, Size, point,
    };
    use objc2_metal::{MTLBuffer, MTLCreateSystemDefaultDevice};
    use parking_lot::Mutex;
    use std::collections::HashMap;

    /// A texture id for tests, named through the public mapping: an atlas
    /// texture id inside the reserved range maps back to the texture of the
    /// same offset. `BASE` mirrors the core's reserved range base, which is
    /// private to the `fast` module.
    fn test_id(offset: u32) -> DynamicTextureId {
        const BASE: u32 = 0xE000_0000;
        DynamicTextureId::from_atlas_texture_id(AtlasTextureId {
            index: BASE + offset,
            kind: AtlasTextureKind::Polychrome,
        })
        .expect("the reserved dynamic range maps to texture ids")
    }

    /// A backend over the host's Metal device, in managed storage so the
    /// textures allocate on every Mac the tests can run on. Staging is
    /// pure CPU work, so these tests exercise it without a GPU frame.
    fn managed_backend() -> Option<MetalDynamicTextures> {
        let device = MTLCreateSystemDefaultDevice()?;
        Some(MetalDynamicTextures {
            device,
            supports_shared_storage: false,
            textures: Mutex::new(HashMap::new()),
            pending_uploads: Mutex::new(Vec::new()),
        })
    }

    fn size_of(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn bounds_at(origin: (i32, i32), width: i32, height: i32) -> Bounds<DevicePixels> {
        Bounds {
            origin: point(DevicePixels(origin.0), DevicePixels(origin.1)),
            size: size_of(width, height),
        }
    }

    /// Distinct bytes per pixel, so a staged region is recognisable.
    fn packed_bytes(width: i32, height: i32, seed: u8) -> Vec<u8> {
        (0..width * height * 4)
            .map(|i| seed.wrapping_add(i as u8))
            .collect()
    }

    fn staged_bytes(upload: &PendingUpload) -> Vec<u8> {
        let length = upload.buffer.length();
        // SAFETY: the buffer holds the packed rows the upload staged.
        unsafe {
            std::slice::from_raw_parts(upload.buffer.contents().as_ptr() as *const u8, length)
        }
        .to_vec()
    }

    #[test]
    fn stages_more_than_four_disjoint_updates_without_loss() {
        let Some(backend) = managed_backend() else {
            return;
        };
        let id = test_id(1);
        backend
            .create_texture(id, size_of(32, 32), &packed_bytes(32, 32, 0))
            .expect("created");

        // Six disjoint 2x2 updates — one past the per-texture count a count
        // cap would have kept, all distinct in place and content.
        let mut expected = Vec::new();
        for i in 0..6u32 {
            let bounds = bounds_at(((i % 3) as i32 * 4, (i / 3) as i32 * 4), 2, 2);
            let bytes = packed_bytes(2, 2, (i + 1) as u8);
            backend
                .update_texture(id, bounds, &bytes)
                .expect("every disjoint update is staged");
            expected.push((bounds, bytes));
        }

        let pending = backend.pending_uploads.lock();
        assert_eq!(
            pending.len(),
            expected.len(),
            "every disjoint update stays staged"
        );
        for (upload, (bounds, bytes)) in pending.iter().zip(&expected) {
            assert_eq!(upload.id, id);
            assert_eq!(upload.region.origin.x, bounds.origin.x.0 as usize);
            assert_eq!(upload.region.origin.y, bounds.origin.y.0 as usize);
            assert_eq!(upload.region.size.width, bounds.size.width.0 as usize);
            assert_eq!(upload.region.size.height, bounds.size.height.0 as usize);
            assert_eq!(&staged_bytes(upload)[..bytes.len()], bytes);
        }
    }

    #[test]
    fn refuses_updates_past_the_staging_budget() {
        let Some(backend) = managed_backend() else {
            return;
        };
        let id = test_id(2);
        // A 16x16 texture stages 1024 bytes per full frame; four fit.
        backend
            .create_texture(id, size_of(16, 16), &packed_bytes(16, 16, 0))
            .expect("created");

        let frame = packed_bytes(16, 16, 1);
        for _ in 0..4 {
            backend
                .update_texture(id, bounds_at((0, 0), 16, 16), &frame)
                .expect("four full frames fit the budget");
        }
        assert!(
            backend
                .update_texture(id, bounds_at((0, 0), 16, 16), &frame)
                .is_err()
        );
        assert_eq!(
            backend.pending_uploads.lock().len(),
            4,
            "the refusal leaves the staged updates untouched"
        );

        backend.remove_texture(id);
        assert!(
            backend.pending_uploads.lock().is_empty(),
            "removing the texture drops its staged updates"
        );
    }

    /// What a producer renders into a texture on the shared queue during
    /// paint shows where the texture is painted, in that frame.
    #[gpui::test]
    fn gpu_written_texture_shows_what_was_rendered_before_the_frame(cx: &mut gpui::TestAppContext) {
        use crate::fast::layers::tests::{Harness, pixel, render_window_fixture};
        use gpui::{IntoElement as _, ParentElement as _, Styled as _, canvas, div, px, size};
        use objc2_metal::{
            MTLClearColor, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _,
            MTLDevice as _, MTLLoadAction, MTLRenderPassDescriptor, MTLResource as _,
            MTLStoreAction,
        };
        use std::rc::Rc;

        let mut harness = Harness::new().expect("Metal device required");
        let texture = Rc::new(
            MetalDynamicTexture::new(size_of(8, 8)).expect("a renderer is up, so it allocates"),
        );
        let (device, queue) = metal_context().expect("a renderer is up");
        assert_eq!(
            device.registryID(),
            texture.metal_texture().device().registryID(),
            "the texture is on the device the context hands out"
        );
        let (_, pixels, frame) =
            render_window_fixture(cx, &mut harness, size(px(40.), px(40.)), move |_, _| {
                let texture = texture.clone();
                let queue = queue.clone();
                div()
                    .size_full()
                    .bg(gpui::white())
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, (), window, _| {
                                texture
                                    .render(window, |metal| {
                                        let pass = MTLRenderPassDescriptor::new();
                                        // SAFETY: index zero is within the
                                        // pass's color attachment array.
                                        let color = unsafe {
                                            pass.colorAttachments().objectAtIndexedSubscript(0)
                                        };
                                        color.setTexture(Some(metal));
                                        color.setLoadAction(MTLLoadAction::Clear);
                                        color.setStoreAction(MTLStoreAction::Store);
                                        color.setClearColor(MTLClearColor {
                                            red: 1.0,
                                            green: 0.0,
                                            blue: 0.0,
                                            alpha: 0.5,
                                        });
                                        let buffer = queue.commandBuffer().expect("buffer");
                                        buffer
                                            .renderCommandEncoderWithDescriptor(&pass)
                                            .expect("encoder")
                                            .endEncoding();
                                        // Committed, not waited for: the
                                        // frame's buffer comes after it.
                                        buffer.commit();
                                        Ok(())
                                    })
                                    .expect("rendered");
                                let at = gpui::Bounds::new(
                                    bounds.origin + gpui::point(px(10.), px(10.)),
                                    size(px(20.), px(20.)),
                                );
                                texture.paint(window, at).expect("painted");
                            },
                        )
                        .size_full(),
                    )
                    .into_any_element()
            });
        let width = frame.width.0 as usize;
        let k = width / 40;
        // Half-transparent red, straight alpha, over white.
        let inside = pixel(&pixels, width, 20 * k, 20 * k);
        assert!(
            inside[0] == 255 && inside[1].abs_diff(128) <= 1 && inside[2].abs_diff(128) <= 1,
            "the texture's pixels show where it is painted: {inside:?}"
        );
        assert_eq!(
            pixel(&pixels, width, 5 * k, 5 * k),
            [255, 255, 255, 255],
            "and nothing outside"
        );
    }
}
