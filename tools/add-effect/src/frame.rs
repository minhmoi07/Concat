// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Minimal RGBA8 frame carrying exactly the surface the copied YuNet code
//! uses from Concat's `concat_core::frame::Frame` (`width`/`height`/
//! `pixels`/`black`/`set_pixel`, 4 bytes per pixel, RGBA byte order), so
//! `yunet.rs` could be copied without rewriting its preprocessing.

/// Bytes per pixel in an RGBA8 frame.
pub const BYTES_PER_PIXEL: usize = 4;

/// One RGBA8 image, row-major, no padding.
#[derive(Clone, Debug)]
pub struct Frame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Frame {
    /// Wraps an existing RGBA8 buffer (`pixels.len() == width*height*4`).
    ///
    /// # Panics
    /// Panics if the buffer length does not match the dimensions.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Frame {
        assert_eq!(
            pixels.len(),
            width as usize * height as usize * BYTES_PER_PIXEL,
            "frame buffer does not match dimensions"
        );
        Frame {
            width,
            height,
            pixels,
        }
    }

    /// An opaque black frame.
    pub fn black(width: u32, height: u32) -> Self {
        let mut pixels = vec![0u8; Self::byte_len(width, height)];
        for pixel in pixels.chunks_exact_mut(BYTES_PER_PIXEL) {
            pixel[3] = 255;
        }
        Frame {
            width,
            height,
            pixels,
        }
    }

    /// How many bytes a frame of this size occupies.
    pub const fn byte_len(width: u32, height: u32) -> usize {
        width as usize * height as usize * BYTES_PER_PIXEL
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// Overwrites one pixel; out-of-bounds coordinates are ignored
    /// (matching Concat's `Frame::set_pixel`).
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let offset = (y as usize * self.width as usize + x as usize) * BYTES_PER_PIXEL;
        self.pixels[offset..offset + BYTES_PER_PIXEL].copy_from_slice(&rgba);
    }
}
