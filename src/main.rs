#[cfg(not(target_feature = "avx2"))]
compile_error!("this program requires AVX2, build with `-C target-cpu=native`");

use std::arch::x86_64::*;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Cursor, Write, stdout};
use std::num::NonZeroUsize;
use std::ops::Range;

use anyhow::{Context, Result, bail};
use image::ImageReader;
use memmap2::{Advice, Mmap};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

pub enum Mode {
    Fit,
    Fill,
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<String>>();
    let [_, dims, mode, in_path] = args.as_slice() else {
        bail!("usage: WxH <fill|fit> <input>");
    };
    let (w, h) = dims.split_once('x').context("expected format WxH")?;
    let out_dims = (
        w.parse::<NonZeroUsize>()?.get(),
        h.parse::<NonZeroUsize>()?.get(),
    );
    let mode = match mode.as_str() {
        "fit" => Mode::Fit,
        "fill" => Mode::Fill,
        _ => bail!("expected mode fill | fit"),
    };

    let in_mmap = unsafe { Mmap::map(&File::open(in_path)?)? };
    in_mmap.advise(Advice::Sequential)?;
    let image = ImageReader::new(Cursor::new(&in_mmap))
        .with_guessed_format()?
        .decode()?;
    let img_dims = (image.width() as usize, image.height() as usize);
    let has_alpha = image.color().has_alpha();
    let mut in_image = image.into_rgba8().into_raw();
    if has_alpha {
        premultiply_alpha(&mut in_image, img_dims.0);
    }

    let scaled_dims = match mode {
        Mode::Fill => scale_dims(img_dims, out_dims, f64::max, usize::max),
        Mode::Fit => scale_dims(img_dims, out_dims, f64::min, usize::min),
    };
    let len = out_dims.0 * out_dims.1 * 4;
    let mut out_buf = vec![0; len];
    render(&in_image, &mut out_buf, img_dims, scaled_dims, out_dims);
    let mut out = BufWriter::new(stdout().lock());
    out.write_all(&out_buf).and_then(|_| out.flush())?;
    Ok(())
}

fn premultiply_alpha(image: &mut [u8], width: usize) {
    image.par_chunks_exact_mut(width * 4).for_each(|row| {
        for pixel in row.as_chunks_mut::<4>().0 {
            let a = pixel[3] as u16;
            pixel[0] = (((pixel[0] as u16) * a + 127) / 255) as u8;
            pixel[1] = (((pixel[1] as u16) * a + 127) / 255) as u8;
            pixel[2] = (((pixel[2] as u16) * a + 127) / 255) as u8;
        }
    });
}

fn copy_and_swap_channels(rgba_buf: &[u8], bgra_buf: &mut [u8]) {
    bgra_buf
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(rgba_buf.as_chunks::<4>().0.iter())
        .for_each(|(bgra, rgba)| {
            bgra[0] = rgba[2];
            bgra[1] = rgba[1];
            bgra[2] = rgba[0];
            bgra[3] = rgba[3];
        });
}

fn scale_dims(
    in_dims: (usize, usize),
    out_dims: (usize, usize),
    pick: fn(f64, f64) -> f64,
    clamp: fn(usize, usize) -> usize,
) -> (usize, usize) {
    let w_ratio = out_dims.0 as f64 / in_dims.0 as f64;
    let h_ratio = out_dims.1 as f64 / in_dims.1 as f64;
    let scale = pick(w_ratio, h_ratio);
    (
        clamp((in_dims.0 as f64 * scale).round() as usize, out_dims.0),
        clamp((in_dims.1 as f64 * scale).round() as usize, out_dims.1),
    )
}

/// Writes the visible part of the scaled image into `out_buf` as BGRA, padding with black.
fn render(
    in_image: &[u8],
    out_buf: &mut [u8],
    img_dims: (usize, usize),
    scaled_dims: (usize, usize),
    out_dims: (usize, usize),
) {
    // size of the part of the scaled image that ends up on screen
    let visible = (scaled_dims.0.min(out_dims.0), scaled_dims.1.min(out_dims.1));
    // an extreme aspect ratio can round a side down to nothing
    if visible.0 == 0 || visible.1 == 0 {
        set_to_black(out_buf);
        return;
    }
    // pixels of the scaled image cut off before the visible part (`fill`)
    let crop = (
        (scaled_dims.0 - visible.0) / 2,
        (scaled_dims.1 - visible.1) / 2,
    );
    // black pixels in the output before the visible part (`fit`)
    let pad = ((out_dims.0 - visible.0) / 2, (out_dims.1 - visible.1) / 2);

    // already at the target size, so only the channel order has to change
    if scaled_dims == img_dims {
        for_each_visible_row(out_buf, out_dims.0, pad, visible, |y, dst_row| {
            let start = ((crop.1 + y) * img_dims.0 + crop.0) * 4;
            copy_and_swap_channels(&in_image[start..start + dst_row.len()], dst_row);
        });
        return;
    }

    let (x_kernels, y_kernels, src_rows) = visible_kernels(img_dims, scaled_dims, crop, visible);

    // the first pass changes the width, only for the input rows the second pass will read
    let src_stride = img_dims.0 * 4;
    let src = &in_image[src_rows.start * src_stride..src_rows.end * src_stride];
    let mut mid_buf = vec![0; visible.0 * src_rows.len() * 4];
    resize_horizontal(src, &mut mid_buf, img_dims.0, &x_kernels);

    // the second pass changes the height and writes straight into the output
    for_each_visible_row(out_buf, out_dims.0, pad, visible, |y, dst_row| {
        let kernel = &y_kernels[y];
        // `mid_buf` begins at input row `src_rows.start`
        let first_row = kernel.start - src_rows.start;
        resize_vertical_row(&mid_buf, dst_row, first_row, &kernel.weights);
    });
}

/// Picks the kernels for the visible output pixels, and the range of input rows they read.
fn visible_kernels(
    img_dims: (usize, usize),
    scaled_dims: (usize, usize),
    crop: (usize, usize),
    visible: (usize, usize),
) -> (Vec<Kernel>, Vec<Kernel>, Range<usize>) {
    let kernel_x = compute_kernels(img_dims.0, scaled_dims.0)
        .into_iter()
        .skip(crop.0)
        .take(visible.0)
        .collect::<Vec<Kernel>>();
    let kernel_y = compute_kernels(img_dims.1, scaled_dims.1)
        .into_iter()
        .skip(crop.1)
        .take(visible.1)
        .collect::<Vec<Kernel>>();
    let last = &kernel_y[&kernel_y.len() - 1];
    let range = kernel_y[0].start..(last.start) + last.weights.len();
    (kernel_x, kernel_y, range)
}

/// Paints everything outside the visible area black, and calls `draw` for each row inside it.
fn for_each_visible_row(
    out_buf: &mut [u8],
    out_width: usize,
    pad: (usize, usize),
    visible: (usize, usize),
    draw: impl Fn(usize, &mut [u8]) + Sync,
) {
    out_buf
        .par_chunks_exact_mut(out_width * 4)
        .enumerate()
        .for_each(|(out_y, out_row)| {
            // rows above the image wrap around to a huge number, so one check covers both sides
            let y = out_y.wrapping_sub(pad.1);
            if y >= visible.1 {
                set_to_black(out_row);
                return;
            }
            let (left, rest) = out_row.split_at_mut(pad.0 * 4);
            let (middle, right) = rest.split_at_mut(visible.0 * 4);
            set_to_black(left);
            draw(y, middle);
            set_to_black(right);
        });
}

fn set_to_black(row: &mut [u8]) {
    // opaque black reads the same in RGBA and BGRA
    row.as_chunks_mut::<4>().0.fill([0, 0, 0, 255]);
}

/// Fractional bits in a fixed-point weight, so `1 << PRECISION` means 1.0.
const PRECISION: u32 = 14;

/// The input pixels that make up one output pixel along a single axis.
struct Kernel {
    /// index of the first input pixel that contributes
    start: usize,
    /// one weight per input pixel from `start` onwards, summing to about `1 << PRECISION`
    weights: Vec<i16>,
}

/// Builds one kernel per output pixel for a bilinear (triangle) filter.
fn compute_kernels(in_len: usize, out_len: usize) -> Vec<Kernel> {
    let scale = in_len as f64 / out_len as f64;
    let support = scale.max(1.0);
    (0..out_len)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = (center - support).floor() as usize;
            let end = ((center + support).ceil() as usize).min(in_len);
            let w_raw = (first..end)
                .map(|j| (1.0 - (center - (j as f64 + 0.5)).abs() / support).max(0.0))
                .collect::<Vec<f64>>();
            let w_sum = w_raw.iter().sum::<f64>();
            let weights = w_raw
                .iter()
                .map(|w| (w / w_sum * f64::from(1 << PRECISION)).round() as i16)
                .collect::<Vec<i16>>();
            Kernel {
                start: first,
                weights,
            }
        })
        .collect::<Vec<Kernel>>()
}

/// Turns a fixed-point sum back into a channel value, rounding to nearest.
fn to_channel(sum: i32) -> u8 {
    ((sum + (1 << (PRECISION - 1))) >> PRECISION).clamp(0, 255) as u8
}

fn resize_horizontal(src: &[u8], dst: &mut [u8], src_width: usize, kernels: &[Kernel]) {
    dst.par_chunks_exact_mut(kernels.len() * 4)
        .zip(src.par_chunks_exact(src_width * 4))
        .for_each(|(dst_row, src_row)| {
            for (dst_px, kernel) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(kernels) {
                let src_px = &src_row.as_chunks::<4>().0[kernel.start..];
                *dst_px = convolve_pixel(src_px, &kernel.weights);
            }
        });
}

/// Adds each pixel in `src`, scaled by its weight, to the per-channel `sums`.
#[target_feature(enable = "avx2")]
fn accumulate_tail(mut sums: __m128i, src: &[[u8; 4]], weights: &[i16]) -> __m128i {
    let zero = _mm_setzero_si128();

    let (weight_pairs, last_weight) = weights.as_chunks::<2>();
    for (two_px, &[w0, w1]) in src.as_chunks::<2>().0.iter().zip(weight_pairs) {
        // bytes, low to high: r0 g0 b0 a0 r1 g1 b1 a1, then zeros
        let bytes: [u8; 8] = std::array::from_fn(|i| two_px[i / 4][i % 4]);
        let pixels = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
        let pixels_widened =
            _mm_unpacklo_epi8(_mm_unpacklo_epi8(pixels, _mm_srli_si128::<4>(pixels)), zero);
        let weight_vec = _mm_set1_epi32(((w1 as u32) << 16 | (w0 as u32 & 0xffff)) as i32);
        sums = _mm_add_epi32(sums, _mm_madd_epi16(pixels_widened, weight_vec));
    }

    // an odd number of weights leaves one pixel over
    if let &[weight] = last_weight {
        let pixel = _mm_cvtsi32_si128(i32::from_le_bytes(src[weights.len() - 1]));
        // widen to i32 lanes: r, g, b, a
        let wide = _mm_unpacklo_epi16(_mm_unpacklo_epi8(pixel, zero), zero);
        sums = _mm_add_epi32(
            sums,
            _mm_madd_epi16(wide, _mm_set1_epi32(i32::from(weight))),
        );
    }
    sums
}

/// Turns four fixed-point channel sums into a pixel, rounding to nearest.
#[target_feature(enable = "avx2")]
fn finish_pixel(sums: __m128i) -> [u8; 4] {
    let zero = _mm_setzero_si128();
    // lanes arrive as r, g, b, a and leave as b, g, r, a
    let swapped = _mm_shuffle_epi32::<0b11_00_01_10>(sums);
    let rounded = _mm_add_epi32(swapped, _mm_set1_epi32(1 << (PRECISION - 1)));
    // drop the fraction bits, then narrow i32 -> i16 -> u8 with saturation
    let shifted = _mm_srai_epi32::<{ PRECISION as i32 }>(rounded);
    let narrowed = _mm_packus_epi16(_mm_packs_epi32(shifted, zero), zero);
    _mm_cvtsi128_si32(narrowed).to_le_bytes()
}

#[target_feature(enable = "avx2")]
fn convolve_pixel_avx2(src: &[[u8; 4]], weights: &[i16]) -> [u8; 4] {
    // two independent sets of channel sums, one in each 128-bit half
    let mut wide_sums = _mm256_setzero_si256();

    let (weight_quads, rest) = weights.as_chunks::<4>();
    for (four_px, &[w0, w1, w2, w3]) in src.as_chunks::<4>().0.iter().zip(weight_quads) {
        // SAFETY: `four_px` is exactly 16 readable bytes, and this load allows any alignment
        let pixels = unsafe { _mm_loadu_si128(four_px.as_ptr().cast()) };
        let mask = _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
        let widened = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(pixels, mask));
        let low = ((w1 as u32) << 16 | (w0 as u32) & 0xffff) as i32;
        let high = ((w3 as u32) << 16 | (w2 as u32) & 0xffff) as i32;
        let weights = _mm256_setr_epi32(low, low, low, low, high, high, high, high);
        wide_sums = _mm256_add_epi32(wide_sums, _mm256_madd_epi16(widened, weights));
    }

    // fold the two halves together, then handle the 0 to 3 pixels left over
    let sums = _mm_add_epi32(
        _mm256_castsi256_si128(wide_sums),
        _mm256_extracti128_si256::<1>(wide_sums),
    );
    let done = weight_quads.len() * 4;
    finish_pixel(accumulate_tail(sums, &src[done..], rest))
}

fn convolve_pixel(src: &[[u8; 4]], weights: &[i16]) -> [u8; 4] {
    // SAFETY: the check at the top of this file rejects builds without AVX2
    unsafe { convolve_pixel_avx2(src, weights) }
}

/// Blends consecutive rows of `src`, starting at `first_row`, into `dst_row`.
fn resize_vertical_row(src: &[u8], dst_row: &mut [u8], first_row: usize, weights: &[i16]) {
    let stride = dst_row.len();
    // accumulate whole rows at a time so memory is read sequentially
    let mut sums = vec![0i32; stride];
    let src_rows = src[first_row * stride..].chunks_exact(stride);
    for (src_row, &weight) in src_rows.zip(weights) {
        for (sum, &channel) in sums.iter_mut().zip(src_row) {
            *sum += i32::from(channel) * i32::from(weight);
        }
    }
    for (out, sum) in dst_row.iter_mut().zip(sums) {
        *out = to_channel(sum);
    }
}
