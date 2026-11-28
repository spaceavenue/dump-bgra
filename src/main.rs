use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Cursor, Write, stdout};
use std::num::NonZeroUsize;

use anyhow::{Context, Result, bail};
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::ImageReader;
use memmap2::{Advice, Mmap, MmapMut};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

pub enum Mode {
    Fit,
    Fill,
}

impl Mode {
    pub fn parse(mode: &str) -> Option<Self> {
        match mode {
            "fit" => Some(Self::Fit),
            "fill" => Some(Self::Fill),
            _ => None,
        }
    }
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<String>>();
    let [_, dims, mode, in_path, out_path] = args.as_slice() else {
        bail!("usage: WxH <fill|fit> <input>");
    };
    let (w, h) = dims.split_once('x').context("expected format WxH")?;
    let out_dims = (
        w.parse::<NonZeroUsize>()?.get(),
        h.parse::<NonZeroUsize>()?.get(),
    );
    let mode = Mode::parse(mode).context("expected mode fill | fit")?;

    let in_mmap = Mmap::map_if_safe(&File::open(in_path)?)?;
    in_mmap.advise(Advice::Sequential)?;
    let image = ImageReader::new(Cursor::new(&in_mmap))
        .with_guessed_format()?
        .decode()?;
    let img_dims = (image.width() as usize, image.height() as usize);
    let in_image = image.into_rgba8().into_raw();

    let fill_out_buffer = |out_buf: &mut [u8]| match mode {
        Mode::Fill => resize_fill(in_image, out_buf, img_dims, out_dims),
        Mode::Fit => resize_fit(in_image, out_buf, img_dims, out_dims),
    };

    if out_path == "-" {
        let len = out_dims.0 * out_dims.1 * 4;
        let mut out_buf = Vec::with_capacity(len);
        unsafe { out_buf.set_len(len) };
        fill_out_buffer(&mut out_buf)?;
        let mut out = BufWriter::new(stdout().lock());
        out.write_all(&out_buf).and_then(|()| out.flush())?;
        return Ok(());
    }

    // get output mmap and fill it
    let out_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_path)?;
    out_file.set_len((out_dims.0 * out_dims.1 * 4) as u64)?;
    let mut out_mmap = unsafe { MmapMut::map_mut(&out_file)? };
    fill_out_buffer(&mut out_mmap)?;

    // flush buffer to disk
    out_mmap.flush_async()?;

    Ok(())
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

fn resize_image(
    in_image: Vec<u8>,
    img_dims: (usize, usize),
    scaled_dims: (usize, usize),
) -> anyhow::Result<Vec<u8>> {
    // already at the target size
    if scaled_dims == img_dims {
        return Ok(in_image);
    }

    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));

    let in_view = Image::from_vec_u8(
        img_dims.0 as u32,
        img_dims.1 as u32,
        in_image,
        PixelType::U8x4,
    )?;

    let mut out_view = Image::new(scaled_dims.0 as u32, scaled_dims.1 as u32, PixelType::U8x4);

    resizer.resize(&in_view, &mut out_view, Some(&options))?;

    Ok(out_view.into_vec())
}

fn resize_fit(
    in_image: Vec<u8>,
    out_buf: &mut [u8],
    img_dims: (usize, usize),
    out_dims: (usize, usize),
) -> anyhow::Result<()> {
    let in_dims = scale_dims(img_dims, out_dims, f64::max, usize::min);
    let in_buf = resize_image(in_image, img_dims, in_dims)?;

    // a black pixel and a helper to assign black pixels
    const BLACK: [u8; 4] = [0, 0, 0, 255];
    fn set_to_black(row: &mut [u8]) {
        row.as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|p| *p = BLACK);
    }
    let x_offset = (out_dims.0 - in_dims.0) / 2;
    let y_offset = (out_dims.1 - in_dims.1) / 2;
    let in_stride = in_dims.0 * 4;
    let out_stride = out_dims.0 * 4;

    // this is kinda hard to follow and theres probably a better way of doing this
    out_buf
        // operate on the entire output buffer row
        .par_chunks_exact_mut(out_stride)
        .enumerate()
        // here, y_idx is tracking the entire output buffer, and map_row is a row in said buffer
        .for_each(|(y_idx, map_row)| {
            // set rows which are outside the scaled image to black
            if y_idx < y_offset || y_idx >= y_offset + in_dims.1 {
                set_to_black(map_row);
                return;
            }

            // we subtract y_idx - y_offset to index the scaled image buffer
            // src_row is our actual image row
            let src_row_start = (y_idx - y_offset) * in_stride;
            let src_row = &in_buf[src_row_start..src_row_start + in_stride];

            let (left, rest) = map_row.split_at_mut(x_offset * 4);
            let (mid, right) = rest.split_at_mut(in_stride);

            set_to_black(left);
            copy_and_swap_channels(src_row, mid);
            set_to_black(right);
        });
    Ok(())
}

fn resize_fill(
    in_image: Vec<u8>,
    out_buf: &mut [u8],
    img_dims: (usize, usize),
    out_dims: (usize, usize),
) -> anyhow::Result<()> {
    let in_dims = scale_dims(img_dims, out_dims, f64::max, usize::max);
    let in_buf = resize_image(in_image, img_dims, in_dims)?;

    let x_offset = (in_dims.0 - out_dims.0) / 2;
    let y_offset = (in_dims.1 - out_dims.1) / 2;
    let out_stride = out_dims.0 * 4;
    let in_stride = in_dims.0 * 4;
    out_buf
        // iterate over entire output rows
        .par_chunks_exact_mut(out_stride)
        .enumerate()
        .for_each(|(y_idx, map_row)| {
            // (offset + output row index) * stride + column offset
            let src_y = (y_offset + y_idx) * in_stride + (x_offset * 4);
            let src_row = &in_buf[src_y..src_y + (out_stride)];

            copy_and_swap_channels(src_row, map_row);
        });
    Ok(())
}
