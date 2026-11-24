mod resize;

use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Cursor, Write, stdout};
use std::num::NonZeroUsize;

use anyhow::{Context, Result, bail};
use image::ImageReader;
use memmap2::{Advice, Mmap, MmapMut};
use resize::{Mode, resize_fill, resize_fit};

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
