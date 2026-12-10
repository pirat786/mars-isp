use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::stitch::blend::Blender;
use crate::stitch::image::{ImageBuf, ImageView, PixelFormat, StitchError};

#[inline]
fn io_err(err: std::io::Error) -> StitchError {
    StitchError::Io(err.to_string())
}

/// Output sink abstraction so callers can assemble in memory or stream to disk/tiles.
pub trait FrameSink {
    fn init(&mut self, width: usize, height: usize, format: PixelFormat) -> Result<(), StitchError>;
    fn blit_frame(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_x: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError>;

    /// Blits a frame with a vertical overlap along the top `overlap_y` rows.
    fn blit_frame_vertical(
        &mut self,
        _frame: ImageView<'_>,
        _offset_x: isize,
        _offset_y: isize,
        _overlap_y: usize,
        _blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        Err(StitchError::OutOfBounds)
    }
}

/// Simple in-memory canvas sink.
#[derive(Debug)]
pub struct MemoryCanvas {
    pub buffer: Option<ImageBuf>,
}

impl MemoryCanvas {
    pub const fn new() -> Self {
        Self { buffer: None }
    }

    pub fn into_image(self) -> Result<ImageBuf, StitchError> {
        self.buffer.ok_or(StitchError::EmptyInput)
    }
}

impl Default for MemoryCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSink for MemoryCanvas {
    fn init(&mut self, width: usize, height: usize, format: PixelFormat) -> Result<(), StitchError> {
        self.buffer = Some(ImageBuf::new(width, height, format)?);
        Ok(())
    }

    fn blit_frame(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_x: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        let canvas = self.buffer.as_mut().ok_or(StitchError::EmptyInput)?;
        if canvas.format != frame.format {
            return Err(StitchError::FormatMismatch {
                expected: canvas.format,
                actual: frame.format,
            });
        }

        let channels = frame.format.channels();
        let canvas_w = canvas.width;
        let canvas_h = canvas.height;
        let mut dst_mut = canvas.as_mut();

        for sy in 0..frame.height {
            let dy = offset_y + sy as isize;
            if dy < 0 || dy >= canvas_h as isize {
                continue;
            }
            let dy = dy as usize;
            let src_row = frame.row(sy);
            let dst_row = dst_mut.row_mut(dy);

            let dst_start_px = offset_x.max(0) as usize;
            let src_start_px = (-offset_x).max(0) as usize;
            if dst_start_px >= canvas_w || src_start_px >= frame.width {
                continue;
            }

            let copy_px = (frame.width - src_start_px).min(canvas_w - dst_start_px);
            let blend_px = overlap_x.saturating_sub(src_start_px).min(copy_px);

            if blend_px > 0 {
                let d_slice =
                    &mut dst_row[dst_start_px * channels..(dst_start_px + blend_px) * channels];
                let s_slice =
                    &src_row[src_start_px * channels..(src_start_px + blend_px) * channels];
                blender.blend_row_overlap(d_slice, s_slice, blend_px, channels);
            }

            if copy_px > blend_px {
                let rest_px = copy_px - blend_px;
                let d_start = (dst_start_px + blend_px) * channels;
                let s_start = (src_start_px + blend_px) * channels;
                dst_row[d_start..d_start + rest_px * channels]
                    .copy_from_slice(&src_row[s_start..s_start + rest_px * channels]);
            }
        }

        Ok(())
    }

    fn blit_frame_vertical(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_y: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        let canvas = self.buffer.as_mut().ok_or(StitchError::EmptyInput)?;
        if canvas.format != frame.format {
            return Err(StitchError::FormatMismatch {
                expected: canvas.format,
                actual: frame.format,
            });
        }
        let dst_start_px = offset_x.max(0) as usize;
        let src_start_px = (-offset_x).max(0) as usize;
        if dst_start_px >= canvas.width || src_start_px >= frame.width {
            return Ok(());
        }
        let copy_px = (frame.width - src_start_px).min(canvas.width - dst_start_px);
        let channels = frame.format.channels();
        let canvas_h = canvas.height;
        let mut dst_mut = canvas.as_mut();

        let src_y_start = (-offset_y).max(0) as usize;
        let ov_y_end = overlap_y.min(frame.height);
        let blend_y_end = ov_y_end.min((canvas_h as isize - offset_y).max(0) as usize);

        if blend_y_end > src_y_start && copy_px > 0 {
            let ov_rows = blend_y_end - src_y_start;
            let mut col_dst = vec![0u8; ov_rows * channels];
            let mut col_src = vec![0u8; ov_rows * channels];
            for x in 0..copy_px {
                let d_off = (dst_start_px + x) * channels;
                let s_off = (src_start_px + x) * channels;
                for (r, sy) in (src_y_start..blend_y_end).enumerate() {
                    let dy = (offset_y + sy as isize) as usize;
                    let d_row = dst_mut.row_mut(dy);
                    let s_row = frame.row(sy);
                    col_dst[r * channels..(r + 1) * channels]
                        .copy_from_slice(&d_row[d_off..d_off + channels]);
                    col_src[r * channels..(r + 1) * channels]
                        .copy_from_slice(&s_row[s_off..s_off + channels]);
                }
                blender.blend_row_overlap(&mut col_dst, &col_src, ov_rows, channels);
                for (r, sy) in (src_y_start..blend_y_end).enumerate() {
                    let dy = (offset_y + sy as isize) as usize;
                    let d_row = dst_mut.row_mut(dy);
                    d_row[d_off..d_off + channels]
                        .copy_from_slice(&col_dst[r * channels..(r + 1) * channels]);
                }
            }
        }

        let copy_y_start = src_y_start.max(ov_y_end);
        for sy in copy_y_start..frame.height {
            let dy = offset_y + sy as isize;
            if dy < 0 || dy >= canvas_h as isize {
                continue;
            }
            let dst_row = dst_mut.row_mut(dy as usize);
            let src_row = frame.row(sy);
            let d_start = dst_start_px * channels;
            let s_start = src_start_px * channels;
            dst_row[d_start..d_start + copy_px * channels]
                .copy_from_slice(&src_row[s_start..s_start + copy_px * channels]);
        }
        Ok(())
    }
}

/// Low-memory streaming sink that writes raw packed pixels directly to a file.
///
/// Format on disk: raw tightly-packed rows (`width * height * channels` bytes),
/// keeping RAM usage near zero even for multi-gigabyte panoramas.
pub struct StreamingRawSink {
    file: File,
    width: usize,
    height: usize,
    format: Option<PixelFormat>,
    row_scratch: Vec<u8>,
}

impl StreamingRawSink {
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self, StitchError> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(io_err)?;
        Ok(Self {
            file,
            width: 0,
            height: 0,
            format: None,
            row_scratch: Vec::new(),
        })
    }

    pub fn dimensions(&self) -> (usize, usize, Option<PixelFormat>) {
        (self.width, self.height, self.format)
    }

    pub fn flush(&mut self) -> Result<(), StitchError> {
        self.file.flush().map_err(io_err)
    }
}

impl FrameSink for StreamingRawSink {
    fn init(&mut self, width: usize, height: usize, format: PixelFormat) -> Result<(), StitchError> {
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimensions);
        }
        let total_bytes = (width as u64)
            .checked_mul(height as u64)
            .and_then(|v| v.checked_mul(format.channels() as u64))
            .ok_or(StitchError::InvalidDimensions)?;

        self.file.set_len(total_bytes).map_err(io_err)?;
        self.width = width;
        self.height = height;
        self.format = Some(format);
        self.row_scratch.resize(width * format.channels(), 0);
        Ok(())
    }

    fn blit_frame(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_x: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        let fmt = self.format.ok_or(StitchError::EmptyInput)?;
        if fmt != frame.format {
            return Err(StitchError::FormatMismatch {
                expected: fmt,
                actual: frame.format,
            });
        }

        let channels = fmt.channels();
        let row_bytes = self.width * channels;
        let dst_start_px = offset_x.max(0) as usize;
        let src_start_px = (-offset_x).max(0) as usize;
        if dst_start_px >= self.width || src_start_px >= frame.width {
            return Ok(());
        }
        let copy_px = (frame.width - src_start_px).min(self.width - dst_start_px);
        let blend_px = overlap_x.saturating_sub(src_start_px).min(copy_px);
        let copy_bytes = copy_px * channels;
        let blend_bytes = blend_px * channels;

        for sy in 0..frame.height {
            let dy = offset_y + sy as isize;
            if dy < 0 || dy >= self.height as isize {
                continue;
            }
            let dy = dy as usize;
            let src_row = frame.row(sy);
            let row_pos = (dy * row_bytes + dst_start_px * channels) as u64;
            let s_start = src_start_px * channels;

            if blend_px > 0 {
                self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
                let dst_overlap = &mut self.row_scratch[..blend_bytes];
                self.file.read_exact(dst_overlap).map_err(io_err)?;
                blender.blend_row_overlap(
                    dst_overlap,
                    &src_row[s_start..s_start + blend_bytes],
                    blend_px,
                    channels,
                );
                if copy_bytes > blend_bytes {
                    self.row_scratch[blend_bytes..copy_bytes]
                        .copy_from_slice(&src_row[s_start + blend_bytes..s_start + copy_bytes]);
                }
                self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
                self.file
                    .write_all(&self.row_scratch[..copy_bytes])
                    .map_err(io_err)?;
            } else {
                self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
                self.file
                    .write_all(&src_row[s_start..s_start + copy_bytes])
                    .map_err(io_err)?;
            }
        }

        Ok(())
    }

    fn blit_frame_vertical(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_y: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        let fmt = self.format.ok_or(StitchError::EmptyInput)?;
        if fmt != frame.format {
            return Err(StitchError::FormatMismatch {
                expected: fmt,
                actual: frame.format,
            });
        }
        let channels = fmt.channels();
        let row_bytes = self.width * channels;
        let dst_start_px = offset_x.max(0) as usize;
        let src_start_px = (-offset_x).max(0) as usize;
        if dst_start_px >= self.width || src_start_px >= frame.width {
            return Ok(());
        }
        let copy_px = (frame.width - src_start_px).min(self.width - dst_start_px);
        let copy_bytes = copy_px * channels;
        let s_start = src_start_px * channels;

        let src_y_start = (-offset_y).max(0) as usize;
        let ov_y_end = overlap_y.min(frame.height);
        let blend_y_end = ov_y_end.min((self.height as isize - offset_y).max(0) as usize);

        if blend_y_end > src_y_start && copy_px > 0 {
            let ov_rows = blend_y_end - src_y_start;
            let mut dst_block = vec![0u8; ov_rows * copy_bytes];
            for (r, sy) in (src_y_start..blend_y_end).enumerate() {
                let dy = (offset_y + sy as isize) as usize;
                let row_pos = (dy * row_bytes + dst_start_px * channels) as u64;
                self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
                self.file
                    .read_exact(&mut dst_block[r * copy_bytes..(r + 1) * copy_bytes])
                    .map_err(io_err)?;
            }

            let mut col_dst = vec![0u8; ov_rows * channels];
            let mut col_src = vec![0u8; ov_rows * channels];
            for x in 0..copy_px {
                let x_off = x * channels;
                for (r, sy) in (src_y_start..blend_y_end).enumerate() {
                    let s_row = frame.row(sy);
                    col_dst[r * channels..(r + 1) * channels]
                        .copy_from_slice(&dst_block[r * copy_bytes + x_off..r * copy_bytes + x_off + channels]);
                    col_src[r * channels..(r + 1) * channels]
                        .copy_from_slice(&s_row[s_start + x_off..s_start + x_off + channels]);
                }
                blender.blend_row_overlap(&mut col_dst, &col_src, ov_rows, channels);
                for r in 0..ov_rows {
                    dst_block[r * copy_bytes + x_off..r * copy_bytes + x_off + channels]
                        .copy_from_slice(&col_dst[r * channels..(r + 1) * channels]);
                }
            }

            for (r, sy) in (src_y_start..blend_y_end).enumerate() {
                let dy = (offset_y + sy as isize) as usize;
                let row_pos = (dy * row_bytes + dst_start_px * channels) as u64;
                self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
                self.file
                    .write_all(&dst_block[r * copy_bytes..(r + 1) * copy_bytes])
                    .map_err(io_err)?;
            }
        }

        let copy_y_start = src_y_start.max(ov_y_end);
        for sy in copy_y_start..frame.height {
            let dy = offset_y + sy as isize;
            if dy < 0 || dy >= self.height as isize {
                continue;
            }
            let row_pos = (dy as usize * row_bytes + dst_start_px * channels) as u64;
            let src_row = frame.row(sy);
            self.file.seek(SeekFrom::Start(row_pos)).map_err(io_err)?;
            self.file
                .write_all(&src_row[s_start..s_start + copy_bytes])
                .map_err(io_err)?;
        }

        Ok(())
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

fn write_png_chunk<W: Write>(w: &mut W, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    w.write_all(&(data.len() as u32).to_be_bytes())?;
    w.write_all(kind)?;
    w.write_all(data)?;
    let crc = !crc32_update(crc32_update(0xFFFF_FFFFu32, kind), data);
    w.write_all(&crc.to_be_bytes())
}

#[inline]
fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = adler & 0xFFFF;
    let mut s2 = (adler >> 16) & 0xFFFF;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

/// Disk-backed streaming PNG sink: assembles frames via `StreamingRawSink` in a temporary
/// file and streams a valid PNG (stored DEFLATE blocks, constant RAM) on `flush()`.
pub struct StreamingPngSink {
    out_path: PathBuf,
    raw_path: PathBuf,
    raw: StreamingRawSink,
    flushed: bool,
}

impl StreamingPngSink {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, StitchError> {
        let out_path = path.as_ref().to_path_buf();
        let mut raw_os = out_path.as_os_str().to_os_string();
        raw_os.push(".corestitch.tmp");
        let raw_path = PathBuf::from(raw_os);
        let raw = StreamingRawSink::create(&raw_path)?;
        Ok(Self {
            out_path,
            raw_path,
            raw,
            flushed: false,
        })
    }

    pub fn dimensions(&self) -> (usize, usize, Option<PixelFormat>) {
        self.raw.dimensions()
    }

    pub fn flush(&mut self) -> Result<(), StitchError> {
        self.raw.flush()?;
        let (width, height, fmt_opt) = self.raw.dimensions();
        let fmt = fmt_opt.ok_or(StitchError::EmptyInput)?;
        let color_type = match fmt {
            PixelFormat::Gray8 => 0u8,
            PixelFormat::Rgb8 => 2u8,
            PixelFormat::Rgba8 => 6u8,
        };
        let row_bytes = width * fmt.channels();

        let mut src = BufWriter::new(File::create(&self.out_path).map_err(io_err)?);
        src.write_all(b"\x89PNG\r\n\x1a\n").map_err(io_err)?;

        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = color_type;
        write_png_chunk(&mut src, b"IHDR", &ihdr).map_err(io_err)?;

        // Stream IDAT using stored DEFLATE blocks (max 65535 bytes per block).
        let mut raw_file = File::open(&self.raw_path).map_err(io_err)?;
        let mut row_buf = vec![0u8; row_bytes + 1];
        let mut adler = 1u32;

        // Zlib header (CM=8, CINFO=7 -> 0x78, FLEVEL=0 -> 0x01)
        let mut idat_buf: Vec<u8> = Vec::with_capacity(65536 + 16);
        idat_buf.extend_from_slice(&[0x78, 0x01]);

        let total_uncompressed = height * (row_bytes + 1);
        let mut written_uncompressed = 0usize;
        let mut pending: Vec<u8> = Vec::with_capacity(65535);

        let flush_block = |buf: &mut Vec<u8>, idat: &mut Vec<u8>, is_final: bool| {
            let len = buf.len() as u16;
            idat.push(if is_final { 0x01 } else { 0x00 });
            idat.extend_from_slice(&len.to_le_bytes());
            idat.extend_from_slice(&(!len).to_le_bytes());
            idat.extend_from_slice(buf);
            buf.clear();
        };

        for _y in 0..height {
            row_buf[0] = 0; // Filter None
            raw_file.read_exact(&mut row_buf[1..]).map_err(io_err)?;
            adler = adler32_update(adler, &row_buf);

            let mut off = 0usize;
            while off < row_buf.len() {
                let space = 65535 - pending.len();
                let take = space.min(row_buf.len() - off);
                pending.extend_from_slice(&row_buf[off..off + take]);
                off += take;
                written_uncompressed += take;
                if pending.len() == 65535 {
                    let is_final = written_uncompressed == total_uncompressed;
                    flush_block(&mut pending, &mut idat_buf, is_final);
                    if idat_buf.len() >= 1_048_576 {
                        write_png_chunk(&mut src, b"IDAT", &idat_buf).map_err(io_err)?;
                        idat_buf.clear();
                    }
                }
            }
        }
        if !pending.is_empty() || total_uncompressed == 0 {
            flush_block(&mut pending, &mut idat_buf, true);
        }
        idat_buf.extend_from_slice(&adler.to_be_bytes());
        write_png_chunk(&mut src, b"IDAT", &idat_buf).map_err(io_err)?;
        write_png_chunk(&mut src, b"IEND", &[]).map_err(io_err)?;
        src.flush().map_err(io_err)?;
        drop(raw_file);
        let _ = std::fs::remove_file(&self.raw_path);
        self.flushed = true;
        Ok(())
    }
}

impl Drop for StreamingPngSink {
    fn drop(&mut self) {
        if !self.flushed {
            let _ = std::fs::remove_file(&self.raw_path);
        }
    }
}

impl FrameSink for StreamingPngSink {
    fn init(&mut self, width: usize, height: usize, format: PixelFormat) -> Result<(), StitchError> {
        self.raw.init(width, height, format)
    }

    fn blit_frame(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_x: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        self.raw.blit_frame(frame, offset_x, offset_y, overlap_x, blender)
    }

    fn blit_frame_vertical(
        &mut self,
        frame: ImageView<'_>,
        offset_x: isize,
        offset_y: isize,
        overlap_y: usize,
        blender: &dyn Blender,
    ) -> Result<(), StitchError> {
        self.raw.blit_frame_vertical(frame, offset_x, offset_y, overlap_y, blender)
    }
}
