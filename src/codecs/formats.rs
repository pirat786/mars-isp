//! Signature-based still image I/O. Limits refer to the decoded output page.
use core::ffi::{c_char, c_void};
use std::io::{Cursor, Seek, Write};

const PNG: usize = 1;
const JPEG: usize = 2;
const TIFF: usize = 3;
const BIG: usize = 4;
const WEBP: usize = 5;
const PGM: usize = 6;
const PPM: usize = 7;
const BMP: usize = 8;

type Result<T> = std::result::Result<T, i32>;
const INVALID: i32 = -1;
const LIMIT: i32 = -2;
#[cfg(not(all(feature = "webp", feature = "tiff")))]
const UNAVAILABLE: i32 = -3;
const IO: i32 = -4;

struct Reader {
    info: [usize; 6],
    limit: usize,
    visitor: crate::ImageDecodeVisitor,
    context: *mut c_void,
}

impl Reader {
    fn layout(&mut self, kind: usize, w: usize, h: usize, ch: usize, bytes: usize) -> Result<usize> {
        let n = crate::checked_samples(w, h, ch).ok_or(INVALID)?;
        let len = n.checked_mul(bytes).ok_or(LIMIT)?;
        if len > self.limit || len > isize::MAX as usize { return Err(LIMIT); }
        self.info = [kind, w, h, ch, bytes, 0];
        Ok(len)
    }

    fn emit<T>(&self, pixels: &[T]) -> Result<()> {
        let [_, w, h, ch, sb, _] = self.info;
        if size_of_val(pixels) != w*h*ch*sb { return Err(INVALID); }
        if let Some(visit) = self.visitor {
            unsafe { visit(pixels.as_ptr().cast(), size_of_val(pixels), w, h, ch, sb, self.context) };
        }
        Ok(())
    }

    fn read(&mut self, data: &[u8], page: usize) -> Result<()> {
        if matches!(data.get(..4), Some(b"II*\0" | b"MM\0*" | b"II+\0" | b"MM\0+")) {
            #[cfg(feature = "tiff")]
            return self.tiff(data, page);
            #[cfg(not(feature = "tiff"))]
            return Err(UNAVAILABLE);
        }
        if page != 0 { return Err(INVALID); }
        if data.starts_with(b"\x89PNG\r\n\x1a\n") {
            if data.len() < 33 || &data[8..16] != b"\0\0\0\rIHDR" { return Err(INVALID); }
            let w = u32::from_be_bytes(data[16..20].try_into().unwrap()) as usize;
            let h = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
            let ch = match data[25] { 0 => 1, 2 | 3 => 3, 4 | 6 => 4, _ => return Err(INVALID) };
            if !matches!(data[24], 8 | 16) || data[26..29] != [0,0,0] { return Err(INVALID); }
            self.layout(PNG, w, h, ch, data[24] as usize / 8)?;
            if self.visitor.is_some() {
                let (pixels, ..) = super::png::decode_png_bytes(data).ok_or(INVALID)?;
                self.emit(&pixels)?;
            }
            return Ok(());
        }
        if data.starts_with(b"\xff\xd8") {
            let mut decoder = zune_jpeg::JpegDecoder::new(data);
            decoder.decode_headers().map_err(|_| INVALID)?;
            let info = decoder.info().ok_or(INVALID)?;
            let ch = decoder.get_output_colorspace().ok_or(INVALID)?.num_components();
            self.layout(JPEG, info.width.into(), info.height.into(), ch, 1)?;
            if self.visitor.is_some() { self.emit(&decoder.decode().map_err(|_| INVALID)?)?; }
            return Ok(());
        }
        if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
            #[cfg(feature = "webp")]
            {
                let mut dec = image_webp::WebPDecoder::new(Cursor::new(data)).map_err(|_| INVALID)?;
                if dec.is_animated() { return Err(INVALID); }
                let (w,h) = dec.dimensions();
                let len = self.layout(WEBP, w as usize, h as usize, if dec.has_alpha() {4} else {3}, 1)?;
                if self.visitor.is_some() {
                    let mut pixels = vec![0; len];
                    dec.read_image(&mut pixels).map_err(|_| INVALID)?;
                    self.emit(&pixels)?;
                }
                return Ok(());
            }
            #[cfg(not(feature = "webp"))]
            return Err(UNAVAILABLE);
        }
        if data.starts_with(b"BM") { return self.bmp(data); }
        self.pnm(data)
    }

    #[cfg(feature = "tiff")]
    fn tiff(&mut self, data: &[u8], page: usize) -> Result<()> {
        use tiff::{ColorType, decoder::{Decoder, DecodingResult, Limits}, tags::Tag};
        let mut limits = Limits::default();
        limits.decoding_buffer_size = self.limit;
        let mut d = Decoder::new(Cursor::new(data)).map_err(|_| INVALID)?.with_limits(limits);
        if page != 0 { d.seek_to_image(page).map_err(|_| INVALID)?; }
        let (w, h) = d.dimensions().map_err(|_| INVALID)?;
        if d.find_tag_unsigned::<u16>(Tag::PlanarConfiguration).map_err(|_| INVALID)?.unwrap_or(1) != 1 {
            return Err(INVALID);
        }
        let (ch, bits) = match d.colortype().map_err(|_| INVALID)? {
            ColorType::Gray(n) => (1,n),
            ColorType::RGB(n) => (3,n),
            ColorType::RGBA(n) => (4,n),
            _ => return Err(INVALID),
        };
        if !matches!(bits, 8 | 16) { return Err(INVALID); }
        let kind = if data[2..4].contains(&43) { BIG } else { TIFF };
        self.layout(kind, w as usize, h as usize, ch, bits as usize / 8)?;
        self.info[5] = usize::from(d.more_images());
        if self.visitor.is_none() { return Ok(()); }
        match d.read_image().map_err(|_| INVALID)? {
            DecodingResult::U8(p) => self.emit(&p),
            DecodingResult::U16(p) => self.emit(&p),
            _ => Err(INVALID),
        }
    }

    fn pnm(&mut self, data: &[u8]) -> Result<()> {
        let (kind, ch) = match data.get(..2) {
            Some(b"P5") => (PGM, 1),
            Some(b"P6") => (PPM, 3),
            _ => return Err(INVALID),
        };
        let mut pos = 2;
        let mut number = || -> Result<usize> {
            if !data.get(pos).is_some_and(u8::is_ascii_whitespace) { return Err(INVALID); }
            loop {
                while data.get(pos).is_some_and(u8::is_ascii_whitespace) { pos += 1; }
                if data.get(pos) != Some(&b'#') { break; }
                pos += data[pos..].iter().position(|&b| b == b'\n').ok_or(INVALID)?;
            }
            let start = pos;
            while data.get(pos).is_some_and(u8::is_ascii_digit) { pos += 1; }
            std::str::from_utf8(&data[start..pos]).map_err(|_| INVALID)?.parse().map_err(|_| INVALID)
        };
        let (w, h, max) = (number()?, number()?, number()?);
        if !data.get(pos).is_some_and(u8::is_ascii_whitespace) || !(1..=65535).contains(&max) {
            return Err(INVALID);
        }
        let sb = if max < 256 { 1 } else { 2 };
        let len = self.layout(kind, w, h, ch, sb)?;
        if data[pos..].starts_with(b"\r\n") && data.len() - pos == len + 2 { pos += 1; }
        let input = data[pos+1..].get(..len).ok_or(INVALID)?;
        if self.visitor.is_none() { return Ok(()); }
        if max == 255 { return self.emit(input); }
        let mut pixels = Vec::with_capacity(len);
        for b in input.chunks_exact(sb) {
            let v = if sb == 1 { b[0] as u32 } else { u16::from_be_bytes([b[0], b[1]]) as u32 };
            if v > max as u32 { return Err(INVALID); }
            let full = if sb == 1 {255} else {65535};
            let scaled = (v * full + max as u32 / 2) / max as u32;
            if sb == 1 { pixels.push(scaled as u8); }
            else { pixels.extend_from_slice(&(scaled as u16).to_ne_bytes()); }
        }
        self.emit(&pixels)
    }

    fn bmp(&mut self, data: &[u8]) -> Result<()> {
        if data.len() < 54 { return Err(INVALID); }
        let word = |i| u32::from_le_bytes(data[i..i+4].try_into().unwrap());
        let offset = word(10) as usize;
        let w = word(18) as i32;
        let signed_h = word(22) as i32;
        if w <= 0 || word(14) < 40 || offset < word(14) as usize + 14
            || data[26..28] != [1,0] || word(30) != 0 { return Err(INVALID); }
        let ch = match &data[28..30] { [24,0] => 3, [32,0] => 4, _ => return Err(INVALID) };
        let (w, h) = (w as usize, signed_h.unsigned_abs() as usize);
        let len = self.layout(BMP, w, h, 3, 1)?;
        let stride = (w*ch + 3) & !3;
        let src = data.get(offset..).and_then(|b| b.get(..stride.checked_mul(h)?)).ok_or(INVALID)?;
        if self.visitor.is_none() { return Ok(()); }
        let mut rgb = vec![0; len];
        for (y, row) in rgb.chunks_exact_mut(3*w).enumerate() {
            let sy = if signed_h < 0 {y} else {h-1-y};
            for (dst, p) in row.chunks_exact_mut(3).zip(src[sy*stride..].chunks_exact(ch)) {
                dst.copy_from_slice(&[p[2],p[1],p[0]]);
            }
        }
        self.emit(&rgb)
    }
}

/// # Safety
/// data covers len bytes. info is a disjoint writable array of six usize values.
/// A supplied visitor may read the decoded pixels only during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_read_image_v1(
    data: *const u8, len: usize, page: usize, limit: usize, info: *mut usize,
    visitor: crate::ImageDecodeVisitor, context: *mut c_void,
) -> i32 {
    let Some(bytes) = (unsafe { crate::ffi_slice(data, len) }) else { return INVALID };
    let Some(out) = (unsafe { crate::ffi_slice_mut(info, 6) }) else { return INVALID };
    let mut reader = Reader { info: [0; 6], limit, visitor, context };
    if let Err(e) = reader.read(bytes, page) { return e; }
    out.copy_from_slice(&reader.info);
    0
}

#[repr(C)]
pub struct Page {
    data: *const u8,
    width: u32,
    height: u32,
    channels: u32,
    bytes: u32,
}

impl Page {
    fn samples(&self) -> Result<usize> {
        crate::checked_samples(self.width as usize, self.height as usize, self.channels as usize).ok_or(INVALID)
    }
}

#[cfg(feature = "tiff")]
unsafe fn write_pages<W: Write + Seek, K: tiff::encoder::TiffKind>(
    mut enc: tiff::encoder::TiffEncoder<W, K>, pages: &[Page], rows: u32,
) -> Result<()> {
    use tiff::encoder::colortype::*;
    for page in pages {
        let n = page.samples()?;
        macro_rules! write {
            ($color:ty, $sample:ty) => {{
                let data = unsafe { crate::ffi_slice(page.data.cast::<$sample>(), n) }.ok_or(INVALID)?;
                let mut image = enc.new_image::<$color>(page.width, page.height).map_err(|_| IO)?;
                image.rows_per_strip(rows.min(page.height)).map_err(|_| IO)?;
                image.write_data(data).map_err(|_| IO)?;
            }};
        }
        match (page.channels, page.bytes) {
            (1,1) => write!(Gray8,u8), (1,2) => write!(Gray16,u16),
            (3,1) => write!(RGB8,u8), (3,2) => write!(RGB16,u16),
            (4,1) => write!(RGBA8,u8), (4,2) => write!(RGBA16,u16),
            _ => return Err(INVALID),
        }
    }
    Ok(())
}

unsafe fn encode<W: Write + Seek>(mut writer: W, pages: &[Page], kind: usize, rows: u32) -> Result<()> {
    if rows == 0 || pages.is_empty() { return Err(INVALID); }
    if kind == TIFF || kind == BIG {
        #[cfg(feature = "tiff")]
        {
            use tiff::encoder::TiffEncoder;
            if kind == BIG {
                let enc = TiffEncoder::new_big(writer).map_err(|_| IO)?;
                return unsafe { write_pages(enc, pages, rows) };
            }
            let enc = TiffEncoder::new(writer).map_err(|_| IO)?;
            return unsafe { write_pages(enc, pages, rows) };
        }
        #[cfg(not(feature = "tiff"))]
        return Err(UNAVAILABLE);
    }
    let [p] = pages else { return Err(INVALID) };
    let n = p.samples()?;
    let (w,h) = (p.width, p.height);
    let len = n.checked_mul(p.bytes as usize).ok_or(INVALID)?;
    let src = unsafe { crate::ffi_slice(p.data, len) }.ok_or(INVALID)?;
    match kind {
        PGM | PPM if (kind == PGM && p.channels == 1 || kind == PPM && p.channels == 3)
                     && matches!(p.bytes, 1 | 2) => {
            let code = if kind == PGM {5} else {6};
            let max = if p.bytes == 1 {255} else {65535};
            write!(writer, "P{code}\n{w} {h}\n{max}\n").map_err(|_| IO)?;
            if p.bytes == 1 || cfg!(target_endian = "big") {
                writer.write_all(src).map_err(|_| IO)?;
            } else {
                let mut row = vec![0; len/h as usize];
                for input in src.chunks_exact(row.len()) {
                    for (dst, v) in row.chunks_exact_mut(2).zip(input.chunks_exact(2)) {
                        dst.copy_from_slice(&[v[1],v[0]]);
                    }
                    writer.write_all(&row).map_err(|_| IO)?;
                }
            }
        }
        BMP if p.channels == 3 && p.bytes == 1 && w.max(h) <= i32::MAX as u32 => {
            let stride = w.checked_mul(3).and_then(|v| v.checked_add(3)).ok_or(INVALID)? & !3;
            let size = stride.checked_mul(h).and_then(|v| v.checked_add(54)).ok_or(INVALID)?;
            let mut header = [0u8; 54];
            header[..2].copy_from_slice(b"BM");
            for (i,v) in [(2,size),(10,54),(14,40),(18,w),(22,h),(26,1 | (24<<16)),(34,size-54)] {
                header[i..i+4].copy_from_slice(&v.to_le_bytes());
            }
            writer.write_all(&header).map_err(|_| IO)?;
            let mut row = vec![0; stride as usize];
            for input in src.rchunks_exact(w as usize * 3) {
                for (d,v) in row.chunks_exact_mut(3).zip(input.chunks_exact(3)) {
                    d.copy_from_slice(&[v[2],v[1],v[0]]);
                }
                writer.write_all(&row).map_err(|_| IO)?;
            }
        }
        WEBP if p.bytes == 1 => {
            #[cfg(feature = "webp")]
            {
                use image_webp::{ColorType, WebPEncoder};
                let color = match p.channels {
                    1 => ColorType::L8, 3 => ColorType::Rgb8, 4 => ColorType::Rgba8,
                    _ => return Err(INVALID),
                };
                if w.max(h) > 16384 { return Err(INVALID); }
                WebPEncoder::new(writer).encode(src,w,h,color).map_err(|_| IO)?;
            }
            #[cfg(not(feature = "webp"))]
            return Err(UNAVAILABLE);
        }
        _ => return Err(INVALID),
    }
    Ok(())
}

/// # Safety
/// pages covers count descriptors with aligned packed input arrays. path is
/// either null (use visitor) or an existing UTF-8 staging file terminated by NUL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_write_image_v1(
    pages: *const Page, count: usize, kind: usize, rows: u32, path: *const c_char,
    visitor: super::jpeg::JpegVisitor, context: *mut c_void,
) -> i32 {
    let Some(pages) = (unsafe { crate::ffi_slice(pages, count) }) else { return INVALID };
    if path.is_null() {
        let Some(visit) = visitor else { return INVALID };
        let mut buf = Cursor::new(Vec::new());
        if let Err(e) = unsafe { encode(&mut buf, pages, kind, rows) } { return e; }
        let bytes = buf.into_inner();
        unsafe { visit(bytes.as_ptr(), bytes.len(), context) };
    } else {
        let Ok(name) = unsafe { std::ffi::CStr::from_ptr(path) }.to_str() else { return INVALID };
        let Ok(mut file) = std::fs::OpenOptions::new().write(true).truncate(true).open(name) else { return IO };
        if let Err(e) = unsafe { encode(&mut file, pages, kind, rows) } { return e; }
        if file.flush().is_err() { return IO; }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    fn probe(data: &[u8], limit: usize) -> Result<[usize; 6]> {
        let mut reader = Reader { info: [0; 6], limit, visitor: None, context: core::ptr::null_mut() };
        reader.read(data, 0)?;
        Ok(reader.info)
    }

    #[test]
    fn pnm_payload_starts_with_whitespace() {
        let data = b"P5\n# test\n2 1\n65535\n\x20\x01\x23\x02";
        assert_eq!(probe(data, 4), Ok([PGM, 2, 1, 1, 2, 0]));
        assert_eq!(probe(data, 3), Err(LIMIT));
        assert_eq!(probe(&data[..data.len()-1], 4), Err(INVALID));
    }

    #[test]
    fn reject_invalid_bmp_offsets() {
        let mut header = [0;54];
        header[..2].copy_from_slice(b"BM");
        assert_eq!(probe(&header, 1024), Err(INVALID));
    }
}
