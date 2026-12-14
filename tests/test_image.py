"""Run with unittest in a clean wheel installation or with the full pytest suite."""
import importlib.util
import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path

import mars_isp as mars


class ImageTests(unittest.TestCase):
    @unittest.skipUnless(mars.available(), "native library required")
    def test_camera_discovery_adapters(self):
        from unittest.mock import patch
        from mars_isp.capture import aravis, gentl

        with patch.object(aravis, "_isp_function", return_value=None):
            self.assertIsNone(mars.discover())
        with (patch.object(gentl, "_EXTRA_CTI_DIRS", []),
              patch.object(gentl, "_CTI_MEMO", ["producer.cti"]),
              patch.object(gentl, "_LOG_FN", None)):
            self.assertEqual(mars.discover_cti_files(), ["producer.cti"])
            self.assertEqual(mars.prefer_usb_cti(["usb.cti"]), ["usb.cti"])
            mars.register_cti_dirs("test-folder")
            self.assertIsNone(gentl._CTI_MEMO)
            mars.set_gentl_log_fn(print)
            self.assertIs(gentl._LOG_FN, print)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_packed_public_operations(self):
        import random
        rng = random.Random(42)
        gray = mars.Image.from_buffer(bytearray(rng.randbytes(128*128)), 128, 128)
        rgb = mars.merge_channels([gray]*3)
        rgba = mars.merge_channels([gray]*4)
        raw = mars.Image(128, 128, dtype="uint16")
        mesh = mars.Image(2, 2, 4, "float32")
        for i in range(16):
            mesh.buffer.cast("B").cast("f")[i] = 1.
        for name in ("autocontrast clahe dilate equalize erode flip focus_score frame_stats "
                     "histogram laplacian median_blur minmax noise_sigma sobel "
                     "threshold transpose").split():
            with self.subTest(operation=name):
                self.assertIsNotNone(getattr(mars, name)(gray))
        for name, args in [
            ("absdiff", (gray, gray)), ("add_weighted", (gray, .5, gray, .5)),
            ("align_sad", (gray, gray)), ("bayer_cells", (raw, "RGGB")),
            ("black_level", (raw, .01)), ("blend_feather", (rgb, rgb, 64)),
            ("compress_strip_bgr", (rgb,)), ("defringe", (rgb.copy(),)),
            ("denoise_chroma", (rgb.copy(),)), ("encode_png16_gray", (raw,)),
            ("estimate_cfa_black", (raw,)), ("hotpix_cfa", (raw,)),
            ("lsc_mesh", (raw, mesh)), ("mask_ring", (rgb.copy(), 64, 64)),
            ("pad", (gray, (1, 1, 1, 1))), ("polar_unwrap", (gray, 64, 64, 10, 60)),
            ("radial_shade", (rgb.copy(), 64, 64)), ("richardson_lucy", (gray, 1.)),
            ("temporal_denoise_bgra", (rgba, rgba.copy())),
        ]:
            with self.subTest(operation=name):
                self.assertIsNotNone(getattr(mars, name)(*args))
        self.assertEqual(mars.median_mad(mesh, strict=True), (1., 0.))
        blank = gray.copy()
        mars.copy_masked(gray, gray, blank, strict=True)
        self.assertEqual(blank.buffer, gray.buffer)
        self.assertIn("resize", mars.available_steps()["direct"])
        self.assertEqual(mars.apply_step(gray, "resize", width=16, height=16).shape, (16,16))
        self.assertTrue(mars.available())
        self.assertEqual(mars.abi_version(), mars.info()["abi_version"])
        self.assertEqual(mars.simd_caps(), mars.info()["simd"])
        self.assertTrue(mars.set_num_threads(0))
        jpeg = mars.encode_jpeg(rgb)
        self.assertEqual(mars.decode_jpeg(jpeg, as_image=True).shape, rgb.shape)
        roi = mars.parse_stream_roi("0,0,1,1")
        tagged = mars.embed_jpeg_roi_tag(jpeg, mars.flip_roi_norm(roi))
        self.assertTrue(mars.extract_jpeg_roi_tag(tagged)[0])
        src = mars.acquire_stream_plane((16,16), as_image=True)
        cp = mars.copy_stream_plane(src)
        self.assertEqual(src.buffer, cp.buffer)
        mars.release_stream_plane(cp)
        mars.release_stream_plane(src)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_packed_stitch_exports(self):
        import random
        src = mars.Image.from_buffer(bytearray(random.Random(4).randbytes(192*192)), 192, 192)
        a = mars.crop(src, 0, 0, 128, 128)
        b = mars.crop(src, 64, 0, 128, 128)
        c = mars.crop(src, 0, 64, 128, 128)
        st = mars.stitch
        self.assertEqual(st.flip_180(st.flip_180(a)).buffer, a.buffer)
        self.assertEqual(st.align_sad(a,b,max_overlap_x=90)[:2], (64,0))
        self.assertEqual(st.align_halves(a,c,max_overlap=90,max_drift_x=4)[:2], (64,0))
        self.assertEqual(st.stitch_sad([a,b], max_overlap_x=90).shape, (128,192))
        self.assertEqual(st.stitch_vertical_seam(a,c,64).shape, (192,128))
        self.assertAlmostEqual(st.estimate_halves_tilt(a,c,64,0), 0., delta=.1)
        self.assertEqual(st.equalize_seam_ramp(a,c).shape, a.shape)
        self.assertEqual(len(st.align_horizontal_sectors(a,a,4,8)[0]), 4)
        self.assertEqual(len(st.align_vertical_sectors(a,c,4,32,96)[0]), 4)
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("raw", "png"):
                write = getattr(st, "stitch_fixed_to_"+ext)
                self.assertEqual(write([a,b], Path(folder)/("a."+ext), 64), (192,128,1))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_preview_tables_without_numpy(self):
        matrix = ((1,0,0), (0,1,0), (0,0,1))
        src = mars.Image.from_buffer(bytearray(range(192)), 8, 8, 3)
        dst = mars.Image(8, 8, 3)
        self.assertTrue(mars.apply_preview(src, dst, matrix, (1,1,1)))
        wb, tone = mars.preview_tables((1,1,1), as_image=True)
        self.assertEqual(dst[0, 1, 2], tone[5])
        self.assertTrue(mars.bayer8_stream_color(mars.Image(8, 8), "RGGB", dst, matrix, wb, tone))


    @unittest.skipUnless(mars.available(), "native library required")
    def test_packed_capture_and_stack(self):
        from mars_isp.capture.stream import PlanePool, crop_roi
        pool = PlanePool()
        plane = pool.acquire((64, 64), "uint16", as_image=True)
        stack = mars.RawStacker()
        for value, expected in [(10, 10), (30, 20), (900, 30), (20, 25)]:
            plane[8, 8] = value
            stack.add(plane)
            self.assertEqual(stack.result()[8, 8], expected)
        copied = pool.copy(plane)
        self.assertEqual(copied.buffer, plane.buffer)
        pool.release(copied)
        self.assertIs(pool.acquire(plane.shape, plane.dtype, as_image=True), copied)
        self.assertEqual(crop_roi(plane, (0, 0, .5, .5), min_side=4).shape, (32, 32))
        pipe = mars.IspPipeline(raw_only=True, raw_steps=())
        rgb = next(pipe.run_stream([plane]))
        panorama, shift = mars.stitch.stitch_halves(rgb, rgb, rotate_bottom_180=False,
                                            offset=(32, 0), use_dp_seam=False)
        self.assertEqual(shift, (32, 0))
        self.assertEqual(panorama.shape, (96, 64, 3))


    @unittest.skipUnless(mars.available(), "native library required")
    def test_optics_and_raw_without_numpy(self):
        raw = mars.Image(32, 32, dtype="uint16")
        raw[8, 9] = 900
        self.assertIn((8, 9), mars.build_defect_map(raw))
        coords = mars.load_defect_map("8:9", as_image=True)
        self.assertEqual(tuple(map(tuple, coords)), ((8,), (9,)))
        corrected, _ = mars.correct_defect_pixels(raw, 1023, coords, keep_u16=True)
        self.assertEqual(corrected[8, 9], 0)
        self.assertEqual(mars.integral(raw, strict=True)[32, 32], 900)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "raw.dng"
            mars.write_dng(str(out), raw)
            self.assertTrue(out.read_bytes().endswith(raw.buffer.cast("B").tobytes()))
        image = mars.Image(32, 32)
        self.assertEqual(mars.match_template(image, mars.Image(3, 3), "sad").shape, (30, 30))
        mx, my, *_ = mars.build_fisheye_undistort_maps(32, 32, 16, 16, 15, as_image=True)
        self.assertEqual(mars.remap(image, mx, my).shape, (32, 32))
        for fn in (mars.build_borehole_unwrap_maps, mars.build_borehole_wall_maps):
            x, y, *_ = fn(16, 16, 4, 15, 12, out_width=16, out_height=7, as_image=True)
            self.assertEqual(mars.remap(image, x, y).shape, (7, 16))


    @unittest.skipUnless(mars.available(), "native library required")
    def test_fused_without_numpy(self):
        src = mars.Image.from_buffer(bytearray(range(24)), 4, 2, 3)
        mask, hits = mars.threshold_count(src, 20)
        self.assertEqual((hits, mask[1, 3, 0]), (3, 255))
        self.assertEqual(mars.black_gain(src, 3, 2)[1, 3, 2], 40)
        out = mars.resize_normalize(src, 4, 2, swap_rb=True)
        self.assertAlmostEqual(out[0, 0, 0], 2/255)
        maps = mars.compose_maps(2, 2, [("crop", 1, 0)], as_image=True)
        self.assertEqual(mars.remap(src, *maps)[0, 0, 0], 3)


    @unittest.skipUnless(mars.available(), "native library required")
    def test_stream_without_numpy(self):
        image = mars.Image.from_buffer(bytearray(range(90)), 6, 5, 3)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "stream.png"
            mars.stitch.stitch_stream([(3, image), (0, image)], out, length=9,
                                      reorder=1, curve="multiband")
            ref = mars.stitch.stitch_fixed([image, image], 3, curve="multiband")
            self.assertEqual(mars.imread(out).buffer, ref.buffer)


    @unittest.skipUnless(mars.available(), "native library required")
    def test_new_formats_without_numpy(self):
        image = mars.Image.from_buffer(bytearray(range(90)), 6, 5, 3)
        for fmt in ("ppm", "bmp", "webp", "png", "tiff", "bigtiff"):
            data = mars.imencode(image, fmt)
            self.assertEqual(mars.image_info(data)["format"], fmt)
            self.assertEqual(mars.imdecode(data).buffer, image.buffer)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stack.btf"
            gray = mars.Image(7, 5, dtype="uint16")
            gray[3, 5] = 55000
            mars.imwrite(path, [image, gray], rows_per_strip=2)
            self.assertTrue(mars.image_info(path)["has_next"])
            self.assertEqual(mars.imread(path, page=1).buffer, gray.buffer)
            self.assertEqual(mars.imdecode(mars.imencode(gray, "pgm")).buffer, gray.buffer)
        for fmt in ("nv12", "nv21", "i420", "yv12"):
            frame = mars.decode_camera(bytes([16,235,16,235,128,128]), 2, 2, fmt, as_image=True)
            self.assertEqual(frame[0, 0, 0], 0)
            self.assertEqual(frame[0, 1, 2], 255)
        data = mars.imencode(image, "jpeg")
        self.assertEqual(mars.decode_camera(data, 6, 5, "mjpeg", as_image=True).shape, image.shape)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_malvar_horizontal_kernel(self):
        import random
        w, h = 65, 49
        data = bytearray(random.Random(42).randbytes(w * h))
        raw = mars.Image.from_buffer(data, w, h, dtype="uint8")
        rgb = bytes(mars.demosaic(raw, "RGGB", method="malvar5x5").buffer)
        for y in range(2, h - 2, 2):
            for x in range(3, w - 2, 2):
                i = y * w + x
                total = sum(v * data[i + dx] for dx, v in enumerate((-2, 8, 10, 8, -2), -2))
                for dy in (-w, w):
                    total += data[i + 2 * dy] - 2 * (data[i + dy - 1] + data[i + dy + 1])
                self.assertEqual(rgb[3 * i], max(0, min(255, (total + 8) >> 4)))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_photography_without_numpy(self):
        def plane(level):
            return mars.Image.from_buffer(bytearray([level]*16), 4, 4, dtype="uint8")
        a, b = plane(20), plane(40)
        dark = mars.temperature_profile([(0, a), (20, b)], 10)
        self.assertEqual(dark[0, 0], 30)
        self.assertEqual(mars.temporal_raw([a, b], threshold=20)[0, 0], 30)
        self.assertAlmostEqual(mars.merge_hdr([a, b], [1, 2])[0, 0], 40 / 255)
        self.assertLess(mars.exposure_fusion([a, b], [1, 2])[0, 0], 40 / 255)
        chart = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        self.assertEqual(mars.fit_ccm(chart, chart), (1, 0, 0, 0, 1, 0, 0, 0, 1))
        rgb = mars.Image(7, 5, 3, dtype="float32")
        rgb[2, 3, 0] = 2.
        aligned = mars.correct_chromatic(rgb, red=(1, 0, 1))
        self.assertEqual(aligned[2, 2, 0], 2.)
        self.assertAlmostEqual(mars.local_tone_map(aligned, shadows=0)[2, 2, 0], 2/3)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_calibrate_without_numpy(self):
        def plane(values):
            return mars.Image.from_buffer(bytearray(values), 2, 2, dtype="uint8")
        raw = plane([90, 50, 90, 5])
        dark = plane([10] * 4)
        flat = plane([90, 50, 90, 20])
        result = mars.calibrate_raw(raw, dark=dark, flat=flat, equalize_green=True)
        self.assertEqual(result.buffer.tolist(), [[80, 60], [60, 0]])

    @unittest.skipUnless(mars.available(), "native library required")
    def test_exposure_without_numpy(self):
        raw = mars.unpack_raw(bytes([0x12, 0xab, 0xc3]), 2, 1, "mipi12", as_image=True)
        cfg = mars.Config().set_bit_depth(12)
        cfg.configure("recommend_exposure", white_level=cfg.isp.white_level, target=0.5)
        proposal = cfg.call("recommend_exposure", raw, 1000)
        self.assertAlmostEqual(proposal["brightness"], (0x123 + 0xabc) / (2 * 4095))
        self.assertGreater(proposal["next_us"], 1000)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_unpack_raw_without_numpy(self):
        for fmt, data, expected in (
            ("mipi10", [0, 1, 2, 255, 0xe4], [0, 5, 10, 1023]),
            ("mipi12", [0x12, 0xab, 0xc3], [0x123, 0xabc]),
            ("mipi14", [1, 2, 3, 255, 0xff, 0xff, 0xff], [127, 191, 255, 16383]),
            ("raw12le", [0xbc, 0xfa], [0xabc]),
            ("raw14le", [0xbc, 0xfa], [0x3abc]),
        ):
            result = mars.unpack_raw(bytes(data), len(expected), 1, fmt, as_image=True)
            self.assertIsInstance(result, mars.Image)
            self.assertEqual(result.buffer.tolist(), [expected])
            self.assertIs(mars.unpack_raw(bytes(data), len(expected), 1, fmt, out=result), result)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_workspace_reset_without_numpy(self):
        cfg = mars.Config()
        cfg.runtime.reuse_buffers = True
        raw = mars.Image.from_buffer(bytearray(range(255)), 17, 15, dtype="uint8")
        out = cfg.run(raw, white_level=255)
        self.assertEqual(cfg.workspace.buffer_bytes()["out"], out.nbytes)
        cfg.workspace.reset()
        self.assertFalse(any(cfg.workspace.buffer_bytes().values()))
        self.assertEqual(bytes(out.buffer), bytes(cfg.run(raw, white_level=255).buffer))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_flip_without_numpy(self):
        raw = mars.Image.from_buffer(bytearray(range(255)), 17, 15, dtype="uint8")
        cfg = mars.Config()
        cfg.runtime.reuse_buffers = True
        cfg.isp.hflip = cfg.isp.vflip = True
        result = bytes(cfg.run(raw, white_level=255, post_steps=("flip",)).buffer)
        self.assertIsNone(cfg._workspace._post)
        cfg.runtime.inplace_post = False
        self.assertEqual(result, bytes(cfg.run(raw, white_level=255, post_steps=("flip",)).buffer))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_streamed_isp_without_numpy(self):
        import random
        raw = mars.Image.from_buffer(bytearray(random.Random(1).randbytes(301 * 211 * 2)),
                                     301, 211, dtype="uint16")
        cfg = mars.Config()
        cfg.isp.awb.target_samples = 6000
        cfg.runtime.memory_limit_mb = 8
        self.assertEqual(cfg.memory_plan(raw)["malvar_step"], 3)
        streamed = bytes(cfg.run(raw).buffer)
        cfg.runtime.fuse_demosaic = cfg.runtime.inplace_post = False
        self.assertEqual(streamed, bytes(cfg.run(raw).buffer))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_integer_malvar_without_numpy(self):
        raw = mars.Image.from_buffer(bytearray(b"\xff\x03" * (64 * 64)), 64, 64, dtype="uint16")
        identity = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        rgb = mars.ops.finish_bayer_u16(raw, "RGGB", (1., 1., 1.), identity,
                                        white_level=1023., lut=mars.srgb_lut(1023., native_buffer=True))
        self.assertIsInstance(rgb, mars.Image)
        self.assertEqual(bytes(rgb.buffer), b"\xff" * (64 * 64 * 3))

    @unittest.skipUnless(mars.available(), "native library required")
    def test_packed_color_without_numpy(self):
        import random
        raw = mars.Image.from_buffer(bytearray(random.Random(9).randbytes(65 * 83)), 83, 65)
        cfg = mars.Config().set_bit_depth(8)
        cfg.isp.do_neutralize_clipped = True
        cfg.runtime.timings = True
        cfg.runtime.reuse_buffers = True
        result = bytes(cfg.run(raw).buffer)
        self.assertIn("neutralize+finish", cfg.timings)
        cfg.runtime.fuse_color = False
        self.assertEqual(bytes(cfg.run(raw).buffer), result)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_config_without_optional_packages(self):
        raw = mars.Image.from_buffer(bytearray(64 * 64 * 2), 64, 64, dtype="uint16")
        cfg = mars.Config.from_dict(mars.Config().to_dict())
        cfg.runtime.timings = True
        cfg.runtime.reuse_buffers = True
        cfg.runtime.tile_size = 7
        cfg.runtime.memory_limit_mb = 1
        cfg.isp.denoise.radius = 3
        cfg.isp.sharpen.radius = 4
        cfg.isp.sharpen.threshold = .02
        cfg.enable_step("bayer_nr").enable_step("sharpen_y")
        self.assertIsInstance(cfg.run(raw), mars.Image)
        self.assertIn("raw.bayer_nr", cfg.timings)
        self.assertIn("post.sharpen_y", cfg.timings)
        self.assertIn("demosaic", cfg.timings)
        self.assertIn("resize", cfg.operations())

    @unittest.skipUnless(mars.available(), "native library required")
    def test_rotation_and_closure(self):
        import random
        raw = random.Random(123).randbytes(128 * 128)
        a = mars.Image.from_buffer(bytearray(raw), 128, 128, 1)
        b = mars.rotate(a, 1, strict=True)
        corrected, report = mars.stitch.correct_tilt(a, b)
        self.assertAlmostEqual(report["angle_deg"], 1, delta=.1)
        self.assertIsInstance(corrected, mars.Image)
        strip = bytearray().join(raw[i:i+128]+raw[i:i+16] for i in range(0, len(raw), 128))
        closed, seam = mars.stitch.close_panorama(
            mars.Image.from_buffer(strip, 144, 128, 1), min_overlap=12, max_overlap=24)
        self.assertEqual(bytes(closed.buffer), raw)
        self.assertEqual(seam["overlap"], 16)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_frame_quality(self):
        import random
        raw = random.Random(24).randbytes(64 * 64)
        a = mars.Image.from_buffer(bytearray(raw), 64, 64, 1)
        dark = mars.Image.from_buffer(bytearray(64 * 64), 64, 64, 1)
        image, report = mars.stitch.stitch_pyramid_with_report([a, dark, a], quality="filter")
        self.assertEqual(bytes(image.buffer), raw)
        self.assertTrue(report[1]["skipped"])
        self.assertIn("underexposed", report[1]["quality"]["reasons"])
        self.assertEqual(report[2]["quality"]["reference"], 0)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_pyramid(self):
        import random
        rng = random.Random(123)
        buf = rng.randbytes(96 * 64)
        frames = [mars.Image.from_buffer(bytearray().join(
            buf[i + x:i + x + 64] for i in range(0, len(buf), 96)), 64, 64, 1)
                  for x in (0, 16, 32)]
        result, rows = mars.stitch.stitch_pyramid_with_report(frames, curve="overwrite")
        self.assertEqual(bytes(result.buffer), buf)
        self.assertEqual(rows[-1]["x"], 32)
        self.assertTrue(rows[-1]["linked"])

    @unittest.skipUnless(mars.available(), "native library required")
    def test_phase_correlate(self):
        a = bytearray(32 * 32)
        a[12 * 32 + 11] = 255
        b = bytearray(32 * 32)
        b[10 * 32 + 16] = 255
        x, y, score = mars.phase_correlate(mars.Image.from_buffer(a, 32, 32, 1),
                                           mars.Image.from_buffer(b, 32, 32, 1))
        self.assertAlmostEqual(x, 5, places=5)
        self.assertAlmostEqual(y, -2, places=5)
        self.assertGreater(score, .95)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_quality(self):
        a = mars.Image.from_buffer(bytearray(147), 7, 7, 3)
        b = mars.Image.from_buffer(bytearray([10]*147), 7, 7, 3)
        self.assertEqual(mars.mse(a, b), 100)
        self.assertEqual(mars.psnr(a, a), float("inf"))
        self.assertAlmostEqual(mars.ssim(a, b, data_range=100), 1/101)
        self.assertAlmostEqual(mars.seam_metrics(a, b)["bias"], 10)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_linear_rgb(self):
        image = mars.Image.from_buffer(bytearray([31, 40, 250]), 1, 1, 3)
        result = mars.apply_linear_rgb(image, (1.5, 1, 2), exposure=0.5)
        self.assertIsInstance(result, mars.Image)
        self.assertEqual(result.dtype, "float32")
        self.assertEqual([result[0, 0, i] for i in range(3)], [23.25, 20, 127.5])

    @unittest.skipUnless(mars.available(), "native library required")
    def test_color_spaces(self):
        image = mars.Image.from_buffer(bytearray([0, 0, 0, 255, 255, 255, 25, 115, 77]), 3, 1, 3)
        for encode, decode in ((mars.rgb_to_xyz, mars.xyz_to_rgb),
                               (mars.rgb_to_yuv, mars.yuv_to_rgb),
                               (mars.rgb_to_lab, mars.lab_to_rgb)):
            color = encode(image)
            self.assertIsInstance(color, mars.Image)
            self.assertEqual(color.dtype, "float32")
            self.assertEqual(decode(color, dtype="uint8").buffer, image.buffer)
        lab = mars.rgb_to_lab(image)
        error = mars.delta_e76(lab, lab.roll(1, axis=1))
        self.assertEqual(error.shape, (1, 3))
        self.assertAlmostEqual(error[0, 1], 100)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_packed_array_ops(self):
        a = mars.Image.from_buffer(bytearray([1, 2, 3, 4, 0, 1]), 3, 2)
        mask = mars.where(a, 255, 0)
        self.assertEqual(mask[1, 1], 0)
        self.assertEqual(mars.where(mask, a, 13)[1, 1], 13)
        self.assertEqual(a.diff().buffer.tolist(), [[1, 1], [252, 1]])
        self.assertEqual(a.cumsum().buffer.tolist(), [1, 3, 6, 10, 10, 11])
        self.assertEqual(a.cumsum(0).buffer.tolist(), [[1, 2, 3], [5, 2, 4]])
        self.assertEqual(a.bincount(7).buffer.tolist(), [1, 2, 1, 1, 1, 0, 0])
        self.assertEqual(a.clip(1, 2).buffer.tolist(), [[1, 2, 2], [2, 1, 1]])
        self.assertEqual(a.roll(-2).buffer.tolist(), [[3, 4, 0], [1, 1, 2]])
        floats = a.interp([0, 4], [-1, 1])
        self.assertEqual(floats.normalize()[0, 0], 0.25)
        rgb = mars.stack([a, a, mask], axis=-1)
        self.assertEqual(rgb.shape, (2, 3, 3))
        self.assertEqual(rgb[1, 0, 2], 255)
        self.assertEqual(mars.concatenate([a, mask], 1).shape, (2, 6))
        clone = mars.copy_contiguous(a)
        clone[0, 0] = 77
        self.assertEqual(a[0, 0], 1)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_float_statistics(self):
        from array import array
        image = mars.Image.from_buffer(array("f", [-2, 3, 0, 3]), 2, 2, dtype="float32")
        self.assertEqual(image.statistics(fields=("mean", "sum")), {"mean": 1, "sum": 4})
        self.assertEqual((image.sum(), image.mean(), image.count_nonzero()), (4, 1, 3))
        self.assertEqual((image.argmin(), image.argmax()), (0, 1))
        self.assertEqual((image.median(), image.quantile(.5)), (1.5, 1.5))
        self.assertEqual(image.percentile([0, 100]), (-2, 3))
        self.assertEqual(image.var(), 4.5)
        self.assertAlmostEqual(image.std(ddof=1), 6 ** .5)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_statistics(self):
        image = mars.Image.from_buffer(bytearray([0, 3, 5, 7, 9, 15, 20, 33]), 2, 2, 2)
        mask = mars.Image.from_buffer(bytearray([1, 0, 255, 0]), 2, 2)
        a, b = image.statistics(mask=mask, per_channel=True, percentiles=(100, 50, 0, 50),
                                ddof=1, histogram=True)
        self.assertEqual(a["percentiles"], (9, 4.5, 0, 4.5))
        self.assertEqual((a["count"], a["count_nonzero"], a["var"]), (2, 1, 40.5))
        self.assertEqual((b["sum"], b["min"], b["max"], b["mean"]), (18, 3, 15, 9))
        self.assertEqual(b["histogram"][15], 1)
        self.assertEqual(sum(a["histogram"]), 2)
        self.assertEqual(mars.statistics(image, roi=(1, 1, 1, 1))["sum"], 53)
        with self.assertRaises(ValueError):
            image.statistics(mask=mask, roi=(1, 0, 1, 2))
        with self.assertRaises(ValueError):
            image.statistics(mask=mask, per_channel=True, ddof=2)

    def test_imports(self):
        for mod in pkgutil.walk_packages(mars.__path__, mars.__name__ + "."):
            # Linux exposes the ctypes library to pkgutil as if it were a CPython extension.
            if mod.name == "mars_isp.libcall_camera_isp":
                self.assertTrue(mars.available())
                continue
            __import__(mod.name)

    def test_packed_storage(self):
        raw = bytearray(36)
        img = mars.Image.from_buffer(raw, 3, 2, 3, "uint16")
        self.assertEqual((img.stride, img.nbytes), (18, 36))
        self.assertEqual(img.shape, (2, 3, 3))
        img[0, 0, 0] = 513
        self.assertEqual(int.from_bytes(raw[:2], sys.byteorder), 513)
        view = img.buffer
        view.release()
        self.assertEqual(img[0, 0, 0], 513)
        clone = img.copy()
        img[0, 0, 0] = 0
        self.assertEqual(clone[0, 0, 0], 513)
        with self.assertRaises(BufferError):
            raw.extend(b"x")
        with self.assertRaises(ValueError):
            mars.Image.from_buffer(bytes(4), 2, 2)
        with self.assertRaises(ValueError):
            mars.Image.from_buffer(raw, 3, 2)
        with self.assertRaises(ValueError):
            mars.Image.from_buffer(memoryview(raw)[1:9], 2, 2, dtype="uint16")
        with self.assertRaises(ValueError):
            mars.Image.from_buffer(memoryview(raw)[::2], 6, 3)
        with self.assertRaises(ValueError):
            mars.Image(-1, 1)
        self.assertEqual(mars.Image.from_buffer(b"abcd", 2, 2, copy=True)[0, 0], 97)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_raw_to_file(self):
        ws = mars.IspWorkspace()
        raw = mars.unpack_mono10(bytes(range(240)) * 16, 64, 48, as_image=True)
        for out16 in (False, True):
            pipe = mars.IspPipeline(out16=out16)
            rgb = pipe.run(raw, workspace=ws)
            self.assertIsInstance(rgb, mars.Image)
            self.assertEqual(rgb.shape, (48, 64, 3))
            self.assertIs(pipe.run(raw, workspace=ws), rgb)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "rgb.png"
                rgb.save(path)
                self.assertEqual(mars.imread(path).buffer, rgb.buffer)
                if not out16:
                    path = path.with_suffix(".jpg")
                    rgb.save(path, quality=90)
                    self.assertEqual(mars.imread(path).shape, rgb.shape)
        if importlib.util.find_spec("numpy") is None:
            self.assertNotIn("numpy", sys.modules)
            self.assertNotIn("PIL", sys.modules)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_halfway_rounding(self):
        pipe = mars.IspPipeline(raw_only=True, raw_steps=(), demosaic="ea")
        for value, expected in ((1, 0), (3, 2), (5, 2), (511, 255)):
            raw = mars.Image.from_buffer(value.to_bytes(2, sys.byteorder) * 256, 16, 16, dtype="uint16", copy=True)
            out = pipe.run(raw, white_level=510)
            self.assertEqual(out[8, 8, 0], expected)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_operations(self):
        src = mars.Image.from_buffer(bytearray([10, 20, 30, 40]), 2, 2)
        self.assertEqual(src.mean(), 25)
        self.assertEqual(src.normalize().buffer.tolist(), [[0, 85], [170, 255]])
        self.assertEqual(src.gamma(1).buffer, src.buffer)
        with self.assertRaises(ValueError):
            src.gamma(0)
        rgb = mars.convert(src.resize(32, 24), "gray_to_rgb", strict=True)
        self.assertEqual(mars.merge_channels(mars.split_channels(rgb)).buffer, rgb.buffer)
        dst = mars.Image(32, 24, 3)
        self.assertIs(rgb.resize(32, 24, out=dst), dst)
        self.assertEqual(mars.in_range(rgb, 0, (255, 255, 255), strict=True).mean(), 255)
        self.assertEqual(mars.filter2d(rgb, [[1.0]], strict=True).buffer, rgb.buffer)
        self.assertEqual(mars.gaussian_blur(rgb, 1).shape, rgb.shape)
        self.assertEqual(mars.stitch.stitch_fixed([rgb, rgb], 16, 0).shape, (24, 48, 3))
        self.assertEqual(mars.rot90(rgb).shape, (32, 24, 3))
        self.assertEqual(mars.decode_png(mars.encode_png(rgb), as_image=True).buffer, rgb.buffer)

    @unittest.skipUnless(mars.available(), "native library required")
    def test_overlapping_out(self):
        data = bytearray(256)
        raw = mars.Image.from_buffer(memoryview(data)[:64], 8, 8)
        out = mars.Image.from_buffer(memoryview(data)[1:193], 8, 8, 3)
        with self.assertRaises(ValueError):
            mars.demosaic(raw, "RGGB", out=out)
        alias = mars.Image.from_buffer(memoryview(data)[1:65], 8, 8)
        self.assertIsNot(mars.invert(raw, out=alias), alias)

    @unittest.skipUnless(mars.available() and importlib.util.find_spec("numpy"), "NumPy parity")
    def test_numpy_parity(self):
        import numpy as np
        rng = np.random.default_rng(42)
        ws = mars.IspWorkspace()
        for dtype, white in (("uint8", 255), ("uint16", 1023)):
            arr = rng.integers(0, white + 1, (65, 81), dtype=dtype)
            img = mars.Image.from_buffer(arr, 81, 65, dtype=dtype)
            self.assertTrue(np.shares_memory(arr, np.asarray(img)))
            for options in ({}, {"out16": True}, {"raw_only": True}):
                pipe = mars.IspPipeline(**options)
                expected = pipe.run(arr, white_level=white, workspace=ws)
                result = pipe.run(img, white_level=white, workspace=ws)
                self.assertIsInstance(result, mars.Image)
                np.testing.assert_array_equal(np.asarray(result), expected)


if __name__ == "__main__":
    if not mars.available():
        raise RuntimeError("The installed wheel must include the native library")
    if importlib.util.find_spec("numpy") or importlib.util.find_spec("PIL"):
        raise RuntimeError("Run this standalone check without NumPy and Pillow")
    # Count actual public function entries, collapsing aliases in the config catalog.
    import inspect
    from mars_isp.config import Config, _operation
    public = {inspect.unwrap(_operation(k)).__code__: k for k in Config.operations()}
    seen = set()

    def record(frame, event, arg):
        if event == "call" and frame.f_code in public:
            seen.add(frame.f_code)

    sys.setprofile(record)
    try:
        run = unittest.main(exit=False)
    finally:
        sys.setprofile(None)
    missing = sorted(public[code] for code in public.keys()-seen)
    print(f"Exercised {len(seen)}/{len(public)} public functions without NumPy or Pillow")
    if missing:
        print("Missing calls:", missing)
    sys.exit(int(not run.result.wasSuccessful() or bool(missing)))
