"""Run with unittest in a clean wheel installation or with the full pytest suite."""
import importlib.util
import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path

import mars_isp as mars


class ImageTests(unittest.TestCase):
    def test_imports(self):
        for mod in pkgutil.walk_packages(mars.__path__, mars.__name__ + "."):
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
    unittest.main()
