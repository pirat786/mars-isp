import ctypes
import os
import unittest

import mars_isp


@unittest.skipUnless(os.environ.get("MARS_ISP_TEST_FAKE_ARAVIS") == "1", "Set MARS_ISP_TEST_FAKE_ARAVIS=1")
class FakeAravisSessionTest(unittest.TestCase):
    def test_free_run_and_software_trigger_after_roi_change(self):
        aravis = ctypes.CDLL("libaravis-0.8.so.0")
        aravis.arv_enable_interface.argtypes = [ctypes.c_char_p]
        aravis.arv_enable_interface.restype = None
        aravis.arv_enable_interface(b"Fake")
        backend = mars_isp.AravisBackend()
        device_id = next(
            backend.get_device_id(i) for i in range(backend.get_n_devices())
            if backend.get_device_id(i).startswith("Fake_")
        )

        with backend.Camera.new(device_id) as camera:
            camera.set_string("PixelFormat", "BayerRG8")
            self.assertEqual(camera.get_string("PixelFormat"), "BayerRG8")
            camera.set_region(0, 0, 320, 240)
            camera.set_float("ExposureTimeAbs", 3000)
            self.assertAlmostEqual(camera.get_float("ExposureTimeAbs"), 3000.0)
            self.assertEqual(camera.get_region(), (0, 0, 320, 240))
            self.assertFalse(camera.configure_software_trigger(False))
            with camera.create_capture_stream(4) as stream:
                camera.start_acquisition()
                frame = stream.pop_latest_buffer(2_000_000)
                self.assertIsNotNone(frame)
                with frame:
                    self.assertEqual(frame.get_status(), backend.BufferStatus.SUCCESS)
                    self.assertEqual((frame.get_image_width(), frame.get_image_height()), (320, 240))
                    self.assertEqual(len(frame.get_data()), 320 * 240)
                    with self.assertRaises(mars_isp.AravisError):
                        stream.close()
                with self.assertRaises(mars_isp.AravisError):
                    frame.get_data()
                camera.stop_acquisition()

            camera.set_region(8, 4, 160, 120)
            self.assertEqual(camera.get_region(), (8, 4, 160, 120))
            self.assertTrue(camera.configure_software_trigger(True))
            with camera.create_capture_stream(4) as stream:
                camera.start_acquisition()
                # FakeStream produces frames periodically even when TriggerMode is On.
                self.assertEqual(camera.get_string("TriggerMode"), "On")
                self.assertEqual(camera.get_string("TriggerSource"), "Software")
                camera.software_trigger()
                frame = stream.timeout_pop_buffer(2_000_000)
                self.assertIsNotNone(frame)
                with frame:
                    self.assertEqual(frame.get_status(), backend.BufferStatus.SUCCESS)
                    self.assertEqual((frame.get_image_width(), frame.get_image_height()), (160, 120))
                    self.assertEqual(len(frame.get_data()), 160 * 120)
                camera.stop_acquisition()
