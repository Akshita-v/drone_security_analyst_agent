import unittest

from main import _should_caption_frame


class CaptionScheduleTests(unittest.TestCase):
    def test_informational_frames_wait_for_next_caption_keyframe(self) -> None:
        self.assertFalse(
            _should_caption_frame(
                timestamp_sec=8.0,
                last_keyframe_ts=0.0,
                interval_sec=15.0,
                has_security_alert=False,
            )
        )

    def test_scheduled_keyframes_and_real_alerts_get_captions(self) -> None:
        self.assertTrue(
            _should_caption_frame(
                timestamp_sec=15.0,
                last_keyframe_ts=0.0,
                interval_sec=15.0,
                has_security_alert=False,
            )
        )
        self.assertTrue(
            _should_caption_frame(
                timestamp_sec=8.0,
                last_keyframe_ts=0.0,
                interval_sec=15.0,
                has_security_alert=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
