from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import engine
import video_benchmark as benchmark


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.landmarks = np.array([[102., 94.], [156., 94.], [128., 128.], [129., 158.]])
        self.track = np.repeat(self.landmarks[None], 13, axis=0)

    def test_translation_is_followed_without_delay(self):
        self.track[6] += [30., 21.]
        affine = engine.mouth_transform(self.track, 6)
        np.testing.assert_allclose(affine @ np.r_[self.track[6, 3], 1], [44, 40])

    def test_single_frame_jitter_is_damped(self):
        self.track[6, 3, 0] += 8
        affine = engine.mouth_transform(self.track, 6)
        x, _ = affine @ np.r_[self.landmarks[3], 1]
        self.assertLess(abs(x - 44), 4)

    def test_degenerate_track(self):
        with self.assertRaises(ValueError):
            engine.mouth_transform(np.zeros_like(self.track), 6)

    def test_fallback_rescales_landmarks_but_not_score(self):
        obs = np.arange(15, dtype=float)
        obs[2] = 40
        obs[-1] = .94
        detector = Mock()
        detector.detect.return_value = (1, np.array([obs]))
        self.assertIsNone(engine.locate(detector, None))
        scaled = engine.locate(detector, None, 2)
        np.testing.assert_allclose(scaled[:14], obs[:14]*2)
        self.assertEqual(scaled[-1], .94)
        detector.detect.return_value = (2, np.array([obs, obs]))
        with self.assertRaisesRegex(ValueError, 'Multiple faces'):
            engine.locate(detector, None, 2)

    def test_rejection_counts_every_reference_word(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'example.mp4').touch()
            (path/'example.txt').write_text("Text:  WE WERE THERE\nConf: 5")
            with patch.object(benchmark, 'analyze', side_effect=ValueError('Tracking lost')):
                rows = list(benchmark.evaluate(path))
        self.assertEqual(benchmark.summarize(rows)['wer'], 1)
        self.assertEqual(rows[0]['errors'], 3)

    def test_word_edits(self):
        self.assertEqual(benchmark.edits('A B C D'.split(), 'A Z C'.split()), 2)
