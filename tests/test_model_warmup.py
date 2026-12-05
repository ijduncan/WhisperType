import io
import unittest
from types import SimpleNamespace
from unittest import mock

import whispertype


class WarmupTests(unittest.TestCase):
    def make_app(self, engine):
        app = whispertype.WhisperType(dict(whispertype.DEFAULT_CONFIG))
        app.engine = engine
        app.model = mock.Mock()
        app.model.transcribe.return_value = (iter([SimpleNamespace(text="")]), None)
        app._model_used_at = 0.0
        return app

    def test_mlx_warm_runs_the_model_and_marks_it_used(self):
        app = self.make_app("mlx")
        app._warm_model()
        app.model.warm.assert_called_once()
        self.assertGreater(app._model_used_at, 0.0)

    def test_ct2_warm_decodes_a_second_of_silence(self):
        app = self.make_app("ct2")
        app._warm_model()
        audio = app.model.transcribe.call_args.args[0]
        self.assertEqual(audio.size, app.cfg["sample_rate"])
        self.assertFalse(app.model.transcribe.call_args.kwargs["vad_filter"])

    def test_a_failed_warm_up_is_harmless(self):
        app = self.make_app("mlx")
        app.model.warm.side_effect = RuntimeError("gpu busy")
        app._warm_model()  # no exception
        self.assertEqual(app._model_used_at, 0.0)


class TimestampedLogTests(unittest.TestCase):
    def test_each_line_gets_one_time_prefix(self):
        out = io.StringIO()
        log = whispertype.TimestampedLog(out)
        with mock.patch.object(whispertype.time, "strftime", return_value="10:00:00 "):
            log.write("first line\nsecond ")
            log.write("half\n")
        self.assertEqual(out.getvalue(), "10:00:00 first line\n10:00:00 second half\n")


if __name__ == "__main__":
    unittest.main()
