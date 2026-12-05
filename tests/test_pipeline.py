import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import translate_sub as app
from langgraph.errors import GraphRecursionError
from pipeline import Cache, Line, Review, SingleLine, Translation, translate_episode


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(
            language="pt-BR", review_model=None, model="test", terms=[], batch_size=2,
            cache=Cache(self.root / "state.sqlite"), resume=True, batch_api=False,
            flagged_only=False, encoding="utf-8", review=False, subtitles_only=False
        )
        self.cues = [
            ("1", "00:00:00,000 --> 00:00:00,400", "Hello"),
            ("2", "00:00:00,500 --> 00:00:00,900", "Bye")
        ]

    def test_invalid_ids_split_then_resume(self):
        model = Mock()

        def structured(schema, **kwargs):
            def invoke(messages):
                rows = json.loads(messages[-1]["content"])["items"]
                if schema is SingleLine:
                    return SingleLine(text=rows[0]["text"] + "!")
                return Translation(items=[Line(id=99, text="bad")])
            return SimpleNamespace(invoke=invoke)

        model.with_structured_output.side_effect = structured
        expected = ["Hello!", "Bye!"]
        self.assertEqual(translate_episode(self.cues, self.args, model, self.args.cache), expected)
        self.assertEqual(translate_episode(self.cues, self.args, Mock(), self.args.cache), expected)

    def test_exhausted_reviewer_then_resume(self):
        agent = Mock()
        agent.invoke.side_effect = GraphRecursionError("limit")
        drafts = ["Hi", "Goodbye"]
        with patch.object(app, "ChatOpenAI") as model:
            direct = model.return_value.with_structured_output.return_value
            direct.invoke.return_value = Review(edits=[Line(id=1, text="Tchau")])
            app.apply_review(self.cues, drafts, agent, self.args)
            self.assertEqual(drafts, ["Hi", "Tchau"])
            app.apply_review(self.cues, ["Hi", "Goodbye"], agent, self.args)
            direct.invoke.assert_called_once()
            agent.invoke.assert_called_once()

    def test_target_track_and_legacy_outputs(self):
        srt = self.root / "source.srt"
        srt.write_text("\n\n".join("\n".join(row) for row in self.cues) + "\n")
        video = self.root / "episode.mkv"
        app.run_subprocess_command(
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:d=1",
            "-i", srt, "-map", "0", "-map", "1", "-metadata:s:s:0", "language=pob",
            "-c:v", "mpeg4", video
        )
        out = self.root / "outputs"
        with patch.object(app, "ChatOpenAI"), patch.object(app, "translate_episode") as translate:
            final = app.process(video, self.args, out)
            self.assertEqual(app.parse_srt(final.read_text()), self.cues)
            self.assertTrue((out / "episode.mp4").is_file())
            self.assertIn("Already complete", app.process(video, self.args, out))
            translate.assert_not_called()

    def test_batch_order_and_remote_id(self):
        from pipeline import batch_translate

        api = Mock()
        api.batches.create.return_value.id = "batch-1"
        api.batches.retrieve.return_value = SimpleNamespace(status="completed", output_file_id="result")
        api.files.content.return_value.text = "\n".join(json.dumps({
            "custom_id": key, "response": {"status_code": 200, "body": {
                "choices": [{"message": {"content": key}}]
            }}
        }) for key in ["b", "a"])
        output = {}
        jobs = {"a": {}, "b": {}}
        with patch("openai.OpenAI", return_value=api):
            batch_translate(jobs, "test", self.args.cache, output.__setitem__, list(jobs))
            batch_translate({"b": {}}, "test", self.args.cache, output.__setitem__, list(jobs))
        self.assertEqual(output, {"a": "a", "b": "b"})
        api.batches.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
