# Season subtitle translator

Translate SRT files or embedded text tracks, preserve cue timings, and optionally review wording across a season. Directory inputs are recursive. Output mirrors the input folders.

## Install and run

Use Python 3.10+, FFmpeg and FFprobe. Set `OPENAI_API_KEY` in your environment.

```bash
python -m pip install -r requirements.txt
python src/translate_sub.py --language pt-BR --workers 4 \
  --files /path/to/season --output-dir /path/to/output --review --resume
```

Video outputs include an MP4, a cleaned source SRT and a target SRT. Use `--subtitles-only` to skip the MP4. Standalone SRT inputs produce only the target SRT. A matching tagged track supplies the draft directly. Generic Portuguese still goes through translation for a pt-BR target. Image subtitles and audio-only transcription are outside the supported inputs.

## Recovery and cost

- Validated translation and review batches are committed separately in SQLite. Use `--resume` to reuse them. Invalid translation IDs trigger smaller requests, down to one cue without an ID to generate. An exhausted review agent falls back to a single structured review call. Invalid fallback output stops that episode with its earlier checkpoints intact.
- Completed outputs from older versions can be adopted with `--resume` when the expected files exist and SRT IDs and timings match. These checks cannot identify the old model or verify wording. Partial or mismatched outputs are reported for inspection. Old failed runs have no recoverable in-memory drafts.
- To change the model, glossary or review policy for an already published episode, select a new output directory. Pass `--resume --cache-db /path/to/output/checkpoints.sqlite3` to reuse compatible stages.
- `--batch-size` controls cues per request. `--batch-api` submits translation requests as an asynchronous OpenAI batch per episode and polls until completion (24-hour service window). Restart with the same settings to reattach. Missing or malformed results use synchronous repair at standard rates. Review and terminology use synchronous calls. Workers control concurrent episodes.

## Review and terminology

| Option | Behavior |
| --- | --- |
| `--review` | Review all batches with timing, reading speed and line lengths. Search sees corrections from earlier batches. |
| `--flagged-only` | Review cues with glossary mismatches, invalid duration, over 17 characters/second, over 42 characters/line, or more than two lines. These are initial editorial heuristics. |
| `--review-model NAME` | Select a separate reviewer. Defaults to the translation model. |
| `--season-glossary` | Extract source cues across the input set, suggest terms from recurring capitalized expressions and freeze one evidence-linked glossary before workers start. The heuristic suits Latin-script sources best. |

The glossary snapshot contains source dialogue and local source paths. To expose read-only `lookup_term` and `find_occurrences` tools to an MCP client, install `requirements-mcp.txt` and configure the client to launch the following stdio command with absolute paths:

```bash
python src/glossary_server.py /path/to/output/glossary-SNAPSHOT.json
```

## Evaluate

For two episodes with shared terminology, generate three variants in separate directories: translation only, full review, and full review with the season glossary. Compare aligned outputs per episode:

```bash
python src/evaluate_subtitles.py source.srt baseline.srt reviewed.srt glossary.srt > sample.csv
python -m unittest discover -s tests -v
```

The evaluator prints readability counts and exports a reproducible sample for human review. Record meaning errors, terminology inconsistencies and corrections across both samples. Compare provider usage/cost per episode separately; a readability flag alone does not establish a translation error.
