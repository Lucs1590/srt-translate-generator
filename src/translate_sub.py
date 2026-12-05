#!/usr/bin/env python3
"""Translate SRT files or embedded text subtitles in videos."""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.exceptions import OutputParserException
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from pipeline import (
    REVIEW, Cache, Review, checked, digest, messages,
    reading_metrics, translate_episode
)
from terminology import season_glossary

TEXT_CODECS = {"subrip", "ass", "ssa", "mov_text",
               "webvtt", "text", "microdvd", "sami"}
VIDEO_SUFFIXES = {".mkv", ".mp4", ".m4v",
                  ".mov", ".avi", ".webm", ".ts", ".m2ts"}
TIMING = re.compile(
    r"\d{2,}:\d{2}:\d{2}[,.]\d{3}\s+-->\s+\d{2,}:\d{2}:\d{2}[,.]\d{3}(?:\s+.*)?")
TAGS = re.compile(r"</?(?:i|b|u|font|s|span)\b[^>]*>|\{\\[^}]*\}", re.I)


def run_subprocess_command(*command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
        check=False
    )
    if result.returncode:
        raise ValueError(
            result.stderr.strip() or f"Command failed: {command[0]}"
        )
    return result.stdout


def select_tracks(path, target=None):
    streams = json.loads(
        run_subprocess_command(
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_streams",
            path
        )
    )["streams"]
    videos = [
        stream for stream in streams if stream["codec_type"] == "video" and not stream.get("disposition", {}).get("attached_pic")
    ]
    audio = [
        stream for stream in streams if stream["codec_type"] == "audio"
    ]
    subs = [
        stream for stream in streams if stream["codec_type"] == "subtitle" and stream["codec_name"] in TEXT_CODECS
    ]
    if not subs:
        raise ValueError(
            "No supported text subtitle track found. Provide an external SRT file."
        )

    def tags(stream):
        metadata = stream.get("tags", {})
        language = metadata.get("language", "").lower()
        title = metadata.get("title", "").lower()
        return language, title

    def japanese(stream):
        language, title = tags(stream)

        language_indicates_japanese = language in {"ja", "jpn"}
        title_indicates_japanese = "japanese" in title
        title_indicates_description = "description" in title

        is_japanese_audio = language_indicates_japanese or title_indicates_japanese
        is_regular_audio = not title_indicates_description

        return is_japanese_audio and is_regular_audio

    def priority(stream):
        language, title = tags(stream)

        is_brazilian_portuguese = (
            language in {"pob", "pt-br"}
            or any(label in title for label in ("brasil", "brazil", "pt-br", "ptbr"))
        )

        is_portuguese = (
            language in {"por", "pt", "pt-pt"}
            or any(label in title for label in ("português", "portuguese"))
        )

        is_english = language in {"eng", "en"} or "english" in title

        is_forced = bool(stream.get("disposition", {}).get("forced"))
        title_marks_special_track = re.search(
            r"forced|signs|songs", title) is not None
        is_special_track = is_forced or title_marks_special_track

        if is_brazilian_portuguese:
            language_rank = 4
        elif is_portuguese:
            language_rank = 3
        elif is_english:
            language_rank = 2
        elif language in {"", "und"}:
            language_rank = 1
        else:
            language_rank = 0

        is_regular_track = not is_special_track
        is_full_track = "full" in title

        return is_regular_track, bool(target and matches_target(stream, target)), language_rank, is_full_track

    return next(iter(videos), None), max(audio, key=japanese, default=None), max(subs, key=priority)


def parse_srt(content):
    cues = []
    for block in re.split(r"\n[ \t]*\n+", content.strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit() or not TIMING.fullmatch(lines[1].strip()):
            raise ValueError(f"Invalid SRT block near {block[:60]!r}")
        dialogue = TAGS.sub("", "\n".join(lines[2:])).strip()
        if not dialogue:
            raise ValueError(f"Cue {lines[0]} is empty after markup removal.")
        cues.append((lines[0], lines[1], dialogue))
    return cues


def build_reviewer(model, cues, drafts):
    @tool
    def search_episode(query: str) -> list[dict]:
        """Find up to eight occurrences of a name or phrase in this episode's source or draft."""
        term = query.casefold().strip()
        matches = []
        for index, (_, _, source) in enumerate(cues):
            if term and (term in source.casefold() or term in drafts[index].casefold()):
                matches.append({
                    "id": index,
                    "source": source,
                    "draft": drafts[index]
                })
                if len(matches) == 8:
                    break
        return matches

    return create_agent(
        model=ChatOpenAI(model=model, timeout=90, max_retries=2),
        tools=[search_episode],
        response_format=ToolStrategy(Review),
        system_prompt=REVIEW + " Search the episode only when necessary. Limit searches to two."
    )


def apply_review(cues, drafts, agent, args):
    model_name = args.review_model or args.model
    fallback = ChatOpenAI(
        model=model_name,
        timeout=90,
        max_retries=2
    ).with_structured_output(
        Review,
        method="json_schema",
        strict=True
    )
    history = digest(
        "review-v2",
        args.flagged_only,
        REVIEW,
        model_name,
        args.language,
        args.terms,
        cues,
        drafts
    )
    for start in range(0, len(cues), args.batch_size):
        indices = range(start, min(start + args.batch_size, len(cues)))
        batch = [
            {
                "id": idx,
                "source": cues[idx][2],
                "draft": drafts[idx],
                "reading": reading_metrics(cues[idx][1], drafts[idx])
            } for idx in indices
        ]
        if args.flagged_only:
            batch = [item for item in batch if (
                item["reading"]["duration_seconds"] <= 0
                or (item["reading"]["characters_per_second"] or 0) > 17
                or max(item["reading"]["line_lengths"]) > 42
                or len(item["reading"]["line_lengths"]) > 2
                or any(
                    term["source"].casefold() in item["source"].casefold()
                    and term["preferred"].casefold() not in item["draft"].casefold()
                    for term in args.terms
                )
            )]
            if not batch:
                continue
        allowed = {item["id"] for item in batch}
        payload = {
            "target": args.language,
            "glossary": args.terms,
            "cues": batch
        }
        key = digest(history, payload)
        saved = args.cache.get(key) if args.resume else None
        if saved is None:
            try:
                result = agent.invoke(
                    {"messages": messages(REVIEW, payload)[1:]},
                    config={"recursion_limit": 12}
                )["structured_response"]
                edits = checked(result.edits, allowed, False)
            except (GraphRecursionError, ValueError, OutputParserException):
                print(
                    f"[!] Direct review fallback at cue {start + 1}.",
                    file=sys.stderr
                )
                result = fallback.invoke(messages(REVIEW, payload))
                edits = checked(result.edits, allowed, False)
            saved = [edits.get(idx, drafts[idx]) for idx in indices]
            args.cache.put(key, saved)
        drafts[start:start + len(saved)] = saved
        history = digest(history, saved)


def discover_inputs(paths, output):
    jobs = {}
    output = output.resolve()
    for path in paths:
        path = path.resolve()
        if path.is_dir():
            if path.is_relative_to(output):
                raise ValueError(
                    "Use an output directory separate from the input tree or nested inside it.")
            entries = []
            for directory, children, names in os.walk(path):
                parent = Path(directory)
                children[:] = sorted(child for child in children if (
                    parent / child).resolve() != output)
                for name in sorted(names):
                    entry = parent / name
                    if entry.suffix.lower() in VIDEO_SUFFIXES | {".srt"} and entry.is_file():
                        entries.append(
                            (entry, output / parent.relative_to(path)))
        elif path.is_file():
            entries = [(path, output)]
        else:
            raise ValueError(f"Input does not exist: {path}")
        for entry, destination in entries:
            if entry.resolve() in jobs:
                continue
            jobs[entry.resolve()] = destination
    return jobs


def extract_source(path, args, original):
    if path.suffix.lower() == ".srt":
        return parse_srt(path.read_text(encoding=args.encoding)), None
    tracks = select_tracks(path, args.language)
    video, _, sub = tracks
    if not video:
        raise ValueError("No video track found.")
    run_subprocess_command(
        "ffmpeg", "-nostdin", "-v", "error", "-i", path,
        "-map", f"0:{sub['index']}", "-c:s", "srt", original
    )
    return parse_srt(original.read_text(encoding="utf-8-sig")), tracks


def read_source(path, args):
    with TemporaryDirectory() as directory:
        return extract_source(path, args, Path(directory) / "source.srt")


def matches_target(stream, target):
    tags = stream.get("tags", {})
    language = tags.get("language", "").lower().replace("_", "-")
    title = tags.get("title", "").lower()
    if target.lower() == "pt-br":
        return language in {"pt-br", "pob"} or (
            language in {"por", "pt", "und", ""} and
            re.search(r"pt[- ]?br\b|brazil|brasil", title) is not None
        )
    aliases = {"eng": "en", "jpn": "ja", "por": "pt", "spa": "es", "fra": "fr"}
    return aliases.get(language, language) == target.lower()


def process(path, args, destination):
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / f"{path.stem}.{args.language}.srt"
    with TemporaryDirectory(dir=destination) as directory:
        tmp = Path(directory)
        original = tmp / f"{path.stem}.srt"
        mp4 = tmp / f"{path.stem}.mp4"
        translated = tmp / final.name
        cues, tracks = extract_source(path, args, original)
        products = [original] if tracks else []
        if tracks and not args.subtitles_only:
            products.append(mp4)
        products.append(translated)
        existing = [product for product in products if (
            destination / product.name).exists()]
        if existing:
            if args.resume and len(existing) == len(products):
                expected = [(number, timing) for number, timing, _ in cues]
                for product in existing:
                    saved = destination / product.name
                    if product.suffix == ".srt":
                        rows = parse_srt(saved.read_text(encoding="utf-8-sig"))
                        if [(n, t) for n, t, _ in rows] != expected:
                            raise ValueError(
                                f"Existing subtitle timing differs: {saved}")
                    elif not saved.stat().st_size:
                        raise ValueError(f"Empty media output: {saved}")
                return f"Already complete: {final}"
            raise FileExistsError(
                f"Existing or partial outputs for {path.name}; use a separate output directory.")

        if tracks:
            original.write_text(
                "\n\n".join("\n".join(cue_segment)
                            for cue_segment in cues) + "\n",
                encoding="utf-8"
            )
        model = ChatOpenAI(model=args.model, timeout=90, max_retries=2)
        if tracks and matches_target(tracks[2], args.language):
            drafts = [cue[2] for cue in cues]
        else:
            drafts = translate_episode(cues, args, model, args.cache)
        if args.review:
            reviewer = build_reviewer(
                args.review_model or args.model, cues, drafts)
            apply_review(cues, drafts, reviewer, args)
        blocks = [
            "\n".join((number, timing, text)) for (number, timing, _), text in zip(cues, drafts, strict=True)
        ]
        translated.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        if mp4 in products:
            video, audio, _ = tracks
            command = ["ffmpeg", "-nostdin", "-v", "error",
                       "-i", path, "-map", f"0:{video['index']}"]
            if audio:
                command += ["-map", f"0:{audio['index']}",
                            "-c:a", "aac", "-b:a", "192k"]
            run_subprocess_command(*command, "-c:v", "copy", mp4)

        published = []
        try:
            for product in products:
                target = destination / product.name
                os.link(product, target)
                published.append(target)
        except OSError:
            for target in published:
                target.unlink(missing_ok=True)
            raise
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        help="Files or directories (searched recursively). Defaults to *.mkv in the current directory."
    )
    parser.add_argument(
        "--language",
        required=True,
        help="Target language tag, e.g. pt-BR, en, ja, zh-Hant"
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("converted")
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=30,
        help="Cues per translation request"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of files to process concurrently"
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Input encoding for standalone SRT files"
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Review each episode after translation"
    )
    parser.add_argument(
        "--review-model",
        help="Reviewer model (defaults to --model)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse validated batches and skip complete outputs"
    )
    parser.add_argument(
        "--season-glossary",
        action="store_true",
        help="Build one terminology snapshot before processing episodes"
    )
    parser.add_argument(
        "--subtitles-only",
        action="store_true",
        help="Skip MP4 generation"
    )
    parser.add_argument(
        "--batch-api",
        action="store_true",
        help="Submit translation requests through the OpenAI Batch API"
    )
    parser.add_argument(
        "--flagged-only",
        action="store_true",
        help="Review only cues with readability or glossary warnings"
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        help="Share checkpoints across output directories"
    )
    args = parser.parse_args()
    if args.flagged_only:
        args.review = True
    if not re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", args.language):
        parser.error("Use a language tag such as pt-BR.")
    try:
        files = discover_inputs(
            args.files or sorted(Path(".").glob("*.mkv")),
            args.output_dir
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not files or min(args.batch_size, args.workers) < 1:
        parser.error(
            "Provide input files and positive values for batch size and workers."
        )
    if any(not input_file.is_file() for input_file in files):
        parser.error("Input file does not exist.")

    names = []
    for input_file, destination in files.items():
        names.append(
            f"{destination}/{input_file.stem}.{args.language}.srt".casefold()
        )
        if input_file.suffix.lower() != ".srt":
            names.extend([
                f"{destination}/{input_file.stem}.srt".casefold(),
                f"{destination}/{input_file.stem}.mp4".casefold()
            ])
    if len(names) != len(set(names)):
        parser.error(
            "Output filenames collide. Run these inputs separately with different output directories."
        )

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set the OPENAI_API_KEY environment variable.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache = Cache(
        args.cache_db or args.output_dir/"checkpoints.sqlite3"
    )
    args.terms = season_glossary(
        files,
        args,
        read_source,
        args.cache
    ) if args.season_glossary else []
    failed = False

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [
            (input_file_path, pool.submit(process, input_file_path, args, destination)) for input_file_path, destination in files.items()
        ]
        for path, future in tasks:
            try:
                print(f"[+] {future.result()}")
            except Exception as exc:
                print(f"[-] {path}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
