import argparse
import json
import logging
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from terminology import occurrences

LOGGER = logging.getLogger("glossary_server")


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Serve a frozen season glossary over MCP stdio."
    )
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args()
    configure_logging(args.log_level)

    snapshot_path = args.snapshot.expanduser().resolve()
    LOGGER.info("Loading glossary snapshot: %s", snapshot_path)
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        LOGGER.exception("Glossary snapshot does not exist: %s", snapshot_path)
        raise SystemExit(1) from exc
    except json.JSONDecodeError as exc:
        LOGGER.exception(
            "Glossary snapshot is not valid JSON: %s", snapshot_path)
        raise SystemExit(1) from exc
    except OSError as exc:
        LOGGER.exception("Unable to read glossary snapshot: %s", snapshot_path)
        raise SystemExit(1) from exc

    try:
        terms = snapshot["terms"]
        examples = snapshot["examples"]
    except KeyError as exc:
        LOGGER.exception(
            "Glossary snapshot is missing required 'terms' or 'examples' data"
        )
        raise SystemExit(1) from exc

    LOGGER.info(
        "Snapshot loaded: target=%r, terms=%d, examples=%d",
        snapshot.get("target"),
        len(terms),
        len(examples),
    )

    server = FastMCP("Subtitle glossary")

    @server.tool()
    def lookup_term(query: str) -> list[dict]:
        """Look up preferred translations and aliases."""
        cleaned_query = query.strip()
        LOGGER.debug("lookup_term query=%r", cleaned_query)
        term = cleaned_query.casefold()
        if not term:
            LOGGER.warning("lookup_term received an empty query")
            return []

        matches = []
        for entry in terms:
            values = [
                entry["source"],
                entry["preferred"],
                *entry.get("variants", []),
            ]
            if any(term in value.casefold() for value in values):
                matches.append(entry)
                if len(matches) == 8:
                    break

        LOGGER.info("lookup_term query=%r returned %d result(s)",
                    cleaned_query, len(matches))
        return matches

    @server.tool()
    def find_occurrences(query: str) -> list[dict]:
        """Find evidence in the source subtitles."""
        cleaned_query = query.strip()
        LOGGER.debug("find_occurrences query=%r", cleaned_query)
        matches = occurrences(examples, cleaned_query)
        LOGGER.info(
            "find_occurrences query=%r returned %d result(s)",
            cleaned_query,
            len(matches),
        )
        return matches

    LOGGER.info("Starting Subtitle glossary MCP server over stdio")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
