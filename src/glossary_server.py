import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from terminology import occurrences


def main():
    parser = argparse.ArgumentParser(
        description="Serve a frozen season glossary over MCP stdio."
    )
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    server = FastMCP("Subtitle glossary")

    @server.tool()
    def lookup_term(query: str) -> list[dict]:
        """Look up preferred translations and aliases."""
        term = query.strip().casefold()
        return [entry for entry in snapshot["terms"] if term and any(
            term in value.casefold() for value in [entry["source"], entry["preferred"], *entry["variants"]]
        )][:8]

    @server.tool()
    def find_occurrences(query: str) -> list[dict]:
        """Find evidence in the source subtitles."""
        return occurrences(snapshot["examples"], query)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
