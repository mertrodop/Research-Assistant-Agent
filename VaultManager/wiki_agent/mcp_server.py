"""MCP server (stdio). `python -m wiki_agent.mcp_server --loop add|maintain` exposes only that loop's tools (+ previews)."""
import argparse

from mcp.server.fastmcp import FastMCP

from .tools import LOOPS, PREVIEW, TOOL_KINDS, Workspace


def build_server(loop: str, ws: Workspace | None = None) -> FastMCP:
    ws = ws or Workspace()
    server = FastMCP(f"wiki-{loop}")
    for name in LOOPS[loop]:
        server.tool(name=name)(getattr(ws, name))
        if TOOL_KINDS[name] == "write":
            server.tool(name=PREVIEW + name)(getattr(ws, PREVIEW + name))
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", choices=sorted(LOOPS), required=True)
    build_server(ap.parse_args().loop).run()
