"""CLI.

  python -m writer inventory --vault PATH
  python -m writer run --vault PATH --goal "..." [--out DIR] [--llm api|offline] [--no-compile]
                       [--alias cutout=<ocr-note-slug>]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from writer.config import PACKAGE_ROOT, Limits, make_settings
from writer.graph import Run, run_status, run_writer
from writer.llm import LLMError, OpenAICompatLLM
from writer.offline import OfflinePolicy
from writer.vault import Vault


def _aliases(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--alias needs id=slug, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="writer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory", help="show what the writer sees in a vault")
    inv.add_argument("--vault", required=True, type=Path)
    inv.add_argument("--alias", action="append", default=[])
    sub.add_parser("check-llm", help="show the key's limits (never the key) and make one test call")
    run = sub.add_parser("run", help="write a paper draft")
    run.add_argument("--vault", required=True, type=Path)
    run.add_argument("--goal", required=True)
    run.add_argument("--out", type=Path, default=None)
    run.add_argument("--llm", choices=["api", "offline"], default="api")
    run.add_argument("--no-compile", action="store_true")
    run.add_argument("--alias", action="append", default=[], help="reproducer id=OCR note slug")
    run.add_argument("--memory", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.cmd == "inventory":
        v = Vault(args.vault, _aliases(args.alias))
        print(json.dumps(v.inventory(), indent=1, ensure_ascii=False))
        return 0

    if args.cmd == "check-llm":
        return check_llm()

    name = re.sub(r"[^a-z0-9]+", "-", args.goal.lower()).strip("-")[:40] or "draft"
    out = args.out or PACKAGE_ROOT / "outputs" / "drafts" / name
    settings = make_settings(args.vault, out, args.memory, compile=not args.no_compile,
                             paper_aliases=_aliases(args.alias))
    if args.llm == "offline":
        settings.limits = Limits()  # free-tier bounds are for the API model only
    vault = Vault(settings.vault_dir, settings.paper_aliases)
    try:
        llm = (OfflinePolicy(settings.limits.token_budget) if args.llm == "offline"
               else OpenAICompatLLM(settings.llm, settings.limits.token_budget))
    except LLMError as e:
        print(f"error: {e}\n(use --llm offline to run without a model)", file=sys.stderr)
        return 2
    r = Run(settings=settings, vault=vault, llm=llm)
    r.event("start", f"goal={args.goal!r} vault={vault.root} notes={len(vault.notes)} model={llm.name}")
    state = run_writer(args.goal, r)
    print(f"\nOutput: {out}")
    print((out / "report.md").read_text(encoding="utf-8"))
    return 0 if run_status(state) == "ok" else 1


def check_llm() -> int:
    import httpx
    from pydantic import BaseModel

    s = make_settings(Path("."), Path("."))
    key = s.llm.api_key()
    print(f"model: {s.llm.model} (free: {s.llm.is_free}), json_mode: {s.llm.json_mode}, "
          f"base_url: {s.llm.base_url}")
    if not key:
        print("no API key found (OPENROUTER_API_KEY / OPEN_ROUTER_API_KEY or src/writer/.env)")
        return 2
    if "openrouter.ai" in s.llm.base_url:
        r = httpx.get(f"{s.llm.base_url}/key", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if r.status_code != 200:
            print(f"key check failed: HTTP {r.status_code}")
            return 2
        d = r.json().get("data", {})
        print("key: " + ", ".join(f"{k}={d.get(k)}" for k in
                                  ("label", "is_free_tier", "limit", "limit_remaining", "usage")))

    class Ping(BaseModel):
        answer: str

    try:
        out = OpenAICompatLLM(s.llm).structured(
            Ping, task="ping", system="You answer briefly.", user='Reply with answer="ok".')
    except LLMError as e:
        print(f"test call failed: {e}")
        return 1
    print(f"test call ok: {out.answer!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
