"""Git provider: shallow-clone a paper's repo and read it without executing anything.

Safety:
  - git runs only via argument lists (no shell), with GIT_TERMINAL_PROMPT=0,
    GIT_LFS_SKIP_SMUDGE=1, hooks disabled and submodule recursion off.
  - Nothing from the clone is ever executed (no setup.py, scripts, hooks).
  - The destination must be absent or empty; it is never overwritten.
  - read_text refuses any path that resolves outside the repo (../ or symlink escape).
  - Credentials embedded in URLs are redacted from error messages.

Two ways a repo gets into <out>/repo:
  - clone_repo: a shallow clone of a GitHub repo (read-only use; nothing from it runs here).
  - snapshot_local_repo: a local "file:" code link (e.g. the SYNTHETIC toy fixture) copied in
    and committed as a fresh one-commit repo. This is the ONLY place the tool runs
    state-changing git (init / add / commit), and only inside <out>/repo: a tool-owned,
    gitignored folder (runs/), never the project's own repository. Approved (M4-S3 review).
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import time
from pathlib import Path

from reproducer.domain.inventory import FileInfo

# Applied to every git invocation: never run repo hooks, never touch submodules.
_SAFE_CONFIG = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "submodule.recurse=false",
    "-c",
    "advice.detachedHead=false",
)
_STDERR_CHARS = 2000
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class CloneError(RuntimeError):
    """git clone/fetch/checkout failed (message carries git's stderr, credentials redacted)."""


class UnsafePathError(ValueError):
    """Requested path resolves outside the repository."""


def validate_commit(commit: str) -> str:
    """Require a full 40-char lowercase hex sha (checked before any git runs)."""
    if not isinstance(commit, str) or not COMMIT_RE.match(commit):
        raise ValueError(f"commit must be a full 40-character lowercase hex sha, got {commit!r}")
    return commit


def _redact(text: str) -> str:
    """Drop userinfo (user:token@) from any URL in text."""
    return re.sub(r"(\w+://)[^/@\s]+@", r"\1***@", text)


def _git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env.update(extra or {})
    return env


def _run_git(
    args: list[str],
    *,
    cwd: Path | None,
    deadline: float,
    extra_env: dict[str, str] | None = None,
) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CloneError(f"git {args[0]} timed out (overall clone timeout exceeded)")
    cmd = ["git", *_SAFE_CONFIG, *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=_git_env(extra_env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=remaining,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise CloneError(f"git {args[0]} timed out") from None
    if proc.returncode != 0:
        stderr = _redact(proc.stderr.strip())[-_STDERR_CHARS:]
        raise CloneError(f"git {args[0]} failed (exit {proc.returncode}): {stderr}")
    return proc.stdout.strip()


def clone_repo(url: str, dest: Path, commit: str | None = None, timeout_s: int = 300) -> str:
    """Shallow-clone url into dest (optionally at commit). Returns the full HEAD sha. For a
    local file: code link, configure uses snapshot_local_repo instead (see the module
    docstring: the tool-owned git init under <out>/repo)."""
    if commit is not None:
        validate_commit(commit)
    dest = Path(dest)
    existed = dest.exists()
    if existed and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"clone destination {dest} exists and is not an empty directory")
    deadline = time.monotonic() + timeout_s
    try:
        if commit is None:
            _run_git(
                ["clone", "--depth", "1", "--no-recurse-submodules", "--", url, str(dest)],
                cwd=None,
                deadline=deadline,
            )
        else:
            _run_git(["init", "-q", str(dest)], cwd=None, deadline=deadline)
            _run_git(["remote", "add", "origin", url], cwd=dest, deadline=deadline)
            _run_git(
                ["fetch", "--depth", "1", "--no-recurse-submodules", "origin", commit],
                cwd=dest,
                deadline=deadline,
            )
            _run_git(["checkout", "-q", "--detach", "FETCH_HEAD"], cwd=dest, deadline=deadline)
        return _run_git(["rev-parse", "HEAD"], cwd=dest, deadline=deadline)
    except BaseException:
        # dest was absent or empty before we started, so removing what we wrote is safe.
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
            if existed:
                dest.mkdir(exist_ok=True)
        raise


# Fixed identity + dates: the same files always give the same commit sha.
SNAPSHOT_ENV = {
    "GIT_AUTHOR_NAME": "reproducer",
    "GIT_AUTHOR_EMAIL": "reproducer@localhost",
    "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+0000",
    "GIT_COMMITTER_NAME": "reproducer",
    "GIT_COMMITTER_EMAIL": "reproducer@localhost",
    "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+0000",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}
_SNAPSHOT_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")


def snapshot_local_repo(src: Path, dest: Path, timeout_s: int = 60) -> str:
    """Runs git init / add / commit, but only in dest (<out>/repo: tool-owned, gitignored),
    never in the project repository (approved; see the module docstring).

    A local source folder (a file: code link, e.g. a SYNTHETIC test fixture) as a fresh
    one-commit git repo at dest, with a fixed identity and date so the same files always give
    the same sha. Only dest (absent or empty) is written; src is never modified. Returns the
    HEAD sha."""
    src, dest = Path(src).resolve(), Path(dest)
    if not src.is_dir():
        raise CloneError(f"local repository {src} is not a directory")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"snapshot destination {dest} exists and is not empty")
    deadline = time.monotonic() + timeout_s
    try:
        shutil.copytree(src, dest, symlinks=True, ignore=_SNAPSHOT_IGNORE, dirs_exist_ok=True)
        cfg = ["-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false"]
        _run_git([*cfg, "init", "-q"], cwd=dest, deadline=deadline, extra_env=SNAPSHOT_ENV)
        _run_git(["add", "-A"], cwd=dest, deadline=deadline, extra_env=SNAPSHOT_ENV)
        _run_git([*cfg, "commit", "-q", "-m", "snapshot"], cwd=dest, deadline=deadline,
                 extra_env=SNAPSHOT_ENV)  # fmt: skip
        return _run_git(["rev-parse", "HEAD"], cwd=dest, deadline=deadline)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise


def head_sha(repo_dir: Path, timeout_s: int = 30) -> str:
    """Full HEAD sha of an existing checkout whose top level is exactly repo_dir.

    Repo discovery is fenced at repo_dir's parent (GIT_CEILING_DIRECTORIES), so a plain
    folder nested inside another repo (e.g. runs/x/repo inside the project) is rejected
    instead of reporting the outer repo's HEAD. Raises CloneError if not a git checkout.
    """
    root = Path(repo_dir).resolve()
    if not root.is_dir():
        raise CloneError(f"{repo_dir} is not a directory")
    fence = {"GIT_CEILING_DIRECTORIES": str(root.parent)}
    deadline = time.monotonic() + timeout_s
    try:
        top = _run_git(
            ["rev-parse", "--show-toplevel"], cwd=root, deadline=deadline, extra_env=fence
        )
        if Path(top).resolve() != root:
            raise CloneError(f"{repo_dir} is not the top level of a git checkout")
        sha = _run_git(["rev-parse", "HEAD"], cwd=root, deadline=deadline, extra_env=fence)
    except CloneError as e:
        raise CloneError(f"{repo_dir} is not a usable git checkout: {e}") from None
    if not COMMIT_RE.match(sha):
        raise CloneError(f"{repo_dir}: unexpected HEAD {sha!r}")
    return sha


def commit_date_utc(repo_dir: Path, timeout_s: int = 30) -> str:
    """Committer date of HEAD as an ISO 8601 UTC string ("2024-04-26T14:28:22Z"); read-only
    (git log) in a checkout whose top level is repo_dir (head_sha's checks). A shallow clone
    keeps it. Raises CloneError."""
    from datetime import datetime, timezone

    head_sha(repo_dir, timeout_s)
    root = Path(repo_dir).resolve()
    raw = _run_git(["log", "-1", "--format=%cI", "HEAD"], cwd=root,
                   deadline=time.monotonic() + timeout_s,
                   extra_env={"GIT_CEILING_DIRECTORIES": str(root.parent)})  # fmt: skip
    try:
        when = datetime.fromisoformat(raw.strip())
    except ValueError:
        raise CloneError(f"{repo_dir}: unexpected commit date {raw!r}") from None
    return when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_files(repo_dir: Path) -> tuple[FileInfo, ...]:
    """All regular files and symlinks under repo_dir, sorted, skipping .git/. No link follows."""
    root = Path(repo_dir)
    out: list[FileInfo] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        keep: list[str] = []
        for d in dirnames:
            if d == ".git":
                continue
            p = here / d
            if p.is_symlink():  # symlinked dir: list it, never descend
                out.append(FileInfo(path=p.relative_to(root).as_posix(), size=0, is_symlink=True))
            else:
                keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            p = here / name
            st = p.lstat()
            rel = p.relative_to(root).as_posix()
            if stat.S_ISLNK(st.st_mode):
                out.append(FileInfo(path=rel, size=0, is_symlink=True))
            elif stat.S_ISREG(st.st_mode):
                out.append(FileInfo(path=rel, size=st.st_size, is_symlink=False))
    return tuple(sorted(out, key=lambda f: f.path))


NOTEBOOK_MAX_BYTES = 64_000_000  # a notebook is read whole (outputs inflate it) for its view


def read_text(
    repo_dir: Path, rel_path: str, max_bytes: int = 50_000, *, raw: bool = False
) -> tuple[str, bool]:
    """Read up to max_bytes of a repo file as UTF-8 (errors replaced). Returns (text, truncated).
    A .ipynb is read whole and returned as its code view (domain/notebook.code_view: the code
    cells as Python, what every scanner and citation sees), cut at max_bytes; raw=True gives
    the file's own text instead (a notebook that is not valid JSON is returned raw too).

    Raises UnsafePathError if the path (after resolving symlinks) leaves repo_dir.
    """
    if rel_path.endswith(".ipynb") and not raw:
        text, truncated = read_text(repo_dir, rel_path, NOTEBOOK_MAX_BYTES, raw=True)
        from reproducer.domain.notebook import code_view

        view = None if truncated else code_view(text)
        if view is not None:
            data = view.encode("utf-8")
            return data[:max_bytes].decode("utf-8", errors="ignore"), len(data) > max_bytes
        return text[:max_bytes], truncated or len(text) > max_bytes
    root = Path(repo_dir).resolve(strict=True)
    rel = Path(rel_path)
    if rel.is_absolute():
        raise UnsafePathError(f"absolute path not allowed: {rel_path!r}")
    target = (root / rel).resolve(strict=False)
    if target != root and root not in target.parents:
        raise UnsafePathError(f"path {rel_path!r} resolves outside the repository")
    if ".git" in target.relative_to(root).parts:
        raise UnsafePathError(f"path {rel_path!r} is inside .git/")
    if not target.is_file():
        raise FileNotFoundError(f"not a regular file in repo: {rel_path!r}")
    with open(target, "rb") as f:
        raw = f.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    return raw[:max_bytes].decode("utf-8", errors="replace"), truncated
