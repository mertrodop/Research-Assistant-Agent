"""Repo inventory models (pure: no IO)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class FileInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str  # posix, relative to repo root
    size: int  # bytes; 0 for symlinks (never followed)
    is_symlink: bool


class RepoInventory(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    files: tuple[FileInfo, ...]
    readme: str | None
    requirement_files: tuple[str, ...]
    docker_files: tuple[str, ...]
    config_files: tuple[str, ...]
    notebooks: tuple[str, ...]
    python_files: tuple[str, ...]
    has_submodules: bool
    # a repeat store (reproduce --repeat): the store it repeats and its 1-based index; left
    # out of the evidence content when None (inventory_to_evidence), so other ids never change
    repeat_of: str | None = None
    repeat_index: int | None = None
