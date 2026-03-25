from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileState:
    path: str
    sha256: str


class FileRegistry:
    """
    Simple JSON-backed registry to detect new/modified/deleted files in data/.
    Used by both Simple RAG and GraphRAG for incremental updates.
    """

    def __init__(self, registry_path: str | Path):
        self.registry_path = Path(registry_path)
        self._map: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.registry_path.exists():
            try:
                self._map = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except Exception:
                self._map = {}

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(self._map, indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def hash_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
        path = Path(path)
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                b = f.read(chunk_size)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    def diff(self, current_files: list[Path]) -> tuple[list[Path], list[str], list[Path]]:
        """
        Returns (new_files, deleted_paths, modified_files).

        Keys are full paths as strings to avoid filename collisions.
        """
        current = {str(p): p for p in current_files}

        new_files: list[Path] = []
        modified_files: list[Path] = []
        for spath, p in current.items():
            new_hash = self.hash_file(p)
            old_hash = self._map.get(spath)
            if old_hash is None:
                new_files.append(p)
            elif old_hash != new_hash:
                modified_files.append(p)

        deleted = [spath for spath in list(self._map.keys()) if spath not in current]
        return new_files, deleted, modified_files

    def upsert(self, path: str | Path) -> None:
        path = Path(path)
        self._map[str(path)] = self.hash_file(path)

    def remove(self, path_str: str) -> None:
        self._map.pop(path_str, None)

