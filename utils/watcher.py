from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


class _Handler(FileSystemEventHandler):
    def __init__(
        self,
        *,
        on_created_or_modified: Callable[[Path], None],
        on_deleted: Callable[[Path], None],
        debounce_s: float = 1.0,
    ):
        self.on_created_or_modified = on_created_or_modified
        self.on_deleted = on_deleted
        self.debounce_s = debounce_s
        self._last: dict[str, float] = {}

    def _debounced(self, path: Path, fn: Callable[[Path], None]) -> None:
        now = time.time()
        key = str(path)
        last = self._last.get(key, 0.0)
        if now - last < self.debounce_s:
            return
        self._last[key] = now

        def delayed():
            time.sleep(self.debounce_s)
            fn(path)

        threading.Thread(target=delayed, daemon=True).start()

    def on_created(self, event):  # type: ignore[override]
        if event.is_directory:
            return
        self._debounced(Path(event.src_path), self.on_created_or_modified)

    def on_modified(self, event):  # type: ignore[override]
        if event.is_directory:
            return
        self._debounced(Path(event.src_path), self.on_created_or_modified)

    def on_deleted(self, event):  # type: ignore[override]
        if event.is_directory:
            return
        self._debounced(Path(event.src_path), self.on_deleted)


class FolderWatcher:
    def __init__(
        self,
        data_dir: str | Path,
        *,
        on_created_or_modified: Callable[[Path], None],
        on_deleted: Callable[[Path], None],
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._observer: Optional[Observer] = None
        self._handler = _Handler(
            on_created_or_modified=on_created_or_modified,
            on_deleted=on_deleted,
        )

    def start(self) -> None:
        if self._observer is not None:
            return
        obs = Observer()
        obs.schedule(self._handler, str(self.data_dir), recursive=False)
        obs.daemon = True
        obs.start()
        self._observer = obs

    def stop(self) -> None:
        if self._observer is None:
            return
        self._observer.stop()
        self._observer.join(timeout=5)
        self._observer = None

