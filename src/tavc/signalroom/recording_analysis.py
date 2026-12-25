"""Persistent background analysis for explicitly uploaded meeting recordings."""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import Future, wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from queue import Queue
from time import monotonic
from typing import Callable, Iterable, Iterator, Mapping

from tavc.signalroom.sessions import SignalRoomSessionManager, SignalRoomSettings
from tavc.utils.filesystem import replace_with_retry
from tavc.utils.opencv import prepare_opencv


LOGGER = logging.getLogger(__name__)
JOB_FILENAME = "recording_analysis.json"
PREVIEW_FILENAME = "recording_analysis_preview.jpg"
PREVIEW_GLOB = "recording_analysis_preview_*.jpg"
ACTIVE_STATUSES = frozenset({"queued", "running"})
TERMINAL_STATUSES = frozenset({"completed", "failed", "interrupted"})
FrameIterator = Callable[
    [Path, float, float, Mapping[str, object]],
    Iterable["RecordingFrame"],
]


@dataclass(frozen=True)
class RecordingFrame:
    """One sampled recording frame ready for the frozen Attentrix pipeline."""

    captured_at: float
    image_bytes: bytes


class _AnalysisInterrupted(RuntimeError):
    """Internal control flow for a local application shutdown."""


def recording_sample_times(
    duration_seconds: float,
    interval_seconds: float,
) -> tuple[float, ...]:
    """Return the stable sample schedule used for uploaded recordings."""

    duration = max(float(duration_seconds), 0.0)
    interval = max(float(interval_seconds), 0.75)
    first = min(0.15, duration / 2.0)
    values: list[float] = []
    current = first
    while current < duration:
        values.append(min(current, max(duration - 0.05, 0.0)))
        current += interval
    if not values:
        values.append(0.0)
    return tuple(round(value, 3) for value in values)


def iter_recording_frames(
    recording_path: Path,
    duration_seconds: float,
    interval_seconds: float,
    analysis_crop: Mapping[str, object],
) -> Iterable[RecordingFrame]:
    """Decode sampled frames with OpenCV inside the local worker process."""

    try:
        import cv2
    except ModuleNotFoundError as exc:  # pragma: no cover - release dependency
        raise RuntimeError("OpenCV is required for recording analysis.") from exc

    prepare_opencv(cv2)
    capture = cv2.VideoCapture(str(recording_path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise ValueError("The selected recording could not be opened.")
    try:
        for captured_at in recording_sample_times(
            duration_seconds,
            interval_seconds,
        ):
            capture.set(cv2.CAP_PROP_POS_MSEC, captured_at * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(
                    f"The selected recording could not be decoded at {captured_at:.3f}s."
                )
            yield RecordingFrame(
                captured_at=captured_at,
                image_bytes=_prepare_frame(
                    cv2,
                    frame,
                    analysis_crop,
                    max_width=1440,
                    jpeg_quality=82,
                ),
            )
    finally:
        capture.release()


def _prepare_frame(
    cv2,
    frame,
    crop: Mapping[str, object],
    *,
    max_width: int,
    jpeg_quality: int,
) -> bytes:
    height, width = frame.shape[:2]
    values = {
        "x": float(crop.get("x", 0.0)),
        "y": float(crop.get("y", 0.0)),
        "width": float(crop.get("width", 1.0)),
        "height": float(crop.get("height", 1.0)),
    }
    if not all(isfinite(value) for value in values.values()):
        raise ValueError("The saved recording crop is invalid.")
    left = min(max(int(round(values["x"] * width)), 0), max(width - 1, 0))
    top = min(max(int(round(values["y"] * height)), 0), max(height - 1, 0))
    right = min(
        max(int(round((values["x"] + values["width"]) * width)), left + 1),
        width,
    )
    bottom = min(
        max(int(round((values["y"] + values["height"]) * height)), top + 1),
        height,
    )
    cropped = frame[top:bottom, left:right]
    if cropped.size == 0:
        raise ValueError("The saved recording crop does not contain video pixels.")
    if cropped.shape[1] > max_width:
        scale = max_width / float(cropped.shape[1])
        cropped = cv2.resize(
            cropped,
            (
                max(1, int(round(cropped.shape[1] * scale))),
                max(1, int(round(cropped.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    encoded, buffer = cv2.imencode(
        ".jpg",
        cropped,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not encoded:
        raise ValueError("Attentrix could not prepare a recording frame.")
    return bytes(buffer)


class RecordingAnalysisService:
    """Run one local recording-analysis queue independently of the browser tab."""

    def __init__(
        self,
        manager: SignalRoomSessionManager,
        *,
        frame_iterator: FrameIterator = iter_recording_frames,
        on_finish: Callable[[str], object] | None = None,
        shutdown_wait_seconds: float = 2.0,
        stall_warning_seconds: float = 30.0,
    ) -> None:
        self.manager = manager
        self.frame_iterator = frame_iterator
        self.on_finish = on_finish
        self._work_queue: Queue[tuple[str, Future[None]] | None] = Queue()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="signalroom-recording",
            daemon=True,
        )
        self._futures: dict[str, Future[None]] = {}
        self._lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self._live_sessions: frozenset[str] = frozenset()
        self._stop_event = threading.Event()
        self._closed = False
        self._shutdown_wait_seconds = max(
            float(shutdown_wait_seconds),
            0.0,
        )
        self._stall_warning_seconds = max(float(stall_warning_seconds), 0.0)
        self._worker_thread.start()

    def start(self, session_id: str) -> dict[str, object]:
        """Queue an uploaded recording and return immediately."""

        with self._lock:
            if self._closed:
                raise RuntimeError("Recording analysis is shutting down.")
            state = self.manager.read_session(session_id)
            settings = SignalRoomSettings.from_mapping(
                _mapping(state.get("settings"))
            )
            if settings.source != "uploaded_recording":
                raise ValueError(
                    "Background analysis requires an uploaded recording session."
                )
            self.manager.recording_path(session_id)
            existing = self._read_status(session_id, required=False)
            if existing:
                if str(existing.get("status", "")) in ACTIVE_STATUSES:
                    return self._public_status(existing)
                if str(existing.get("status", "")) == "completed":
                    return self._public_status(existing)
                raise ValueError(
                    "This recording analysis already stopped. Choose the recording "
                    "again to start a fresh local session."
                )
            if self._live_sessions:
                raise ValueError(
                    "A live session is running. End it before analyzing a saved "
                    "recording."
                )
            recording = _mapping(state.get("recording"))
            duration = float(recording.get("duration_seconds", 0.0) or 0.0)
            total_frames = len(
                recording_sample_times(
                    duration,
                    settings.capture_interval_seconds,
                )
            )
            now = _utc_now()
            status = {
                "schema_version": "signalroom_recording_analysis_v1",
                "session_id": session_id,
                "status": "queued",
                "phase": "Queued for local analysis",
                "message": (
                    "Attentrix will keep working while this tab is minimized "
                    "or you return home."
                ),
                "processed_frames": 0,
                "total_frames": total_frames,
                "progress_percent": 0,
                "captured_at": 0.0,
                "duration_seconds": round(duration, 3),
                "created_at": now,
                "started_at": "",
                "updated_at": now,
                "completed_at": "",
                "preview_revision": 0,
            }
            self._write_status(session_id, status)
            future: Future[None] = Future()
            self._futures[session_id] = future
            future.add_done_callback(
                lambda completed: self._forget_future(session_id, completed)
            )
            self._work_queue.put((session_id, future))
            return self._public_status(status)

    def has_active_job(self) -> bool:
        """Return whether recording work currently owns the local model."""

        with self._lock:
            return any(not future.done() for future in self._futures.values())

    def claim_live_session(self, session_id: str) -> bool:
        """Reserve the local model for a live session.

        Returns whether this call created the reservation.
        """

        normalized_session_id = str(session_id)
        with self._lock:
            if normalized_session_id in self._live_sessions:
                return False
            if any(not future.done() for future in self._futures.values()):
                raise ValueError(
                    "A recording is being analyzed. Wait for it to finish before "
                    "starting a live session."
                )
            self._live_sessions = self._live_sessions | {normalized_session_id}
            return True

    def release_live_session(self, session_id: str) -> None:
        """Release a live-session reservation after finishing or failed setup."""

        normalized_session_id = str(session_id)
        with self._lock:
            self._live_sessions = self._live_sessions - {normalized_session_id}

    @contextmanager
    def inference_lease(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> Iterator[None]:
        """Serialize native model work across recording and live API calls."""

        if timeout_seconds is None:
            acquired = self._inference_lock.acquire()
        else:
            acquired = self._inference_lock.acquire(
                timeout=max(float(timeout_seconds), 0.0)
            )
        if not acquired:
            raise TimeoutError(
                "The local model is still finishing the previous video frame. "
                "Keep ATTENTRIX open and try again in a moment."
            )
        try:
            yield
        finally:
            self._inference_lock.release()

    def status(self, session_id: str) -> dict[str, object]:
        """Read a reconnectable, UI-safe job status."""

        with self._lock:
            status = self._read_status(session_id, required=True)
            current = str(status.get("status", ""))
            future = self._futures.get(session_id)
            if current in ACTIVE_STATUSES and future is None:
                status = {
                    **status,
                    "status": "interrupted",
                    "phase": "Analysis stopped",
                    "message": (
                        "Attentrix closed before this recording finished. "
                        "Choose the recording again to restart the analysis."
                    ),
                    "updated_at": _utc_now(),
                    "completed_at": _utc_now(),
                }
                self._write_status(session_id, status)
            public = self._public_status(status)
            if (
                current in ACTIVE_STATUSES
                and future is not None
                and _seconds_since(status.get("updated_at"))
                >= self._stall_warning_seconds
            ):
                return {
                    **public,
                    "progress_delayed": True,
                    "message": (
                        "ATTENTRIX is still working, but this step is taking "
                        "longer than expected. Windows may slow local analysis "
                        "on battery power; keep the app open while it continues."
                    ),
                }
            return {**public, "progress_delayed": False}

    def preview_path(self, session_id: str) -> Path:
        """Return the latest safe preview frame for a running or finished job."""

        self.manager.read_session(session_id)
        status = self._read_status(session_id, required=True)
        revision = max(int(status.get("preview_revision", 0) or 0), 0)
        path = self._revisioned_preview_path(session_id, revision)
        legacy_path = self._session_dir(session_id) / PREVIEW_FILENAME
        if not path.is_file() and legacy_path.is_file():
            return legacy_path
        if not path.is_file():
            raise FileNotFoundError("The first recording preview is not ready.")
        return path

    def shutdown(self) -> None:
        """Stop accepting work and let any in-flight frame settle."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            for session_id in tuple(self._futures):
                try:
                    current = self._read_status(session_id, required=True)
                    if str(current.get("status", "")) not in ACTIVE_STATUSES:
                        continue
                    self._write_status(
                        session_id,
                        {
                            **current,
                            "status": "interrupted",
                            "phase": "Analysis stopped",
                            "message": (
                                "Attentrix closed before this recording finished. "
                                "Choose the recording again to restart the analysis."
                            ),
                            "updated_at": _utc_now(),
                            "completed_at": _utc_now(),
                        },
                    )
                except Exception:
                    LOGGER.warning(
                        "Could not persist interrupted recording analysis for %s.",
                        session_id,
                        exc_info=True,
                    )
            active_futures = tuple(self._futures.values())
            for future in active_futures:
                future.cancel()
            self._work_queue.put(None)
        if active_futures and self._shutdown_wait_seconds > 0:
            wait(
                active_futures,
                timeout=self._shutdown_wait_seconds,
            )

    def _run(self, session_id: str) -> None:
        try:
            if self._stop_event.is_set():
                raise _AnalysisInterrupted
            state = self.manager.read_session(session_id)
            settings = SignalRoomSettings.from_mapping(
                _mapping(state.get("settings"))
            )
            recording = _mapping(state.get("recording"))
            duration = float(recording.get("duration_seconds", 0.0) or 0.0)
            crop = _mapping(recording.get("analysis_crop"))
            current = self._read_status(session_id, required=True)
            self._update_status(
                session_id,
                {
                    **current,
                    "status": "running",
                    "phase": "Preparing the local model",
                    "message": (
                        "Analysis runs inside Attentrix. You may minimize this "
                        "tab or return home."
                    ),
                    "started_at": _utc_now(),
                    "updated_at": _utc_now(),
                    "progress_percent": 2,
                },
            )
            with self.inference_lease():
                self.manager.prepare_session(session_id)
            if self._stop_event.is_set():
                raise _AnalysisInterrupted
            analysis_started = monotonic()
            recording_path, _ = self.manager.recording_path(session_id)
            processed = 0
            for frame in self.frame_iterator(
                recording_path,
                duration,
                settings.capture_interval_seconds,
                crop,
            ):
                if self._stop_event.is_set():
                    raise _AnalysisInterrupted
                with self.inference_lease():
                    self.manager.analyze_frame(
                        session_id,
                        frame.image_bytes,
                        frame.captured_at,
                        1,
                    )
                if self._stop_event.is_set():
                    raise _AnalysisInterrupted
                processed += 1
                preview_path = self._write_preview(
                    session_id,
                    frame.image_bytes,
                    processed,
                )
                current = self._read_status(session_id, required=True)
                total = max(
                    int(current.get("total_frames", 0) or 0),
                    processed,
                    1,
                )
                elapsed = max(monotonic() - analysis_started, 0.01)
                remaining = max((elapsed / processed) * (total - processed), 0.0)
                self._update_status(
                    session_id,
                    {
                        **current,
                        "status": "running",
                        "phase": "Reading visible cues",
                        "message": (
                            f"{processed} of {total} moments analyzed"
                            f" | about {_format_duration(remaining)} remaining"
                        ),
                        "processed_frames": processed,
                        "total_frames": total,
                        "progress_percent": round(
                            min(95.0, 5.0 + 90.0 * processed / total),
                            1,
                        ),
                        "captured_at": round(float(frame.captured_at), 3),
                        "preview_revision": processed,
                        "updated_at": _utc_now(),
                    },
                )
                self._remove_stale_previews(
                    session_id,
                    keep=preview_path,
                )
            if processed == 0:
                raise ValueError("The recording did not contain a readable video frame.")
            current = self._read_status(session_id, required=True)
            self._update_status(
                session_id,
                {
                    **current,
                    "phase": "Preparing the report",
                    "message": "Building the synchronized replay and room summary.",
                    "progress_percent": 98,
                    "updated_at": _utc_now(),
                },
            )
            with self.inference_lease():
                self.manager.finish_session(session_id)
            if self.on_finish is not None:
                try:
                    self.on_finish(session_id)
                except Exception:
                    LOGGER.warning(
                        "Recording analysis completed but transport cleanup failed "
                        "for session %s.",
                        session_id,
                        exc_info=True,
                    )
            completed = self._read_status(session_id, required=True)
            self._update_status(
                session_id,
                {
                    **completed,
                    "status": "completed",
                    "phase": "Analysis complete",
                    "message": "The report and synchronized replay are ready.",
                    "processed_frames": processed,
                    "total_frames": processed,
                    "progress_percent": 100,
                    "captured_at": round(duration, 3),
                    "updated_at": _utc_now(),
                    "completed_at": _utc_now(),
                    "report_url": f"/api/sessions/{session_id}/report",
                    "review_url": f"/api/sessions/{session_id}/review",
                },
            )
        except _AnalysisInterrupted:
            try:
                current = self._read_status(session_id, required=True)
                if str(current.get("status", "")) in ACTIVE_STATUSES:
                    self._update_status(
                        session_id,
                        {
                            **current,
                            "status": "interrupted",
                            "phase": "Analysis stopped",
                            "message": (
                                "Attentrix closed before this recording finished. "
                                "Choose the recording again to restart the analysis."
                            ),
                            "updated_at": _utc_now(),
                            "completed_at": _utc_now(),
                        },
                    )
            except Exception:
                LOGGER.warning(
                    "Could not persist interrupted recording analysis for %s.",
                    session_id,
                    exc_info=True,
                )
        except Exception:
            LOGGER.exception(
                "Background recording analysis failed for session %s.",
                session_id,
            )
            try:
                current = self._read_status(session_id, required=True)
                self._update_status(
                    session_id,
                    {
                        **current,
                        "status": "failed",
                        "phase": "Analysis could not finish",
                        "message": (
                            "Attentrix could not analyze this recording. Confirm "
                            "it is a playable MP4 or WebM file and try again."
                        ),
                        "updated_at": _utc_now(),
                        "completed_at": _utc_now(),
                    },
                )
            except Exception:
                LOGGER.exception(
                    "Could not persist recording-analysis failure for session %s.",
                    session_id,
                )

    def _worker_loop(self) -> None:
        """Execute queued jobs on one daemon thread so app exit cannot hang."""

        while True:
            item = self._work_queue.get()
            try:
                if item is None:
                    return
                session_id, future = item
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    self._run(session_id)
                except BaseException as exc:
                    future.set_exception(exc)
                    LOGGER.exception(
                        "Unexpected recording worker failure for session %s.",
                        session_id,
                    )
                else:
                    future.set_result(None)
            finally:
                self._work_queue.task_done()

    def _status_path(self, session_id: str) -> Path:
        self.manager.read_session(session_id)
        return self._session_dir(session_id) / JOB_FILENAME

    def _forget_future(
        self,
        session_id: str,
        completed: Future[None],
    ) -> None:
        with self._lock:
            if self._futures.get(session_id) is completed:
                self._futures.pop(session_id, None)

    def _session_dir(self, session_id: str) -> Path:
        return (self.manager.root / session_id).resolve()

    def _read_status(
        self,
        session_id: str,
        *,
        required: bool,
    ) -> dict[str, object]:
        path = self._status_path(session_id)
        if not path.is_file():
            if required:
                raise FileNotFoundError(
                    "This session does not have a recording-analysis job."
                )
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Recording-analysis status is invalid.")
        return payload

    def _update_status(
        self,
        session_id: str,
        status: Mapping[str, object],
    ) -> None:
        with self._lock:
            self._write_status(session_id, status)

    def _write_status(
        self,
        session_id: str,
        status: Mapping[str, object],
    ) -> None:
        path = self._status_path(session_id)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(dict(status), indent=2),
            encoding="utf-8",
        )
        replace_with_retry(temporary, path)

    def _write_preview(
        self,
        session_id: str,
        image_bytes: bytes,
        revision: int,
    ) -> Path:
        path = self._revisioned_preview_path(session_id, revision)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(image_bytes)
        replace_with_retry(temporary, path)
        return path

    def _revisioned_preview_path(
        self,
        session_id: str,
        revision: int,
    ) -> Path:
        return (
            self._session_dir(session_id)
            / f"recording_analysis_preview_{max(int(revision), 0):06d}.jpg"
        )

    def _remove_stale_previews(self, session_id: str, *, keep: Path) -> None:
        session_dir = self._session_dir(session_id)
        candidates = [
            *session_dir.glob(PREVIEW_GLOB),
            session_dir / PREVIEW_FILENAME,
        ]
        for candidate in candidates:
            if candidate == keep:
                continue
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                # Windows may still be serving the prior preview. A later frame
                # retries cleanup without delaying or failing model inference.
                continue

    @staticmethod
    def _public_status(status: Mapping[str, object]) -> dict[str, object]:
        allowed = {
            "schema_version",
            "session_id",
            "status",
            "phase",
            "message",
            "processed_frames",
            "total_frames",
            "progress_percent",
            "captured_at",
            "duration_seconds",
            "created_at",
            "started_at",
            "updated_at",
            "completed_at",
            "preview_revision",
            "report_url",
            "review_url",
        }
        return {
            key: value
            for key, value in status.items()
            if key in allowed
        }


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("Recording-analysis metadata is missing.")
    return value


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _format_duration(seconds: float) -> str:
    safe = max(int(round(float(seconds))), 0)
    return f"{safe // 60:02d}:{safe % 60:02d}"


def _seconds_since(value: object) -> float:
    try:
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        elapsed = (datetime.now(UTC) - parsed.astimezone(UTC)).total_seconds()
        return max(elapsed, 0.0)
    except (TypeError, ValueError):
        return 0.0
