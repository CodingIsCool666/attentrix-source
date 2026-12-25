"""FastAPI entry point for the standalone ATTENTRIX product."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Mapping

from tavc.compression.person_state import signalroom_sample_from_mapping
from tavc.signalroom.runtime_assets import runtime_asset_status
from tavc.signalroom.policies import resolve_signalroom_policy
from tavc.signalroom.recording_analysis import RecordingAnalysisService
from tavc.signalroom.product import (
    ATTENTRIX_PRODUCT_NAME,
    ATTENTRIX_PRODUCT_VERSION,
    ATTENTRIX_PRODUCTION_COMPUTE_PROFILE,
    ATTENTRIX_PRODUCTION_POLICY_ID,
    COMPUTE_PROFILE_ENV,
    LEGACY_COMPUTE_PROFILE_ENV,
    LEGACY_POLICY_ENV,
    POLICY_ENV,
    PRODUCTION_MODE,
    PRODUCT_MODE_ENV,
    product_features,
    public_runtime_status,
    resolve_product_mode,
)
from tavc.signalroom.semantic_transport import LiveSemanticTransport, format_sse_message
from tavc.signalroom.sessions import (
    SIGNALROOM_CALIBRATOR_RUNTIME,
    SIGNALROOM_MODEL_VERSION,
    SignalRoomSessionManager,
    active_signalroom_compute_profile,
)

try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError('Install app dependencies with `python -m pip install -e ".[app]"`.') from exc


def create_app(
    manager: SignalRoomSessionManager | None = None,
    max_frame_bytes: int = 8 * 1024 * 1024,
    max_recording_bytes: int = 512 * 1024 * 1024,
    semantic_transport: LiveSemanticTransport | None = None,
    product_mode: str | None = None,
    recording_analysis_service: RecordingAnalysisService | None = None,
) -> FastAPI:
    """Create an offline-first ATTENTRIX application."""

    selected_mode = resolve_product_mode(product_mode)
    if selected_mode == PRODUCTION_MODE:
        os.environ[POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
        os.environ[COMPUTE_PROFILE_ENV] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
        os.environ[LEGACY_POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
        os.environ[
            LEGACY_COMPUTE_PROFILE_ENV
        ] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
    features = product_features(selected_mode)
    app = FastAPI(
        title=ATTENTRIX_PRODUCT_NAME,
        version=ATTENTRIX_PRODUCT_VERSION,
        docs_url=None,
        redoc_url=None,
    )
    if selected_mode == PRODUCTION_MODE:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
        )
    if manager is None:
        policy_id, live_policy = resolve_signalroom_policy(
            ATTENTRIX_PRODUCTION_POLICY_ID
            if selected_mode == PRODUCTION_MODE
            else os.environ.get(POLICY_ENV, os.environ.get(LEGACY_POLICY_ENV))
        )
        manager = SignalRoomSessionManager(
            live_policy=live_policy,
            live_policy_id=policy_id,
        )
    elif (
        selected_mode == PRODUCTION_MODE
        and manager.live_policy_id != ATTENTRIX_PRODUCTION_POLICY_ID
    ):
        raise ValueError(
            "Production mode requires the frozen "
            f"{ATTENTRIX_PRODUCTION_POLICY_ID} policy."
        )
    app.state.manager = manager
    app.state.semantic_transport = semantic_transport or LiveSemanticTransport(app.state.manager.root)
    app.state.recording_analysis = (
        recording_analysis_service
        or RecordingAnalysisService(
            app.state.manager,
            on_finish=app.state.semantic_transport.finish_session,
        )
    )
    app.router.add_event_handler("shutdown", app.state.recording_analysis.shutdown)
    app.state.max_frame_bytes = max(int(max_frame_bytes), 1024) if max_frame_bytes >= 1024 else int(max_frame_bytes)
    app.state.max_recording_bytes = max(int(max_recording_bytes), 1)
    app.state.product_mode = selected_mode
    app.state.features = features
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="attentrix-static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(self), geolocation=(), display-capture=(self)"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "script-src 'self'; style-src 'self'; connect-src 'self'"
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (static_dir / "index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        runtime = runtime_asset_status()
        visible_runtime = (
            public_runtime_status(runtime)
            if app.state.product_mode == PRODUCTION_MODE
            else runtime
        )
        return {
            "status": "ok" if runtime["ready"] else "setup_required",
            "product": ATTENTRIX_PRODUCT_NAME,
            "product_version": ATTENTRIX_PRODUCT_VERSION,
            "product_mode": app.state.product_mode,
            "features": app.state.features,
            "limits": {
                "recording_upload_bytes": app.state.max_recording_bytes,
            },
            "model_version": SIGNALROOM_MODEL_VERSION,
            "compute_profile": active_signalroom_compute_profile(),
            "calibrator_runtime": SIGNALROOM_CALIBRATOR_RUNTIME,
            "policy_id": app.state.manager.live_policy_id,
            "runtime": visible_runtime,
            "semantic_transport": app.state.semantic_transport.public_config(),
        }

    @app.post("/api/sessions")
    def create_session(payload: Mapping[str, object] | None = None):
        try:
            safe_payload = dict(payload or {})
            source = str(safe_payload.get("source", "zoom_window")).strip().lower()
            explicit_recording_analysis = bool(
                app.state.features["recording_analysis"]
                and source == "uploaded_recording"
            )
            if (
                not app.state.features["review_recording"]
                and not explicit_recording_analysis
            ):
                safe_payload["store_video"] = False
            created = app.state.manager.create_session(safe_payload)
            settings = created["settings"]
            transport = app.state.semantic_transport.register_session(
                str(created["session_id"]),
                model_version=SIGNALROOM_MODEL_VERSION,
                expected_participants=int(settings["expected_participants"]),
                nominal_sample_interval_s=float(settings["capture_interval_seconds"]),
            )
            return {**created, "semantic_transport": transport}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}")
    def read_session(session_id: str):
        try:
            return app.state.manager.read_session(session_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/prepare")
    def prepare_session(session_id: str):
        claimed_live_session = False
        try:
            state = app.state.manager.read_session(session_id)
            source = str(
                dict(state.get("settings", {})).get("source", "")
            ).strip().lower()
            if source == "uploaded_recording":
                raise ValueError(
                    "Uploaded recordings are prepared by the local background worker."
                )
            if app.state.recording_analysis.has_active_job():
                raise ValueError(
                    "A recording is being analyzed. Wait for it to finish before "
                    "starting a live session."
                )
            claimed_live_session = app.state.recording_analysis.claim_live_session(
                session_id
            )
            with app.state.recording_analysis.inference_lease():
                return app.state.manager.prepare_session(session_id)
        except Exception as exc:
            if claimed_live_session:
                app.state.recording_analysis.release_live_session(session_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/frame")
    async def analyze_frame(
        session_id: str,
        file: UploadFile = File(...),
        captured_at: float = Form(...),
        page_index: int = Form(1),
    ):
        try:
            state = app.state.manager.read_session(session_id)
            source = str(
                dict(state.get("settings", {})).get("source", "")
            ).strip().lower()
            if source == "uploaded_recording":
                raise ValueError(
                    "Uploaded recordings are analyzed by the local background worker."
                )
            if app.state.recording_analysis.has_active_job():
                raise ValueError(
                    "A recording is being analyzed. Wait for it to finish before "
                    "sending live frames."
                )
            if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise ValueError("Frames must use JPEG, PNG, or WebP.")
            data = await _read_upload_limited(file, app.state.max_frame_bytes)
            claimed_live_session = app.state.recording_analysis.claim_live_session(
                session_id
            )
            with app.state.recording_analysis.inference_lease():
                try:
                    sample = app.state.manager.analyze_frame(
                        session_id,
                        data,
                        captured_at,
                        page_index,
                    )
                except Exception:
                    if claimed_live_session:
                        app.state.recording_analysis.release_live_session(session_id)
                    raise
            try:
                stable_sample = signalroom_sample_from_mapping(sample, model_version=SIGNALROOM_MODEL_VERSION)
                app.state.semantic_transport.publish_sample(stable_sample)
                sample = {
                    **sample,
                    "diagnostics": {
                        **dict(sample.get("diagnostics", {})),
                        "semantic_transport_status": "published",
                    },
                }
            except Exception as transport_error:
                app.state.semantic_transport.record_publish_error(session_id, transport_error)
                sample = {
                    **sample,
                    "diagnostics": {
                        **dict(sample.get("diagnostics", {})),
                        "semantic_transport_status": "error",
                    },
                }
            return sample
        except FrameTooLargeError as exc:
            return JSONResponse(status_code=413, content={"detail": str(exc)})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/recording")
    async def save_recording(
        session_id: str,
        file: UploadFile = File(...),
        duration_seconds: float = Form(...),
        timeline_offset_seconds: float = Form(0.0),
        crop_x: float = Form(0.0),
        crop_y: float = Form(0.0),
        crop_width: float = Form(1.0),
        crop_height: float = Form(1.0),
        audio_captured: bool = Form(False),
        shared_audio_captured: bool = Form(False),
        microphone_captured: bool = Form(False),
    ):
        final_path: Path | None = None
        upload_claimed = False
        try:
            state = app.state.manager.read_session(session_id)
            source = str(
                dict(state.get("settings", {})).get("source", "")
            ).strip().lower()
            explicit_recording_analysis = bool(
                app.state.features["recording_analysis"]
                and source == "uploaded_recording"
            )
            if (
                not app.state.features["review_recording"]
                and not explicit_recording_analysis
            ):
                raise HTTPException(
                    status_code=404,
                    detail="Review recording is not available in this release.",
                )
            temporary_path, final_path, content_type = (
                app.state.manager.claim_recording_upload(
                    session_id,
                    file.content_type or "",
                )
            )
            upload_claimed = True
            size = await _save_recording_upload_limited(
                file,
                temporary_path,
                final_path,
                content_type,
                app.state.max_recording_bytes,
            )
            try:
                return app.state.manager.register_recording(
                    session_id,
                    content_type,
                    size,
                    duration_seconds,
                    timeline_offset_seconds,
                    {
                        "x": crop_x,
                        "y": crop_y,
                        "width": crop_width,
                        "height": crop_height,
                    },
                    audio_captured,
                    shared_audio_captured,
                    microphone_captured,
                )
            except Exception:
                final_path.unlink(missing_ok=True)
                (final_path.parent / "recording_metadata.json").unlink(missing_ok=True)
                raise
        except HTTPException:
            raise
        except RecordingTooLargeError as exc:
            return JSONResponse(status_code=413, content={"detail": str(exc)})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if upload_claimed:
                app.state.manager.release_recording_upload(session_id)

    @app.get("/api/sessions/{session_id}/review")
    def review_session(session_id: str):
        if not app.state.features["session_replay"]:
            raise HTTPException(
                status_code=404,
                detail="Session replay is not available in this release.",
            )
        try:
            return app.state.manager.review_payload(session_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/recording")
    def replay_recording(session_id: str):
        if not app.state.features["session_replay"]:
            raise HTTPException(
                status_code=404,
                detail="Session replay is not available in this release.",
            )
        try:
            path, media_type = app.state.manager.recording_path(session_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path,
            media_type=media_type,
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": f'inline; filename="{path.name}"',
            },
        )

    @app.post("/api/sessions/{session_id}/recording-analysis/start")
    def start_recording_analysis(session_id: str):
        if not app.state.features["recording_analysis"]:
            raise HTTPException(
                status_code=404,
                detail="Recording analysis is not available in this release.",
            )
        try:
            status = app.state.recording_analysis.start(session_id)
            return JSONResponse(status_code=202, content=status)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/recording-analysis")
    def recording_analysis_status(session_id: str):
        if not app.state.features["recording_analysis"]:
            raise HTTPException(
                status_code=404,
                detail="Recording analysis is not available in this release.",
            )
        try:
            return app.state.recording_analysis.status(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/recording-analysis/preview")
    def recording_analysis_preview(session_id: str):
        if not app.state.features["recording_analysis"]:
            raise HTTPException(
                status_code=404,
                detail="Recording analysis is not available in this release.",
            )
        try:
            path = app.state.recording_analysis.preview_path(session_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/sessions/{session_id}/report")
    def read_finished_report(session_id: str):
        try:
            return app.state.manager.finished_report(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/finish")
    def finish_session(session_id: str):
        try:
            state = app.state.manager.read_session(session_id)
            source = str(
                dict(state.get("settings", {})).get("source", "")
            ).strip().lower()
            if source == "uploaded_recording":
                raise ValueError(
                    "Uploaded recordings are finalized by the local "
                    "background worker."
                )
            if app.state.recording_analysis.has_active_job():
                raise ValueError(
                    "A recording is being analyzed. Wait for it to finish before "
                    "finalizing another session."
                )
            with app.state.recording_analysis.inference_lease(
                timeout_seconds=15.0
            ):
                report = app.state.manager.finish_session(session_id)
            transport = app.state.semantic_transport.finish_session(session_id)
            return {**report, "semantic_transport": transport}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            app.state.recording_analysis.release_live_session(session_id)

    @app.get("/api/sessions/{session_id}/semantic/snapshot")
    def semantic_snapshot(session_id: str):
        try:
            return app.state.semantic_transport.snapshot(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/semantic/metrics")
    def semantic_metrics(session_id: str):
        try:
            return app.state.semantic_transport.summary(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/semantic/ack")
    def semantic_ack(session_id: str, payload: Mapping[str, object]):
        try:
            app.state.semantic_transport.record_ack(
                session_id,
                int(payload.get("stream_id", -1)),
                latency_ms=float(payload.get("latency_ms", -1.0)),
            )
            return {"status": "accepted"}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/semantic/stream")
    async def semantic_stream(
        session_id: str,
        request: Request,
        after: int | None = None,
    ):
        try:
            header_value = request.headers.get("last-event-id")
            cursor = int(header_value) if header_value not in {None, ""} else after
            bootstrap = app.state.semantic_transport.bootstrap(
                session_id,
                after_stream_id=cursor,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def event_stream():
            current = -1 if cursor is None else int(cursor)
            for envelope in bootstrap:
                current = max(current, int(envelope["stream_id"]))
                message = format_sse_message(envelope)
                app.state.semantic_transport.record_delivery(
                    session_id,
                    [envelope],
                    byte_count=len(message.encode("utf-8")),
                )
                yield message
            while not await request.is_disconnected():
                events = app.state.semantic_transport.events_after(session_id, current)
                if events:
                    for envelope in events:
                        current = int(envelope["stream_id"])
                        message = format_sse_message(envelope)
                        app.state.semantic_transport.record_delivery(
                            session_id,
                            [envelope],
                            byte_count=len(message.encode("utf-8")),
                        )
                        yield message
                    continue
                if app.state.semantic_transport.is_closed(session_id):
                    break
                keepalive = ": keepalive\n\n"
                app.state.semantic_transport.record_keepalive(
                    session_id,
                    byte_count=len(keepalive.encode("utf-8")),
                )
                yield keepalive
                await asyncio.sleep(0.5)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/sessions/{session_id}/export/{artifact}")
    def export_artifact(session_id: str, artifact: str):
        try:
            path = app.state.manager.artifact_path(session_id, artifact)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        media_type = "text/csv" if path.suffix == ".csv" else "application/json"
        return FileResponse(path, media_type=media_type, filename=path.name)

    return app


class FrameTooLargeError(ValueError):
    """Raised before inference when a browser frame exceeds the local limit."""


class RecordingTooLargeError(ValueError):
    """Raised while streaming a local review recording that exceeds its limit."""


async def _read_upload_limited(file: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise FrameTooLargeError(f"Frame exceeds the {limit}-byte upload limit.")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise ValueError("Submitted frame is empty.")
    return data


async def _save_recording_upload_limited(
    file: UploadFile,
    temporary_path: Path,
    final_path: Path,
    content_type: str,
    limit: int,
) -> int:
    temporary_path.unlink(missing_ok=True)
    size = 0
    signature = b""
    try:
        with temporary_path.open("xb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise RecordingTooLargeError(
                        f"Review recording exceeds the {limit}-byte local storage limit."
                    )
                if len(signature) < 16:
                    signature = (signature + chunk)[:16]
                handle.write(chunk)
        if size == 0:
            raise ValueError("Submitted review recording is empty.")
        if not _has_video_signature(signature, content_type):
            raise ValueError("Submitted file does not match its video format.")
        temporary_path.replace(final_path)
        return size
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _has_video_signature(signature: bytes, content_type: str) -> bool:
    if content_type == "video/webm":
        return signature.startswith(b"\x1aE\xdf\xa3")
    if content_type == "video/mp4":
        return len(signature) >= 8 and signature[4:8] == b"ftyp"
    return False


app = create_app(
    product_mode=resolve_product_mode(
        environ=os.environ,
        default=PRODUCTION_MODE,
    ),
)
