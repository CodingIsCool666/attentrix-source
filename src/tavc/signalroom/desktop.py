"""Cross-platform desktop launcher for the privacy-first ATTENTRIX beta."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from io import BytesIO
from dataclasses import asdict, dataclass
from pathlib import Path

from tavc.signalroom.product import (
    ATTENTRIX_PRODUCT_NAME,
    ATTENTRIX_PRODUCT_VERSION,
    ATTENTRIX_PRODUCTION_COMPUTE_PROFILE,
    ATTENTRIX_PRODUCTION_POLICY_ID,
    COMPUTE_PROFILE_ENV,
    LEGACY_COMPUTE_PROFILE_ENV,
    LEGACY_POLICY_ENV,
    LEGACY_PRODUCT_MODE_ENV,
    LEGACY_RUNTIME_DIR_ENV,
    LEGACY_SESSION_ROOT_ENV,
    POLICY_ENV,
    PRODUCT_MODE_ENV,
    PRODUCTION_MODE,
    RUNTIME_DIR_ENV,
    SESSION_ROOT_ENV,
    product_features,
)
from tavc.signalroom.branding import load_runtime_logo
from tavc.utils.windows_power import configure_inference_power


@dataclass(frozen=True)
class DesktopPaths:
    """Filesystem locations used by the installed application."""

    app_data: Path
    legacy_app_data: Path
    sessions: Path
    logs: Path
    runtime_assets: Path


def resolve_desktop_paths(
    environ: dict[str, str] | None = None,
    *,
    frozen_root: str | Path | None = None,
    platform_name: str | None = None,
) -> DesktopPaths:
    """Resolve writable user data and read-only bundled inference assets."""

    environment = os.environ if environ is None else environ
    current_platform = (platform_name or sys.platform).strip().lower()
    home = Path(
        environment.get("HOME")
        or environment.get("USERPROFILE")
        or Path.home()
    ).expanduser()
    if current_platform == "darwin":
        data_parent = home / "Library" / "Application Support"
    elif current_platform.startswith("win"):
        data_parent = Path(
            environment.get("LOCALAPPDATA")
            or environment.get("APPDATA")
            or (home / "AppData" / "Local")
        ).expanduser()
    else:
        data_parent = Path(
            environment.get("XDG_DATA_HOME") or (home / ".local" / "share")
        ).expanduser()
    app_data = data_parent / ATTENTRIX_PRODUCT_NAME
    legacy_app_data = data_parent / "SignalRoom"
    if frozen_root is not None:
        runtime_assets = Path(frozen_root).expanduser() / "runtime_assets"
    else:
        project_root = Path(
            environment.get("TAVC_PROJECT_ROOT", Path.cwd())
        ).expanduser().resolve()
        runtime_assets = project_root / "data_processed"
    return DesktopPaths(
        app_data=app_data,
        legacy_app_data=legacy_app_data,
        sessions=app_data / "Sessions",
        logs=app_data / "Logs",
        runtime_assets=runtime_assets,
    )


def migrate_legacy_app_data(paths: DesktopPaths) -> str:
    """Copy an existing SignalRoom profile into ATTENTRIX exactly once."""

    if paths.app_data.exists():
        return "current_exists"
    if not paths.legacy_app_data.is_dir():
        return "legacy_missing"

    staging = paths.app_data.with_name(f".{ATTENTRIX_PRODUCT_NAME}-migration")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        shutil.copytree(paths.legacy_app_data, staging)
        (staging / "MIGRATED_FROM_SIGNALROOM.txt").write_text(
            "This ATTENTRIX profile was copied from the legacy SignalRoom "
            "profile. The original profile was preserved.\n",
            encoding="utf-8",
        )
        staging.replace(paths.app_data)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return "copied"


def configure_desktop_environment(paths: DesktopPaths) -> None:
    """Lock the public beta to local storage and the validated product policy."""

    migrate_legacy_app_data(paths)
    for path in (paths.app_data, paths.sessions, paths.logs):
        path.mkdir(parents=True, exist_ok=True)
    os.environ[PRODUCT_MODE_ENV] = PRODUCTION_MODE
    os.environ[POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
    os.environ[COMPUTE_PROFILE_ENV] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
    os.environ[SESSION_ROOT_ENV] = str(paths.sessions)
    os.environ[RUNTIME_DIR_ENV] = str(paths.runtime_assets)

    # One-release fallback for older internal modules and user scripts.
    os.environ[LEGACY_PRODUCT_MODE_ENV] = PRODUCTION_MODE
    os.environ[LEGACY_POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
    os.environ[LEGACY_COMPUTE_PROFILE_ENV] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
    os.environ[LEGACY_SESSION_ROOT_ENV] = str(paths.sessions)
    os.environ[LEGACY_RUNTIME_DIR_ENV] = str(paths.runtime_assets)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch ATTENTRIX Beta.")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-tray", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-analysis", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    bundle_root = (
        Path(sys._MEIPASS)  # type: ignore[attr-defined]
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")
        else None
    )
    paths = resolve_desktop_paths(frozen_root=bundle_root)
    configure_desktop_environment(paths)
    _configure_logging(paths.logs / "attentrix.log")
    power_policy = configure_inference_power()
    logging.info(
        "ATTENTRIX inference power policy: %s",
        power_policy,
    )

    from tavc.signalroom.runtime_assets import ensure_runtime_assets

    try:
        runtime = ensure_runtime_assets(download_missing=bundle_root is None)
    except Exception as exc:
        _show_error(
            "ATTENTRIX could not verify its local analysis files.\n\n"
            f"{exc}\n\nReinstall ATTENTRIX or run the release repair tool."
        )
        return 2

    if args.check_analysis:
        analysis = _run_analysis_check(paths)
        print(
            json.dumps(
                {
                    "product": ATTENTRIX_PRODUCT_NAME,
                    "product_version": ATTENTRIX_PRODUCT_VERSION,
                    "product_mode": PRODUCTION_MODE,
                    "runtime_ready": runtime["ready"],
                    "analysis": analysis,
                },
                indent=2,
            )
        )
        return 0

    if args.check:
        print(
            json.dumps(
                {
                    "product": ATTENTRIX_PRODUCT_NAME,
                    "product_version": ATTENTRIX_PRODUCT_VERSION,
                    "product_mode": PRODUCTION_MODE,
                    "runtime_ready": runtime["ready"],
                    "paths": {key: str(value) for key, value in asdict(paths).items()},
                },
                indent=2,
            )
        )
        return 0

    existing = _health_payload(args.port)
    if is_current_production_server(existing):
        webbrowser.open(_local_url(args.port), new=2)
        return 0

    port = _available_port(args.port)
    try:
        from tavc.signalroom.server import create_app
        import uvicorn

        server = uvicorn.Server(
            uvicorn.Config(
                create_app(product_mode=PRODUCTION_MODE),
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
                log_config=None,
                use_colors=False,
            )
        )
    except Exception as exc:
        logging.exception("ATTENTRIX startup failed before the local server launched.")
        _show_error(
            "ATTENTRIX could not initialize its local service.\n\n"
            f"{exc}\n\nSee {paths.logs / 'attentrix.log'} for details."
        )
        return 3

    server_errors: list[BaseException] = []

    def serve() -> None:
        try:
            server.run()
        except BaseException as exc:
            server_errors.append(exc)
            logging.exception("ATTENTRIX local server stopped unexpectedly.")

    server_thread = threading.Thread(
        target=serve,
        name="signalroom-server",
        daemon=True,
    )
    server_thread.start()
    if not _wait_until_ready(port):
        server.should_exit = True
        detail = f"\n\n{server_errors[0]}" if server_errors else ""
        _show_error(
            "ATTENTRIX could not start its local service. Please restart the app."
            f"{detail}\n\nSee {paths.logs / 'attentrix.log'} for details."
        )
        return 3

    url = _local_url(port)
    if not args.no_browser:
        webbrowser.open(url, new=2)
    if args.no_tray:
        server_thread.join()
        return 0
    return _run_tray(server, server_thread, url)


def _run_analysis_check(paths: DesktopPaths) -> dict[str, object]:
    """Exercise the packaged detector and calibrator on one local frame."""

    from PIL import Image

    from tavc.signalroom.sessions import (
        ClassroomInferenceEngine,
        SignalRoomSettings,
    )

    with tempfile.TemporaryDirectory(
        prefix="release-check-",
        dir=paths.app_data,
    ) as temporary:
        engine = ClassroomInferenceEngine(temporary)
        session_id = engine.create_session()
        settings = SignalRoomSettings.from_mapping(
            {
                "source": "demo",
                "expected_participants": 1,
            }
        )
        frame = BytesIO()
        Image.new("RGB", (96, 96), "#202a34").save(frame, format="JPEG")
        try:
            prepared = dict(engine.prepare(session_id, settings))
            analyzed = dict(
                engine.analyze(
                    session_id,
                    frame.getvalue(),
                    settings,
                )
            )
        finally:
            engine.release(session_id)

    return {
        "ready": bool(prepared.get("ready")),
        "backend": str(prepared.get("backend", "")),
        "frames_buffered": int(analyzed.get("frames_buffered", 0) or 0),
    }


def _run_tray(server, server_thread: threading.Thread, url: str) -> int:
    try:
        import pystray
    except ModuleNotFoundError:
        server_thread.join()
        return 0

    image = load_runtime_logo(size=128)

    icon = None

    def open_attentrix(_icon=None, _item=None) -> None:
        webbrowser.open(url, new=2)

    def stop_attentrix(current_icon, _item=None) -> None:
        server.should_exit = True
        current_icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open ATTENTRIX", open_attentrix, default=True),
        pystray.MenuItem("Exit", stop_attentrix),
    )
    icon = pystray.Icon(
        "ATTENTRIX",
        image,
        f"ATTENTRIX Beta {ATTENTRIX_PRODUCT_VERSION}",
        menu,
    )
    try:
        icon.run()
    finally:
        server.should_exit = True
        server_thread.join(timeout=5)
    return 0


def _available_port(preferred: int) -> int:
    for port in range(max(1024, preferred), max(1024, preferred) + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
            try:
                candidate.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No local ATTENTRIX port is available.")


def _wait_until_ready(port: int, timeout_seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        payload = _health_payload(port)
        if payload and payload.get("status") == "ok":
            return True
        time.sleep(0.2)
    return False


def _health_payload(port: int) -> dict[str, object] | None:
    try:
        with urllib.request.urlopen(
            f"{_local_url(port)}/health",
            timeout=0.5,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def is_current_production_server(
    payload: dict[str, object] | None,
) -> bool:
    """Return whether a health payload belongs to this exact public release."""

    from tavc.signalroom.sessions import (
        SIGNALROOM_CALIBRATOR_RUNTIME,
        SIGNALROOM_MODEL_VERSION,
    )

    return bool(
        payload
        and payload.get("status") == "ok"
        and payload.get("product") == ATTENTRIX_PRODUCT_NAME
        and payload.get("product_version") == ATTENTRIX_PRODUCT_VERSION
        and payload.get("product_mode") == PRODUCTION_MODE
        and payload.get("model_version") == SIGNALROOM_MODEL_VERSION
        and payload.get("policy_id") == ATTENTRIX_PRODUCTION_POLICY_ID
        and payload.get("compute_profile") == ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
        and payload.get("calibrator_runtime") == SIGNALROOM_CALIBRATOR_RUNTIME
        and payload.get("features") == product_features(PRODUCTION_MODE)
        and isinstance(payload.get("runtime"), dict)
        and payload["runtime"].get("ready") is True
    )


def _local_url(port: int) -> str:
    return f"http://127.0.0.1:{int(port)}"


def _show_error(message: str) -> None:
    if sys.platform == "darwin":
        try:
            subprocess.run(
                [
                    "/usr/bin/osascript",
                    "-e",
                    (
                        'display alert "ATTENTRIX" message '
                        f"{json.dumps(message)} as critical"
                    ),
                ],
                check=False,
                timeout=10,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, message, "ATTENTRIX", 0x10)
    except Exception:
        print(message, file=sys.stderr)


def _configure_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
