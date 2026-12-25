"""Best-effort Windows power policy for latency-sensitive local inference."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable


_PROCESS_POWER_THROTTLING = 4
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1


def configure_inference_power(
    *,
    platform_name: str | None = None,
    apply_windows_policy: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """Keep local inference responsive when Windows switches to battery power.

    Windows may place background or minimized processes in an execution-speed
    throttled state. ATTENTRIX performs user-requested, latency-sensitive work,
    so it opts out of that one throttle while leaving every other system power
    policy unchanged. Failure is nonfatal because older Windows builds and
    restricted environments may not expose ``SetProcessInformation``.
    """

    current_platform = (platform_name or sys.platform).strip().lower()
    if not current_platform.startswith("win"):
        return {
            "status": "not_applicable",
            "applied": False,
            "detail": "Windows execution-speed throttling is not applicable.",
        }

    apply_policy = apply_windows_policy or _disable_execution_speed_throttling
    try:
        applied = bool(apply_policy())
    except (AttributeError, OSError, RuntimeError) as exc:
        return {
            "status": "performance_policy_unavailable",
            "applied": False,
            "detail": str(exc),
        }
    return {
        "status": (
            "performance_policy_applied"
            if applied
            else "performance_policy_unavailable"
        ),
        "applied": applied,
        "detail": (
            "Windows execution-speed throttling is disabled for this process."
            if applied
            else "Windows did not apply the requested process power policy."
        ),
    }


def _disable_execution_speed_throttling() -> bool:
    class ProcessPowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", ctypes.c_ulong),
            ("ControlMask", ctypes.c_ulong),
            ("StateMask", ctypes.c_ulong),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    kernel32.SetProcessInformation.restype = ctypes.c_int
    state = ProcessPowerThrottlingState(
        Version=_PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask=_PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask=0,
    )
    applied = kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(),
        _PROCESS_POWER_THROTTLING,
        ctypes.byref(state),
        ctypes.sizeof(state),
    )
    if not applied:
        raise ctypes.WinError(ctypes.get_last_error())
    return True
