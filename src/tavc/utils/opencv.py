"""OpenCV runtime safety helpers."""

from __future__ import annotations

import os


def prepare_opencv(cv2_module) -> None:
    """Disable OpenCV OpenCL acceleration for stable local video analysis.

    The classroom app processes webcam recordings after capture. On some Windows
    GPU/OpenCL drivers, OpenCV's transparent OpenCL path can fail with
    ``CL_MEM_OBJECT_ALLOCATION_FAILURE`` during buffer uploads. CPU execution is
    fast enough for these short local clips and avoids that crash path.
    """
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
    try:
        cv2_module.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        cv2_module.setNumThreads(1)
    except Exception:
        pass

