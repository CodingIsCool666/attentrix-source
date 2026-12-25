# ATTENTRIX Third-Party Assets

## Presenter photograph

The ATTENTRIX landing page uses the photograph "speaker on stage addressing large audience" by Alexandre Pellaes from Unsplash:

https://unsplash.com/photos/speaker-on-stage-addressing-large-audience-6vAjp0pscX0

The photograph is distributed under the Unsplash license.

## Fonts

ATTENTRIX includes Manrope and Newsreader from Google Fonts. Both are distributed under the SIL Open Font License 1.1. Copies of their licenses are stored beside the font files under `static/assets/`.

## MediaPipe task models

ATTENTRIX includes the MediaPipe Face Landmarker and Hand Landmarker task model bundles published by Google. MediaPipe is distributed under the Apache License 2.0:

https://github.com/google-ai-edge/mediapipe

The release build verifies both model files against pinned SHA-256 checksums before starting inference.

## OpenCV YuNet face detector

ATTENTRIX includes the YuNet face-detection model distributed through OpenCV Zoo. OpenCV Zoo is distributed under the Apache License 2.0:

https://github.com/opencv/opencv_zoo

The release build verifies the model file against a pinned SHA-256 checksum before starting inference.

## Bundled Python components

The Windows distribution bundles Python and the runtime libraries declared in the `attentrix` and `release` dependency groups in `pyproject.toml`. The deprecated `signalroom` extra remains as a one-release compatibility alias. Each component remains subject to its own license. The source repository and release manifest record the exact ATTENTRIX version used for each build.
