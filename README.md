# ATTENTRIX | Desktop Beta 7

ATTENTRIX turns visible cues in a selected meeting window into feedback for the presenter. A presenter can follow the room live or seek through a local recording using the session timeline. The estimates describe visible behavior, not what a participant thinks or understands.

[Explore the product](https://attentrix.pages.dev/) · [Windows Beta 7](https://github.com/CodingIsCool666/attentrix-downloads/releases/tag/v0.2.0-beta.7)

## Read the code

- [Launcher](scripts/run_attentrix.py): startup checks and runtime settings.
- [Live sessions](src/tavc/signalroom/sessions.py): participant-relative decisions and temporal smoothing.
- [Calibration](src/tavc/prototype/classroom_calibrator.py): model loading and prediction.
- [Recording analysis](src/tavc/signalroom/recording_analysis.py): background processing.
- [Presenter interface](src/tavc/signalroom/static/app.js): capture, feedback and replay.

This is a source review snapshot of version 0.2.0-beta.7, not a standalone installation. It excludes fitted model files, training data, meeting recordings, labels and session reports. Use the packaged Windows release for live inference. Obtain permission before analyzing or recording a meeting.

See [NOTICE](NOTICE) for publication status and [third-party notices](src/tavc/signalroom/THIRD_PARTY_NOTICES.md) for bundled assets.
