# Changelog

## Unreleased

### Added

- Real-time viewer: EEG sample rate choice for the Hermes headset, 250 Hz (default) or 500 Hz (experimental, to
  test EMG bandwidth). The rate is written to the headset (ADS1299 CONFIG1) on every connection, followed by the
  start command, so the headset never keeps a rate from an earlier session. Recordings add a
  `hermes_config_<timestamp>.json` file holding `eegSampleRateHz`. Offline processing still assumes 250 Hz.

### Changed

- Requires re-ak-core `>=1.10.0,<1.11` (was `>=1.7.0,<1.8`): first release that ships
  classical-emotion 2.16.4, the default model.
- Process page recommended model and CLI `--emotion-model` default follow re-ak-core `DEFAULT_MODEL`,
  which is now **classical-emotion 2.19.0** (`standard-latest`). Exact release keys remain selectable
  (including 2.17.1 / 2.17.0 / 2.16.4 / 2.16.3 / 2.16.1 / 2.15.0). 2.19.0 writes **intensity**
  `results/Emotions.csv` (ungated labels + artefact fill + CDF; hop 0.5 s for normal and short).
  Dual-form short outputs land under `features/emotions_short/` (including `Emotions.csv` and
  `intensity.csv`). Playback still uses `results/Emotions.csv`.
- The Process and About pages list models from `builtin_releases()`, so classical-emotion 2.7.0–2.19.0
  appear once a core build that ships them is installed.

## 2.3.0

### Added

- MQTT Controller: phones are discovered per experiment on `{experimentId}/+/status` and receive commands on
  `{experimentId}/{recorderId}/control` (contract v1). Phones without an experiment still use the legacy
  `vizia/status` and `{recorderId}/control/` topics.
  - Vizia Mobile 2.6 publishes on the experiment topics once it has an experiment: Nucleus-Kit 2.2.2 and older do not
    see those phones.
- MQTT Controller: broker URLs `mqtt://`, `mqtts://` (TLS), `ws://` and `wss://`, broker login and an optional CA
  certificate for TLS. The password is not saved.
- Playback: `ZONE_START` / `ZONE_STOP` tags recorded from Prime's live zones are seeded as zones in new playback
  annotations (re-ak-core 1.1.0).

### Changed

- Requires re-ak-core 1.1.0 (`re-ak-core>=1.1.0,<1.2`). Processing results are unchanged.

## 2.2.2

- test(ui): stop the Process page inspector thread after each test
- test(playback): expect every emotion column to be plotted
- chore(ui): fix ruff line length and import order
- docs(pipeline): point the toolkit docs at the current core
- Fixed the collapse for annotations
- playback: focus Space on entry and restyle the annotation table
- playback: transport controls, click seek, and one-shot annotations
- processing: optional force-replace of existing features and results
- playback: X-only wheel zoom/pan, Gaussian smooth kernel
- playback: full session X range, NaN gaps, keep all-zero cols, arrow key seek
- build(release): merge the bump pull request and continue in one run
- build(release): ask for the new version and open the bump pull request
- build: add deploy_pip_package.bat to release on TestPyPI then PyPI
- docs(readme): create the venv in the folder where install is run

## 2.2.1

### Fixed

- Emotions no longer show a slow triangular oscillation caused by the headset clock drift: requires re-ak-core
  1.0.2, which writes `results/Emotions.csv` without blending adjacent classifier labels. Sessions reprocessed
  with this version give different `Emotions.csv` values (same columns).

## 2.2.0

### Changed

- New application layout: a sidebar (Process, Real-time viewer, Playback, Tools, MQTT Controller, Settings,
  Documentation, About) replaces the main menu and the "Main menu" buttons; every page has a title, a one-line
  description and a Help link.
- New visual design with refreshed dark and light themes: cards, step numbers, visible check boxes and radio buttons,
  outlined secondary buttons; orange is reserved for the Run pipeline action.
- **Process** page (formerly Offline processing) redesigned: one column with mode cards, the processing options
  ending with Run pipeline as the main action, and the processing log below. The selected folder is checked in the
  background without moving any file (session name, duration, recorded signals; for a dataset, the number of
  sessions and of incomplete ones). Run stays disabled until the folder is valid, and invalid folders are explained
  under the path field.
- The NLMS option is labelled "EEG channels only": it never applies to the emotion (fEMG) features.
- The emotion model selector marks the recommended release; options start from their defaults each time the page
  opens.
- Opening a page for the first time shows a loading screen while its libraries load, and those libraries are loaded
  in the background after start-up, so the Real-time viewer no longer looks frozen on first use.
- The Hermes Bluetooth scan lists devices as soon as they are found, shows a spinner and the number found, and can
  be stopped; connecting stops the scan.
- Plots follow the light / dark theme with readable axes. The real-time EEG is a stacked display in one ink colour
  with channel names on the left axis, time in seconds and a 100 µV scale bar; motion traces are X red, Y teal,
  Z yellow with a legend. Playback uses the product emotion palette, one fixed colour per emotion or metric (Fear
  and Contempt shared a colour before), with darker variants of the pale colours in the light theme; series with
  no data in the session are not shown, and the legend text stays in the text colour.

### Added

- **Cancel** while processing: the step in progress finishes, the remaining steps (and, for a dataset, the remaining
  sessions) are skipped and recorded as cancelled in `results/processing.json`.
- **About** page.

### Removed

- The main menu page and the progress bar of the processing page.

## 2.1.0

### Changed

- Published on PyPI: `pip install "nucleuskit-toolkit[gui]"`. re-ak-core is now a regular dependency
  (`re-ak-core>=1.0.1,<1.1`, from PyPI) instead of a Git URL, so Git is no longer needed to install.
- Dependencies updated to their latest versions (numpy 2.5, pandas 2.3, matplotlib 3.11, OpenCV 5, PySide6 6.12,
  pyqtgraph 0.14, bleak 3); scipy stays on 1.17 and scikit-learn on 1.6, as in re-ak-core.
- SPDX license metadata, project URLs and classifiers.

### Removed

- UWB indoor positioning (`position/uwb_processor.py`, the `uwb` pipeline step): it is no longer part of Nucleus-Kit.
  Sessions are no longer given `results/positions.csv`, `results/zones.csv` or `features/antennas.csv`. GPS is unchanged.

### Fixed

- Lint: `ruff check` is clean.

## 2.0.0

The processing is now [re-ak-core](https://github.com/fs-re-ak/re-ak-core) 1.0.0a1, RE-AK's open processing core,
shared with the re-akcas cloud processor.

### Changed

- Heart dynamics, arousal, cognition, emotions, events, the emotion models (2.5.0, 2.6.0) and the maintenance tools
  (channel fixer, channel gain, revert to original, PPG fixer) come from re-ak-core. Nucleus-Kit keeps the desktop
  application, real-time streaming, playback, MQTT, recording merge, POV / video handling, UWB positioning and GPS.
- Results differ from 1.1 where the open-core decisions changed the processing. Every difference, measured on
  synthetic sessions, is listed in re-ak-core's [CHANGELOG](https://github.com/fs-re-ak/re-ak-core/blob/main/CHANGELOG.md).
  The main ones: invalid EXG samples are those at the 375,000 µV full scale or non-finite; processed events are
  written to `features/events/`; `rmsSignals.csv` is always written with raw `HEAD_*_RMS` columns.
- New outputs: `results/processing.json` (core version, model, step statuses, signal-quality summary) and
  `results/emotion_model.json`.
- re-ak-core messages appear in the console and in the GUI log.
- License: GPL-3.0-or-later (was MIT up to 1.1).

### Removed

- The processing modules now in re-ak-core (`hermes/processor`, `hermes/tools`, `shimmer/processor`,
  `shimmer/vendors`, `events`, `session`, `shared`, `hermes/rms_columns.py`, `hermes/realtime/nlms_filter.py`) and
  their tests, now covered by re-ak-core's.
- Python dependencies only used by that code: `joblib`, `cvxopt` and `neurokit2` (installed by re-ak-core).

## 1.1

Last version with its own processing code (MIT License). Its outputs are the `nk` references of re-ak-core.
