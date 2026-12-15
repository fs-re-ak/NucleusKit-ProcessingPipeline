"""Constants for the Hermes EEG/EMG headset hardware."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Hardware acquisition
# ---------------------------------------------------------------------------
SAMPLING_RATE: int = 250
"""EEG/EMG acquisition rate in Hz."""

DISCONNECT_VALUE: float = 187500.0
"""Raw ADC saturation value indicating an electrode disconnect."""

# ---------------------------------------------------------------------------
# Selectable headset EEG rates (real-time viewer)
# ---------------------------------------------------------------------------
EEG_RATE_CONFIG1: dict[int, int] = {250: 0x96, 500: 0x95}
"""ADS1299 CONFIG1 value for each rate the headset accepts. 250 Hz is the
standard rate and the only one the processing supports; 500 Hz is
experimental (ai-tools-dev-team decisions/eeg-sample-rate.md)."""

DEFAULT_EEG_RATE_HZ: int = SAMPLING_RATE

START_STREAMING_COMMAND: bytes = bytes((0x01, 0x01, 0x00, 0x00))
"""EEG config command that (re)starts continuous reading on the headset."""


def set_eeg_rate_command(rate_hz: int) -> bytes:
    """EEG config command that sets the headset rate: write register (0x02, 0x01) CONFIG1 (0x01).

    The write stops continuous reading on the headset: send START_STREAMING_COMMAND after it.
    """
    if rate_hz not in EEG_RATE_CONFIG1:
        raise ValueError(f"Unsupported Hermes EEG rate: {rate_hz} Hz (supported: {sorted(EEG_RATE_CONFIG1)})")
    return bytes((0x02, 0x01, 0x01, EEG_RATE_CONFIG1[rate_hz]))

# ---------------------------------------------------------------------------
# Channel layout (canonical electrode names, index 0..7)
# ---------------------------------------------------------------------------
CHANNEL_NAMES: tuple[str, ...] = (
    "AF8",
    "AF7",
    "CHEEK_R",
    "CHEEK_L",
    "EAR_R",
    "AFz",
    "BROW_L",
    "NOSE",
)

# Names written to emotion feature files. Same hardware order as CHANNEL_NAMES
# and as raw columns ch1..ch8.
OUTPUT_RMS_COLUMNS: tuple[str, ...] = (
    "HEAD_R_RMS",
    "HEAD_L_RMS",
    "CHEEK_R_RMS",
    "CHEEK_L_RMS",
    "EAR_R_RMS",
    "FOREHEAD_L_RMS",
    "BROW_RMS",
    "NOSE_RMS",
)

CHANNELS: dict[str, int] = {name: i for i, name in enumerate(CHANNEL_NAMES)}
N_CHANNELS: int = len(CHANNEL_NAMES)

# Accepted raw / legacy headers → hardware index (ch1 = AF8 = HEAD_R_RMS).
_RAW_COLUMN_INDEX: dict[str, int] = {}
for _i, _electrode in enumerate(CHANNEL_NAMES):
    _RAW_COLUMN_INDEX[_electrode.lower()] = _i
    _RAW_COLUMN_INDEX[f"ch{_i + 1}"] = _i
    _RAW_COLUMN_INDEX[OUTPUT_RMS_COLUMNS[_i].lower()] = _i
_RAW_COLUMN_INDEX.update(
    {
        "head_r": 0,
        "head_l": 1,
        "forehead_l": 5,
        "brow": 6,
    }
)


def hardware_channel_index(column_name: str) -> int | None:
    """Map a raw or legacy column header to hardware index 0..7.

    Accepts ``ch1``..``ch8``, electrode names (``AF8`` …), legacy labels
    (``HEAD_R`` …), and the output RMS names (``HEAD_R_RMS`` …).
    """
    return _RAW_COLUMN_INDEX.get(str(column_name).strip().lower())


class HermesConstants:
    """Backward-compatible namespace for existing ``HermesConstants.*`` imports."""

    SAMPLING_RATE = SAMPLING_RATE
    CHANNEL_NAMES = list(CHANNEL_NAMES)
    OUTPUT_RMS_COLUMNS = list(OUTPUT_RMS_COLUMNS)
    CHANNELS = CHANNELS
    N_CHANNELS = N_CHANNELS
    DISCONNECT_VALUE = DISCONNECT_VALUE
