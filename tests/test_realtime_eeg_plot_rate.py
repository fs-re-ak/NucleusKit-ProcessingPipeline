"""The real-time EEG plot follows the rate the headset was set to (250 Hz default, 500 Hz experimental)."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def app(qapp):
    return qapp


def test_set_sampling_rate_rebuilds_window_and_filter(app) -> None:
    from nucleuskit_toolkit.ui.realtime_eeg_plot import WINDOW_S, RealtimeEegPlot

    plot = RealtimeEegPlot()
    assert plot.sampling_rate == 250.0
    assert len(plot._data_buffers[0]) == int(250 * WINDOW_S)
    b_250 = plot._b.copy()

    plot.enqueue_samples(np.zeros((10, 8)))
    plot.set_sampling_rate(500)

    assert plot.sampling_rate == 500.0
    assert len(plot._data_buffers[0]) == int(500 * WINDOW_S)
    assert len(plot._time) == int(500 * WINDOW_S)
    assert plot._time[-1] == 0.0
    assert not np.allclose(plot._b, b_250)
    assert plot._pending_batches == []

    plot.add_samples(np.ones((20, 8)))
    plot.deleteLater()


def test_set_sampling_rate_restarts_nlms_at_the_new_rate(app) -> None:
    from nucleuskit_toolkit.ui.realtime_eeg_plot import RealtimeEegPlot

    plot = RealtimeEegPlot()
    plot.set_nlms_filter(True)
    old = plot._nlms_filter
    plot.set_sampling_rate(500)
    assert plot._nlms_filter is not None and plot._nlms_filter is not old
    plot.deleteLater()
