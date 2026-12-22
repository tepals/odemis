# -*- coding: utf-8 -*-
"""
Copyright © 2026 Delmic

This file is part of Odemis.

Odemis is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 2 of the License, or (at your option) any later
version.

Odemis is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
Odemis. If not, see http://www.gnu.org/licenses/.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from odemis import model
from odemis.gui.cont.acquisition.fastem_acq import FastEMOverviewAcquiController
from odemis.gui.layout.constants.strings import LABEL_PAUSE, LABEL_RESUME


class FastEMOverviewResumeTest(unittest.TestCase):
    """Verify that paused overview settings reach the hardware before resuming."""

    def setUp(self) -> None:
        """Create a paused controller without constructing GUI widgets."""
        self.controller = FastEMOverviewAcquiController.__new__(FastEMOverviewAcquiController)
        self.controller._main_data_model = SimpleNamespace(
            ebeam=SimpleNamespace(dwellTime=model.FloatContinuous(1e-6, (1e-9, 1))),
            sed=SimpleNamespace(
                brightness=model.FloatContinuous(0.2, (0, 1)),
                contrast=model.FloatContinuous(0.3, (0, 1)),
            ),
            is_acquisition_paused=model.BooleanVA(True),
            is_optical_autofocus_running=model.BooleanVA(False),
        )
        self.controller._dwell_time_ctrl = Mock()
        self.controller._dwell_time_ctrl.GetValue.return_value = 5e-6
        self.controller._brightness_ctrl = Mock()
        self.controller._brightness_ctrl.GetValue.return_value = 0.6
        self.controller._contrast_ctrl = Mock()
        self.controller._contrast_ctrl.GetValue.return_value = 0.7
        self.controller.acq_future = Mock()
        self.controller._is_paused = True
        self.controller.btn_pause_resume = Mock()
        self.controller._set_status_message = Mock()

    def test_resume_applies_updated_settings_before_acquisition_continues(self) -> None:
        """Observe all updated hardware values when the future is resumed."""
        def check_settings() -> None:
            """Check hardware settings before releasing the paused tile loop."""
            hardware = self.controller._main_data_model
            self.assertEqual(hardware.ebeam.dwellTime.value, 5e-6)
            self.assertEqual(hardware.sed.brightness.value, 0.6)
            self.assertEqual(hardware.sed.contrast.value, 0.7)

        self.controller.acq_future.resume.side_effect = check_settings
        self.controller.on_pause_resume(None)

        self.controller.acq_future.resume.assert_called_once_with()
        self.assertFalse(self.controller._is_paused)
        self.assertFalse(self.controller._main_data_model.is_acquisition_paused.value)
        self.controller.btn_pause_resume.SetLabel.assert_called_once_with(LABEL_PAUSE)

    def test_autofocus_blocks_settings_and_resume(self) -> None:
        """Leave hardware and pause state unchanged while autofocus is running."""
        self.controller._main_data_model.is_optical_autofocus_running.value = True

        self.controller.on_pause_resume(None)

        self.controller.acq_future.resume.assert_not_called()
        self.controller._dwell_time_ctrl.GetValue.assert_not_called()
        self.assertTrue(self.controller._is_paused)
        self.assertTrue(self.controller._main_data_model.is_acquisition_paused.value)

    def test_settings_failure_keeps_acquisition_paused(self) -> None:
        """Report a hardware settings failure without releasing the acquisition."""
        self.controller._contrast_ctrl.GetValue.return_value = 1.7
        with self.assertLogs(level="ERROR") as logs:
            self.controller.on_pause_resume(None)

        self.assertIn("Failed to apply overview acquisition settings", logs.output[0])
        self.controller.acq_future.resume.assert_not_called()
        self.assertTrue(self.controller._is_paused)
        self.assertTrue(self.controller._main_data_model.is_acquisition_paused.value)
        self.controller._set_status_message.assert_called_once()


class FastEMOverviewPauseTest(unittest.TestCase):
    """Verify pausing behavior and safety against cancel/finish races."""

    def setUp(self) -> None:
        """Create an active controller without constructing GUI widgets."""
        self.controller = FastEMOverviewAcquiController.__new__(FastEMOverviewAcquiController)
        self.controller._main_data_model = SimpleNamespace(
            is_acquisition_paused=model.BooleanVA(False),
            is_optical_autofocus_running=model.BooleanVA(False),
        )
        self.controller.acq_future = Mock()
        self.controller.acq_future.done.return_value = False
        self.controller.acq_future.get_progress.return_value = (0.5, 10.0)
        self.controller._is_paused = False
        self.controller.btn_pause_resume = Mock()
        self.controller.btn_cancel = Mock()
        self.controller._set_status_message = Mock()

    @patch("odemis.gui.cont.acquisition.fastem_acq.wx.CallAfter")
    def test_do_pause_does_not_set_is_paused(self, mock_call_after: Mock) -> None:
        """Ensure _do_pause does not mutate _is_paused from the background thread."""
        self.controller.acq_future.pause.return_value = True

        self.controller._do_pause()

        self.assertFalse(self.controller._is_paused)
        mock_call_after.assert_called_once_with(self.controller._on_paused)

    @patch("odemis.gui.cont.acquisition.fastem_acq.wx.CallAfter")
    def test_do_pause_failure_calls_on_pause_failed(self, mock_call_after: Mock) -> None:
        """Call _on_pause_failed when pause returns False."""
        self.controller.acq_future.pause.return_value = False

        self.controller._do_pause()

        self.assertFalse(self.controller._is_paused)
        mock_call_after.assert_called_once_with(self.controller._on_pause_failed)

    def test_on_paused_sets_state_when_future_active(self) -> None:
        """Activate pause state and update GUI when the future is active."""
        with patch("wx.CallAfter", side_effect=lambda fn, *a, **kw: fn(*a, **kw)):
            self.controller._on_paused()

        self.assertTrue(self.controller._is_paused)
        self.assertTrue(self.controller._main_data_model.is_acquisition_paused.value)
        self.controller.btn_pause_resume.SetLabel.assert_called_once_with(LABEL_RESUME)
        self.controller.btn_pause_resume.Enable.assert_called_once()
        self.controller.btn_cancel.Enable.assert_called_once()
        self.controller.acq_future.get_progress.assert_called_once()
        self.controller._set_status_message.assert_called_once()

    def test_on_paused_ignored_when_future_is_none(self) -> None:
        """Do not set pause state or raise AttributeError if acquisition was cancelled/reset."""
        self.controller.acq_future = None

        with patch("wx.CallAfter", side_effect=lambda fn, *a, **kw: fn(*a, **kw)):
            self.controller._on_paused()

        self.assertFalse(self.controller._is_paused)
        self.assertFalse(self.controller._main_data_model.is_acquisition_paused.value)
        self.controller.btn_pause_resume.SetLabel.assert_not_called()
        self.controller._set_status_message.assert_not_called()

    def test_on_paused_ignored_when_future_done(self) -> None:
        """Do not set pause state if the future already completed or was cancelled."""
        self.controller.acq_future.done.return_value = True

        with patch("wx.CallAfter", side_effect=lambda fn, *a, **kw: fn(*a, **kw)):
            self.controller._on_paused()

        self.assertFalse(self.controller._is_paused)
        self.assertFalse(self.controller._main_data_model.is_acquisition_paused.value)
        self.controller.btn_pause_resume.SetLabel.assert_not_called()
        self.controller.acq_future.get_progress.assert_not_called()
        self.controller._set_status_message.assert_not_called()

    def test_on_pause_failed_ignored_when_future_is_none(self) -> None:
        """Do not reset buttons if acquisition was already reset."""
        self.controller.acq_future = None

        with patch("wx.CallAfter", side_effect=lambda fn, *a, **kw: fn(*a, **kw)):
            self.controller._on_pause_failed()

        self.controller.btn_pause_resume.Enable.assert_not_called()
        self.controller.btn_pause_resume.SetLabel.assert_not_called()
        self.controller._set_status_message.assert_not_called()


if __name__ == "__main__":
    unittest.main()
