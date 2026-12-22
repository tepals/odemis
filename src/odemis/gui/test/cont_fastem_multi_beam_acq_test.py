# -*- coding: utf-8 -*-
"""Tests for FastEM multi-beam ROA pause selection."""

import unittest
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import Mock, patch

from odemis import model
from odemis.acq.align.fastem import Calibrations
from odemis.gui.cont.acquisition.fastem_acq import FastEMMultiBeamAcquiController
from odemis.gui.cont.tabs.fastem_main_tab import FastEMMainTab
from odemis.gui.cont.tabs.fastem_setup_tab import FastEMSetupTab


def _call_after_immediately(
    callback: Callable, *args: Any, **kwargs: Any
) -> None:
    """Run a wx callback synchronously in a headless test.

    :param callback: Callback normally queued to the GUI thread.
    :param args: Positional callback arguments.
    :param kwargs: Keyword callback arguments.
    :returns: None.
    """
    callback(*args, **kwargs)


class FastEMMultiBeamSelectionTest(unittest.TestCase):
    """Verify paused selection preserves acquisition ordering.

    :returns: None.
    """

    def setUp(self) -> None:
        """Create a controller shell and a recording batch future.

        :returns: None."""
        self.controller = FastEMMultiBeamAcquiController.__new__(
            FastEMMultiBeamAcquiController
        )
        self.controller._roa_entries = []
        self.controller._superseded_futures = set()
        self.controller._reacq_count = 0
        self.controller.roa_count = 2
        self.controller.txt_num_roas = Mock()
        self.controller.gauge_acq = Mock()
        self.controller.acq_future = Mock()
        self.controller.acq_future.done.return_value = False
        self.batch_events = []

        def add_future(future: model.ProgressiveFuture, remaining: float) -> None:
            """Record a newly enqueued acquisition future.

            :param future: Future added to the batch.
            :param remaining: Estimated remaining time.
            :returns: None.
            """
            self.batch_events.append(("add", future))

        def remove_future(future: model.ProgressiveFuture) -> bool:
            """Record removal of a superseded acquisition future.

            :param future: Future removed from the batch.
            :returns: True.
            """
            self.batch_events.append(("remove", future))
            return True

        self.controller.acq_future.add_future.side_effect = add_future
        self.controller.acq_future.remove_future.side_effect = remove_future

        def start_future(
            project: str,
            roa: object,
            window: object,
            pre_calib: List[Calibrations],
            name_suffix: str = "",
        ) -> model.ProgressiveFuture:
            """Create a pending replacement future and retain its entry.

            :param project: Project containing the ROA.
            :param roa: ROA associated with the future.
            :param window: ROA tree window.
            :param pre_calib: Calibrations to run.
            :param name_suffix: Stored-data suffix.
            :returns: New pending future.
            """
            future = model.ProgressiveFuture(remaining_time=10)
            self.controller._roa_entries.append(
                {
                    "roa": roa,
                    "project": project,
                    "window": window,
                    "future": future,
                    "pre_calib": list(pre_calib),
                    "suffix": name_suffix,
                }
            )
            return future

        self.controller._start_roa_future = Mock(side_effect=start_future)

    def _entry(
        self, name: str, done: bool = False
    ) -> Tuple[Dict[str, Any], model.ProgressiveFuture]:
        """Create a checked ROA entry for a selection test.

        :param name: Display name assigned to the fake ROA.
        :param done: Whether the acquisition future is complete.
        :returns: The entry and its future.
        """
        roa = type("ROA", (), {})()
        roa.name = type("Name", (), {"value": name})()
        window = type("Window", (), {})()
        window.checkbox = Mock()
        window.checkbox.IsChecked.return_value = True
        window.status_text = Mock()
        window.Layout = Mock()
        future = model.ProgressiveFuture(remaining_time=10)
        if done:
            future.set_result(None)
        entry = {
            "roa": roa,
            "project": "project",
            "window": window,
            "future": future,
            "pre_calib": [Calibrations.SEM_AUTOFOCUS],
            "suffix": "",
        }
        return entry, future

    def test_reacquire_precedes_requeued_roas_and_uses_unique_suffixes(self) -> None:
        """Queue selected acquired ROAs before kept work, even on repeated re-acquisition.

        :returns: None.
        """
        acquired, acquired_future = self._entry("acquired", done=True)
        planned, planned_future = self._entry("planned")
        self.controller._roa_entries.extend([acquired, planned])

        self.controller._apply_selection()

        self.assertEqual(
            [event[0] for event in self.batch_events],
            ["add", "add", "remove"],
        )
        self.assertEqual(
            [call.kwargs["name_suffix"]
             for call in self.controller._start_roa_future.call_args_list],
            ["_reacq1", ""],
        )
        self.assertIn(acquired_future, self.controller._superseded_futures)
        self.assertIn(planned_future, self.controller._superseded_futures)

        reacquired_entry = self.controller._roa_entries[-2]
        reacquired_entry["future"].set_result(None)
        self.batch_events.clear()
        self.controller._apply_selection()

        self.assertEqual(
            [call.kwargs["name_suffix"]
             for call in self.controller._start_roa_future.call_args_list[-2:]],
            ["_reacq2", ""],
        )
        self.assertEqual(
            [event[0] for event in self.batch_events],
            ["add", "add", "remove"],
        )

    def test_running_future_without_acq_started_is_pending(self) -> None:
        """Do not classify a queued future as the current ROA before run starts.

        :returns: None.
        """
        entry, future = self._entry("queued")
        future.set_running_or_notify_cancel()

        self.assertEqual(
            FastEMMultiBeamAcquiController._entry_state(entry), "pending"
        )
        future.acq_started = True
        self.assertEqual(
            FastEMMultiBeamAcquiController._entry_state(entry), "current"
        )

    def test_reacquire_only_remaining_completed_roa(self) -> None:
        """Keep a batch alive when its only selected ROA is re-acquired.

        :returns: None.
        """
        acquired, old_future = self._entry("only", done=True)
        self.controller._roa_entries.append(acquired)

        self.controller._apply_selection()

        self.assertEqual([event[0] for event in self.batch_events], ["add"])
        self.assertIn(old_future, self.controller._superseded_futures)
        self.assertEqual(self.controller._roa_entries[-1]["suffix"], "_reacq1")

    def test_restart_current_roa_uses_reacquisition_suffix(self) -> None:
        """Restart a selected current ROA under a new stored name.

        :returns: None.
        """
        current, current_future = self._entry("current")
        current_future.set_running_or_notify_cancel()
        current_future.acq_started = True
        self.controller._roa_entries.append(current)

        self.controller._apply_selection()

        self.assertEqual(
            [
                call.kwargs["name_suffix"]
                for call in self.controller._start_roa_future.call_args_list
            ],
            ["_reacq1"],
        )
        self.assertEqual(
            [event[0] for event in self.batch_events], ["add", "remove"]
        )
        self.assertIn(current_future, self.controller._superseded_futures)


class FastEMRoAPausedControlsTest(unittest.TestCase):
    """Verify hardware controls allowed during a paused ROA acquisition.

    :returns: None.
    """

    def test_setup_tab_allows_only_stage_move_optical_focus_and_stream(self) -> None:
        """Enable only supported setup actions during a ROA pause.

        :returns: None.
        """
        setup = FastEMSetupTab.__new__(FastEMSetupTab)
        setup.tab_data = SimpleNamespace(
            main=SimpleNamespace(is_acquiring=model.BooleanVA(True)),
            is_calibrating=model.BooleanVA(False),
        )
        setup.main_tab_data = SimpleNamespace(
            main=SimpleNamespace(
                is_acquisition_paused=model.BooleanVA(True),
                is_roa_acquisition=model.BooleanVA(True),
            ),
            viewports=model.ListVA(
                [SimpleNamespace(slol=SimpleNamespace(active=model.BooleanVA(False)))]
            ),
        )
        setup.active_scintillator_ctrl = Mock()
        setup.overview_acq_controller = SimpleNamespace(
            overview_acq_panel=Mock(),
            _contrast_ctrl=Mock(),
            _brightness_ctrl=Mock(),
            _dwell_time_ctrl=Mock(),
        )
        setup.calibration_controller = SimpleNamespace(calibration_panel=Mock())
        setup.sem_stream_cont = SimpleNamespace(
            enable=Mock(), stream_panel=SimpleNamespace(enable=Mock()), resume=Mock()
        )
        setup.btn_optical_autofocus = Mock()
        setup.btn_sem_autofocus = Mock()
        setup.btn_autobc = Mock()
        setup.btn_autostigmation = Mock()
        setup.btn_reference_stage = Mock()

        with patch("wx.CallAfter", side_effect=_call_after_immediately):
            setup._toggle_controls(True)

        self.assertTrue(setup.main_tab_data.viewports.value[0].slol.active.value)
        self.assertEqual(
            setup.btn_optical_autofocus.Enable.call_args_list[-1].args, (True,)
        )
        for button in (
            setup.btn_sem_autofocus,
            setup.btn_autobc,
            setup.btn_autostigmation,
            setup.btn_reference_stage,
        ):
            self.assertEqual(button.Enable.call_args_list[-1].args, (False,))
        setup.overview_acq_controller.overview_acq_panel.Enable.assert_called_once_with(
            False
        )
        setup.calibration_controller.calibration_panel.Enable.assert_called_once_with(
            False
        )
        setup.sem_stream_cont.enable.assert_called_once_with(True)
        setup.sem_stream_cont.stream_panel.enable.assert_called_once_with(True)
        setup.sem_stream_cont.resume.assert_called_once_with()

    def test_main_tab_enables_viewports_during_roa_pause(self) -> None:
        """Keep viewport interactions enabled only for a paused ROA acquisition.

        :returns: None.
        """
        main_tab = FastEMMainTab.__new__(FastEMMainTab)
        main_tab.tab_data_model = SimpleNamespace(
            main=SimpleNamespace(
                is_acquiring=model.BooleanVA(True),
                is_acquisition_paused=model.BooleanVA(True),
                is_roa_acquisition=model.BooleanVA(True),
            )
        )
        main_tab.panel = SimpleNamespace(pnl_vp_grid=Mock())
        main_tab.setup_tab = SimpleNamespace(button=Mock())
        main_tab.acquisition_tab = SimpleNamespace(button=Mock())

        with patch("wx.CallAfter", side_effect=_call_after_immediately):
            main_tab._on_is_acquiring(True)

        main_tab.panel.pnl_vp_grid.Enable.assert_called_once_with(True)


class FastEMMultiBeamPauseButtonTest(unittest.TestCase):
    """Verify multi-beam pause and resume button behavior.

    :returns: None.
    """

    def setUp(self) -> None:
        """Create a controller shell with the pause-related controls.

        :returns: None.
        """
        self.controller = FastEMMultiBeamAcquiController.__new__(
            FastEMMultiBeamAcquiController
        )
        self.controller._main_data_model = SimpleNamespace(
            is_optical_autofocus_running=model.BooleanVA(False),
            is_acquisition_paused=model.BooleanVA(False),
            is_roa_acquisition=model.BooleanVA(False),
        )
        self.controller.acq_future = Mock()
        self.controller.acq_future.can_pause = True
        self.controller.acq_future.done.return_value = False
        self.controller._is_paused = False
        self.controller.btn_pause_resume = Mock()
        self.controller.btn_cancel = Mock()
        self.controller.lbl_acqestimate = Mock()
        self.controller._show_status_icons = Mock()

    def test_pause_button_reports_failed_batch_pause(self) -> None:
        """Show a warning when the batch refuses a pause request.

        :returns: None.
        """
        with patch(
            "odemis.gui.cont.acquisition.fastem_acq.threading.Thread"
        ) as thread:
            self.controller.on_pause_resume(None)

        thread.assert_called_once()
        self.controller.btn_pause_resume.Enable.assert_called_once_with(False)
        self.controller.btn_pause_resume.SetLabel.assert_called_once_with("Pausing...")

        self.controller.acq_future.pause.return_value = False
        with patch("wx.CallAfter", side_effect=_call_after_immediately):
            with self.assertLogs(level="WARNING"):
                self.controller._do_pause()

        self.controller.lbl_acqestimate.SetLabel.assert_called_with(
            "Acquisition is still running; pause failed."
        )

    def test_resume_applies_selection_before_resuming_batch(self) -> None:
        """Apply paused selections and clear pause state before continuing.

        :returns: None.
        """
        self.controller._is_paused = True
        self.controller._main_data_model.is_acquisition_paused.value = True
        self.controller._main_data_model.is_roa_acquisition.value = True
        self.controller._apply_selection = Mock(return_value=True)
        self.controller._set_paused_checkboxes = Mock()

        self.controller.on_pause_resume(None)

        self.controller._apply_selection.assert_called_once_with()
        self.controller.acq_future.resume.assert_called_once_with()
        self.assertFalse(self.controller._is_paused)
        self.assertFalse(
            self.controller._main_data_model.is_acquisition_paused.value
        )
        self.assertFalse(self.controller._main_data_model.is_roa_acquisition.value)

    def test_optical_autofocus_blocks_resume(self) -> None:
        """Keep the acquisition paused while optical autofocus is active.

        :returns: None.
        """
        self.controller._is_paused = True
        self.controller._main_data_model.is_optical_autofocus_running.value = True
        self.controller._apply_selection = Mock()

        self.controller.on_pause_resume(None)

        self.controller._apply_selection.assert_not_called()
        self.controller.acq_future.resume.assert_not_called()


if __name__ == "__main__":
    unittest.main()
