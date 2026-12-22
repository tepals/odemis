# -*- coding: utf-8 -*-
"""
Created on 21 Dec 2026

@author: Thera Pals

Copyright © 2026 Thera Pals, Delmic

This file is part of Odemis.

Odemis is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License version 2 as published by the Free Software
Foundation.

Odemis is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
Odemis. If not, see http://www.gnu.org/licenses/.

Tests of the FAST-EM recipe, ROA file, recipe runner and toolbox (the tools called from Python).
The megafield acquisition and the calibrations need the ASM and XT simulators, so the runner tests replace
fastem.acquire() and align() by functions returning futures, and use simulated components for the rest.
"""
import json
import logging
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from odemis import model
from odemis.acq.align.fastem import Calibrations
from odemis.automation.audit import AuditLog
from odemis.automation.envelope import AutomationError, ErrorCode
from odemis.automation.fastem.recipe import load_recipe
from odemis.automation.fastem.roa_file import load_roa_file
from odemis.automation.fastem.runner import FastEMComponents, RecipeRunner
from odemis.automation.fastem.toolbox import FastEMToolbox
from odemis.automation.governor import GovernorHook
from odemis.automation.jobs import Job, JobManager, JobState
from odemis.driver import simsem, simulated

logging.getLogger().setLevel(logging.DEBUG)

EXAMPLES = Path(__file__).parent.parent / "fastem" / "examples"
RECIPE_PATH = EXAMPLES / "recipe-roa-autostig.yaml"
ROA_FILE = EXAMPLES / "example-roas.json"
FIELD_SIZE = (8 * 3.2e-6, 8 * 3.2e-6)

CONFIG_SEM = {"name": "sem", "role": "sem", "image": "simsem-fake-output.h5",
              "children": {"detector0": {"name": "sed", "role": "se-detector"},
                           "scanner": {"name": "scanner", "role": "e-beam"}}}


class TestRecipeAndROAFile(unittest.TestCase):
    """Loading the recipe and the ROA file saved by the GUI."""

    def test_load_roa_file(self):
        settings, roas = load_roa_file(ROA_FILE, "Project-1", FIELD_SIZE)
        self.assertEqual(settings.dwell_time, 1e-6)
        self.assertAlmostEqual(settings.pixel_size, 9.766e-9)
        self.assertEqual([r.slice_index.value for r in roas], [0, 1, 2])
        self.assertTrue(all(r.field_indices for r in roas))
        self.assertEqual(roas[0].scintillator, 5)

    def test_load_recipe(self):
        recipe = load_recipe(RECIPE_PATH)
        self.assertEqual(recipe.autostig_every, 2)
        self.assertEqual(recipe.roa_file, ROA_FILE.resolve())

    def test_invalid_recipe_names_field(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "recipe.yaml"
            path.write_text(f"recipe_version: 1\nname: x\nroa_file: {ROA_FILE}\nproject: Project-1\n"
                            "autostig_every: two\n")
            with self.assertRaises(AutomationError) as cm:
                load_recipe(path)
            self.assertEqual(cm.exception.code, ErrorCode.INVALID_INPUT)
            self.assertEqual(cm.exception.field, "autostig_every")

            path.write_text(f"recipe_version: 1\nname: x\nroa_file: {ROA_FILE}\nproject: Unknown\n")
            with self.assertRaises(AutomationError) as cm:
                load_recipe(path)
            self.assertEqual(cm.exception.field, "project")


class SimulatedFastEMTestCase(unittest.TestCase):
    """Base class: simulated components, and fake acquire() and align() which record their calls."""

    @classmethod
    def setUpClass(cls):
        if Calibrations.AUTOSTIGMATION.value is None:
            raise unittest.SkipTest("fastem_calibrations package not available")
        cls.sem = simsem.SimSEM(**CONFIG_SEM)
        cls.ebeam = next(c for c in cls.sem.children.value if c.role == "e-beam")
        cls.scan_stage = simulated.Stage("scan stage", "scan-stage", axes={"x", "y"},
                                         ranges={"x": (-0.1, 0.1), "y": (-0.1, 0.1)})
        cls.scan_stage.updateMetadata({model.MD_ROTATION_COR: 0.0})
        cls.stage = simulated.Stage("stage", "stage", axes={"x", "y"})
        # The scanner of the SEM simulator stands in for the multibeam scanner (pixel size, resolution, dwell time)
        cls.comps = FastEMComponents(ebeam=cls.ebeam, multibeam=cls.ebeam, descanner=None, mppc=None,
                                     stage=cls.stage, scan_stage=cls.scan_stage, ccd=None, beamshift=None,
                                     lens=None, sed=None, ebeam_focus=None)

    @classmethod
    def tearDownClass(cls):
        cls.sem.terminate()
        cls.scan_stage.terminate()
        cls.stage.terminate()

    def setUp(self):
        self.calls: List[Tuple[str, int]] = []
        self.pending: Dict[int, model.ProgressiveFuture] = {}
        self.fail_autostig = False
        self.block_roa = None  # index of the ROA whose acquisition never ends by itself

    def _fake_acquire(self, roa, *args: Any, **kwargs: Any) -> model.ProgressiveFuture:
        """Returns a finished future with one entry per field, or a pending one for self.block_roa."""
        self.calls.append(("acquire", roa.index))
        f = model.ProgressiveFuture()
        if roa.index == self.block_roa:
            self.pending[roa.index] = f
            f.set_running_or_notify_cancel()
            f.task_canceller = lambda fut: True
        else:
            f.set_result(({idx: None for idx in roa.field_indices}, None))
        return f

    def _fake_align(self, *args: Any, calibrations: List[Calibrations], **kwargs: Any) -> model.ProgressiveFuture:
        """Records the call, and returns a finished (or failed) future."""
        self.calls.append(("autostig", self.calls[-1][1] + 1 if self.calls else 0))
        f = model.ProgressiveFuture()
        if self.fail_autostig:
            f.set_exception(ValueError("no signal"))
        else:
            f.set_result(None)
        return f

    def _start(self) -> Tuple[JobManager, Job]:
        recipe = load_recipe(RECIPE_PATH)
        runner = RecipeRunner(self.comps, recipe, GovernorHook(), acquire_fn=self._fake_acquire,
                              align_fn=self._fake_align)
        manager = JobManager()
        job = manager.start(Job("run_recipe", {}), runner.run)
        return manager, job

    def _make_toolbox(self, audit_path: Path, client: str = "python") -> FastEMToolbox:
        """Create a toolbox on the simulated components, with the fake acquire() and align()."""
        audit = AuditLog(audit_path)
        return FastEMToolbox(self.comps, JobManager(audit), GovernorHook(), audit, acquire_fn=self._fake_acquire,
                             align_fn=self._fake_align, client=client)


class TestRecipeRunner(SimulatedFastEMTestCase):
    """Order of the steps, cancellation and failure handling of the recipe runner."""

    def test_autostig_every_2_roas(self):
        manager, job = self._start()
        self.assertTrue(job.done.wait(10))

        self.assertEqual(job.state, JobState.SUCCEEDED)
        self.assertEqual(self.calls, [("autostig", 0), ("acquire", 0), ("acquire", 1),
                                      ("autostig", 2), ("acquire", 2)])
        self.assertTrue(job.success["met"])
        self.assertEqual(self.ebeam.dwellTime.value, 1e-6)

    def test_cancel_during_roa(self):
        self.block_roa = 1
        manager, job = self._start()
        while ("acquire", 1) not in self.calls:
            time.sleep(0.01)

        manager.cancel(job.id, timeout=10)

        self.assertEqual(job.state, JobState.CANCELLED)
        self.assertNotIn(("acquire", 2), self.calls)

    def test_autostig_failure_continues(self):
        self.fail_autostig = True
        manager, job = self._start()
        self.assertTrue(job.done.wait(10))

        self.assertEqual(job.state, JobState.SUCCEEDED)
        self.assertEqual([c for c in self.calls if c[0] == "acquire"], [("acquire", 0), ("acquire", 1),
                                                                        ("acquire", 2)])
        self.assertEqual([a["status"] for a in job.result["autostigmation"]], ["failed", "failed"])

    def test_second_job_is_busy(self):
        self.block_roa = 0
        manager, job = self._start()
        with self.assertRaises(AutomationError) as cm:
            manager.start(Job("run_recipe", {}), lambda j: None)
        self.assertEqual(cm.exception.code, ErrorCode.BUSY)
        manager.cancel(job.id, timeout=10)



class TestFastEMToolbox(SimulatedFastEMTestCase):
    """The tools called directly from Python."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.audit_path = Path(tmp.name) / "audit.jsonl"
        self.toolbox = self._make_toolbox(self.audit_path)

    def _audit(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in self.audit_path.read_text().splitlines()]

    def test_run_recipe_from_python(self):
        recipe_id = self.toolbox.load_recipe(str(RECIPE_PATH)).result["recipe_id"]
        job_id = self.toolbox.run_recipe(recipe_id).job_id
        env = self.toolbox.wait_job(job_id, timeout_s=10)

        self.assertEqual(env.status, "succeeded")
        self.assertEqual(env.product, "fastem")
        tools = [(r["name"], r["client"]) for r in self._audit() if r["kind"] == "tool"]
        self.assertEqual(tools, [("load_recipe", "python"), ("run_recipe", "python"), ("wait_job", "python")])

    def test_error_raises_and_is_audited(self):
        with self.assertRaises(AutomationError) as cm:
            self.toolbox.run_recipe("r-unknown")

        self.assertEqual(cm.exception.field, "recipe_id")
        self.assertEqual(self._audit()[-1]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
