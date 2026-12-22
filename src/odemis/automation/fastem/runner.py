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

The FAST-EM recipe runner: acquires the ROAs of a recipe one after the other, and runs autostigmation
next to every Nth ROA, before acquiring it.
"""
import logging
import os
import time
from concurrent.futures import CancelledError
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Optional, Tuple

from odemis import model
from odemis.acq import fastem
from odemis.acq.align.fastem import Calibrations, align
from odemis.automation.audit import AuditLog
from odemis.automation.envelope import AutomationError, ErrorCode, Status
from odemis.automation.fastem.recipe import Recipe
from odemis.automation.fastem.roa_file import HeadlessROA, ProjectSettings, load_roa_file
from odemis.automation.governor import GovernorHook
from odemis.automation.jobs import Job

PIXEL_SIZE_TOLERANCE = 0.01  # relative difference above which a pixel size mismatch is reported
PROGRESS_PERIOD = 2  # s, how often the field progress is updated during an ROA acquisition


@dataclass
class FastEMComponents:
    """
    The Odemis components used by the FAST-EM capabilities.
    """
    ebeam: model.Emitter
    multibeam: model.Emitter
    descanner: model.Emitter
    mppc: model.Detector
    stage: model.Actuator
    scan_stage: model.Actuator
    ccd: model.DigitalCamera
    beamshift: model.HwComponent
    lens: model.HwComponent
    sed: model.Detector
    ebeam_focus: model.Actuator

    # Attribute name -> role
    ROLES = {
        "ebeam": "e-beam",
        "multibeam": "multibeam",
        "descanner": "descanner",
        "mppc": "mppc",
        "stage": "stage",
        "scan_stage": "scan-stage",
        "ccd": "diagnostic-ccd",
        "beamshift": "ebeam-shift",
        "lens": "lens",
        "sed": "se-detector",
        "ebeam_focus": "ebeam-focus",
    }

    @classmethod
    def from_model(cls) -> "FastEMComponents":
        """
        Look up the components in the running back-end.

        :returns: The components.
        :raises AutomationError: PRECONDITION_FAILED if a component is missing.
        """
        comps = {}
        missing = []
        for attr, role in cls.ROLES.items():
            try:
                comps[attr] = model.getComponent(role=role)
            except LookupError:
                missing.append(role)
        if missing:
            raise AutomationError(ErrorCode.PRECONDITION_FAILED,
                                  f"Not a FAST-EM microscope, missing components with role: {', '.join(missing)}")
        return cls(**comps)

    def all(self) -> List[model.HwComponent]:
        """
        :returns: All the components.
        """
        return [getattr(self, f.name) for f in fields(self)]

    def field_size(self) -> Tuple[float, float]:
        """
        :returns: The current size (x, y) of a single multibeam field image, in m.
        """
        pxs = self.multibeam.pixelSize.value
        res = self.multibeam.resolution.value
        return res[0] * pxs[0], res[1] * pxs[1]


def is_autostig_before(roa_number: int, autostig_every: int) -> bool:
    """
    :param roa_number: The position of the ROA in the recipe, starting at 0.
    :param autostig_every: Run autostigmation every so many ROAs. 0 means never.
    :returns: True if autostigmation should run before this ROA.
    """
    return autostig_every > 0 and roa_number % autostig_every == 0


class RecipeRunner:
    """
    Runs a FAST-EM ROA acquisition recipe as a job.
    """

    def __init__(self, components: FastEMComponents, recipe: Recipe, governor: GovernorHook,
                 audit: Optional[AuditLog] = None, settings_obs: Optional[Any] = None,
                 acquire_fn: Callable[..., model.ProgressiveFuture] = fastem.acquire,
                 align_fn: Callable[..., model.ProgressiveFuture] = align) -> None:
        """
        :param components: The microscope components.
        :param recipe: The recipe to run.
        :param governor: The governor, asked before every hardware action.
        :param audit: Where to record each step, if not None.
        :param settings_obs: (SettingsObserver or None) Settings to store as megafield metadata.
        :param acquire_fn: The function starting an ROA acquisition, with the signature of fastem.acquire().
        :param align_fn: The function starting calibrations, with the signature of align.fastem.align().
        """
        self._comps = components
        self._recipe = recipe
        self._governor = governor
        self._audit = audit
        self._settings_obs = settings_obs
        self._acquire = acquire_fn
        self._align = align_fn

    def run(self, job: Job) -> None:
        """
        Run the recipe. To be passed as target to JobManager.start().

        :param job: The job, which receives the progress, steps and result.
        :raises CancelledError: If the job was cancelled.
        :raises AutomationError: If the recipe cannot start or an ROA fails with stop_on_roa_failure.
        """
        recipe = self._recipe
        job.defaults_applied.update(recipe.defaults_applied)
        if recipe.autostig_every > 0 and Calibrations.AUTOSTIGMATION.value is None:
            raise AutomationError(ErrorCode.PRECONDITION_FAILED,
                                  "The fastem_calibrations package is missing, cannot run autostigmation")

        settings, roas = load_roa_file(recipe.roa_file, recipe.project, self._comps.field_size(),
                                       recipe.sample_carrier, self._comps.mppc)
        dwell_time = self._apply_settings(job, settings)

        fields_total = sum(len(r.field_indices) for r in roas)
        job.update_progress(roas_total=len(roas), roas_done=0, fields_total=fields_total, fields_done=0,
                            current_step=None)
        roa_results: List[Dict[str, Any]] = []
        autostig_results: List[Dict[str, Any]] = []
        job.result.update({"recipe": recipe.to_dict(), "roas": roa_results, "autostigmation": autostig_results})
        logging.info("[job %s] Recipe %s: %d ROAs, %d fields, autostigmation every %d ROAs",
                     job.id, recipe.name, len(roas), fields_total, recipe.autostig_every)
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            job.add_warning("No control lock: do not start acquisitions or live streams in the GUI during the run")

        try:
            for n, roa in enumerate(roas):
                job.check_cancelled()
                if is_autostig_before(n, recipe.autostig_every):
                    autostig_results.append(self._run_autostigmation(job, roa))
                job.check_cancelled()
                roa_result = self._acquire_roa(job, roa, dwell_time)
                roa_results.append(roa_result)
                job.update_progress(roas_done=n + 1,
                                    fields_done=sum(r["fields_acquired"] for r in roa_results))
                if roa_result["status"] != Status.SUCCEEDED.value and recipe.stop_on_roa_failure:
                    raise AutomationError(ErrorCode.HARDWARE_FAULT,
                                          f"ROA {roa.index} failed, recipe stopped (stop_on_roa_failure)")
        finally:
            job.update_progress(current_step=None)
            job.set_current_future(None)
            try:
                self._comps.ebeam.blanker.value = True
            except Exception:
                logging.exception("[job %s] Failed to blank the beam", job.id)

        n_ok = sum(1 for r in roa_results if r["fields_acquired"] == r["fields_total"])
        job.success = {"criterion": "for every ROA: fields_acquired == fields_total",
                       "met": n_ok == len(roas),
                       "value": f"{n_ok}/{len(roas)} ROAs complete"}

    def _apply_settings(self, job: Job, settings: ProjectSettings) -> Optional[float]:
        """
        Apply the project settings which the proof of concept supports: only the multibeam dwell time.
        Report a mismatch of pixel size.

        :param job: The job.
        :param settings: The project settings.
        :returns: The dwell time used, in s, or None to use the current one.
        """
        multibeam = self._comps.multibeam
        applied: Dict[str, Any] = {}
        if settings.dwell_time is not None:
            self._governor.require("set_dwell_time", {"dwell_time": settings.dwell_time})
            multibeam.dwellTime.value = settings.dwell_time
            applied["multibeam_dwell_time"] = multibeam.dwellTime.value
        else:
            job.add_warning(f"No multi-beam dwell time in the project, using {multibeam.dwellTime.value} s")

        current_pxs = multibeam.pixelSize.value[0]
        applied["pixel_size"] = current_pxs
        if settings.pixel_size and abs(settings.pixel_size - current_pxs) > PIXEL_SIZE_TOLERANCE * current_pxs:
            job.add_warning(f"Pixel size in the project ({settings.pixel_size:.4g} m) differs from the multibeam "
                            f"pixel size ({current_pxs:.4g} m), which is used")
        job.result["settings_applied"] = applied
        return settings.dwell_time

    def _record_step(self, job: Job, step: Dict[str, Any], inputs: Dict[str, Any],
                     governor: Optional[Dict[str, Any]] = None) -> None:
        """
        Write a finished step to the audit log.

        :param job: The job.
        :param step: The step record.
        :param inputs: The inputs of the step.
        :param governor: The governor decision.
        """
        if self._audit:
            self._audit.record("step", step["kind"], inputs, step["status"], step["end"] - step["start"],
                               job_id=job.id, governor=governor, error=step.get("error"))

    def _run_autostigmation(self, job: Job, roa: HeadlessROA) -> Dict[str, Any]:
        """
        Move next to the ROA (one field left of its top-left field) and run autostigmation there.
        A failure is reported as a warning, and does not stop the recipe.

        :param job: The job.
        :param roa: The ROA which will be acquired next.
        :returns: The result of the step.
        :raises CancelledError: If the job was cancelled.
        """
        comps = self._comps
        pos = fastem.get_calibration_position(roa, comps.multibeam, comps.scan_stage)
        inputs = {"roa_index": roa.index, "scan_stage_position": pos}
        step = job.add_step("autostigmation", **inputs)
        job.update_progress(current_step=f"autostigmation before ROA {roa.index}")
        governor = None
        stig_before = getattr(comps.ebeam, "beamStigmator", None)
        stig_before = stig_before.value if stig_before is not None else None
        try:
            governor = self._governor.require("move", {"component": "scan-stage", "x": pos[0], "y": pos[1]})
            f = comps.scan_stage.moveAbs({"x": pos[0], "y": pos[1]})
            job.set_current_future(f)
            f.result()

            governor = self._governor.require("autostigmation", {"roa_index": roa.index})
            logging.info("[job %s] Running autostigmation at %s, before ROA %d", job.id, pos, roa.index)
            f = self._align(comps.ebeam, comps.multibeam, comps.descanner, comps.mppc, comps.stage, comps.ccd,
                            comps.beamshift, None, comps.sed, comps.ebeam_focus,
                            calibrations=[Calibrations.AUTOSTIGMATION])
            job.set_current_future(f)
            f.result()
            status = Status.SUCCEEDED
            error = None
        except CancelledError:
            job.end_step(step, Status.CANCELLED)
            self._record_step(job, step, inputs, governor.to_dict() if governor else None)
            raise
        except Exception as err:
            status = Status.FAILED
            error = {"code": ErrorCode.NOT_CONVERGED.value, "message": str(err)}
            job.add_warning(f"Autostigmation before ROA {roa.index} failed: {err}")
        finally:
            job.set_current_future(None)

        stig_after = getattr(comps.ebeam, "beamStigmator", None)
        stig_after = stig_after.value if stig_after is not None else None
        job.end_step(step, status, stigmator_before=stig_before, stigmator_after=stig_after, error=error)
        self._record_step(job, step, inputs, governor.to_dict() if governor else None)
        return {"roa_index": roa.index, "status": status.value, "stigmator_before": stig_before,
                "stigmator_after": stig_after, "error": error}

    @staticmethod
    def _wait_with_progress(job: Job, f: model.ProgressiveFuture, fields_done_before: int,
                            n_fields: int) -> Any:
        """
        Wait for an ROA acquisition, and update the job progress meanwhile. The acquisition does not report
        progress per field, so the number of fields done is estimated from its expected start and end times.

        :param job: The job.
        :param f: The acquisition future.
        :param fields_done_before: The number of fields done in the previous ROAs.
        :param n_fields: The number of fields of this ROA.
        :returns: The result of the future.
        :raises CancelledError: If the acquisition was cancelled.
        :raises Exception: Any exception of the acquisition.
        """
        while True:
            try:
                return f.result(timeout=PROGRESS_PERIOD)
            except FutureTimeoutError:
                try:
                    elapsed, remaining = f.get_progress()
                except AttributeError:  # not a ProgressiveFuture
                    continue
                if elapsed + remaining > 0:
                    frac = min(elapsed / (elapsed + remaining), 0.99)
                    job.update_progress(fields_done=fields_done_before + int(frac * n_fields))

    def _acquire_roa(self, job: Job, roa: HeadlessROA, dwell_time: Optional[float]) -> Dict[str, Any]:
        """
        Acquire one ROA as a megafield. A failure is reported in the result, and does not raise.

        :param job: The job.
        :param roa: The ROA to acquire.
        :param dwell_time: The acquisition dwell time in s, or None for the current one.
        :returns: The result of the ROA: dataset path, field counts and status.
        :raises CancelledError: If the job was cancelled.
        """
        comps = self._comps
        recipe = self._recipe
        n_fields = len(roa.field_indices)
        dataset_path = "/".join((recipe.username, recipe.project, roa.name.value))
        inputs = {"roa_index": roa.index, "name": roa.name.value, "slice_index": roa.slice_index.value,
                  "fields_total": n_fields, "dwell_time": dwell_time}
        step = job.add_step("acquire_roa", **inputs)
        job.update_progress(current_step=f"acquire ROA {roa.index}")
        fields_done_before = job.progress.get("fields_done", 0)
        governor = self._governor.require("acquire_roa", inputs)
        t_start = time.time()

        logging.info("[job %s] Acquiring ROA %d (%s, slice %d), %d fields",
                     job.id, roa.index, roa.name.value, roa.slice_index.value, n_fields)
        error = None
        fields_acquired = 0
        try:
            f = self._acquire(roa, recipe.project, recipe.username, comps.ebeam, comps.multibeam,
                              comps.descanner, comps.mppc, comps.stage, comps.scan_stage, comps.ccd,
                              comps.beamshift, comps.lens, comps.sed, comps.ebeam_focus,
                              pre_calibrations=None, settings_obs=self._settings_obs, blank_beam=True,
                              stop_acq_on_failure=True, acq_dwell_time=dwell_time)
            job.set_current_future(f)
            data, exc = self._wait_with_progress(job, f, fields_done_before, n_fields)
            fields_acquired = len(data)
            if exc is not None:
                error = {"code": ErrorCode.HARDWARE_FAULT.value, "message": str(exc)}
        except CancelledError:
            job.end_step(step, Status.CANCELLED)
            self._record_step(job, step, inputs, governor.to_dict())
            raise
        except Exception as err:
            logging.exception("[job %s] Acquisition of ROA %d failed", job.id, roa.index)
            error = {"code": ErrorCode.HARDWARE_FAULT.value, "message": str(err)}
        finally:
            job.set_current_future(None)

        status = Status.SUCCEEDED if error is None and fields_acquired >= n_fields else Status.FAILED
        if status != Status.SUCCEEDED:
            job.add_warning(f"ROA {roa.index} incomplete: {fields_acquired}/{n_fields} fields"
                            + (f", {error['message']}" if error else ""))
        duration = time.time() - t_start
        job.end_step(step, status, fields_acquired=fields_acquired, dataset_path=dataset_path, error=error)
        self._record_step(job, step, inputs, governor.to_dict())
        return {"roa_index": roa.index, "name": roa.name.value, "slice_index": roa.slice_index.value,
                "dataset_path": dataset_path, "fields_total": n_fields,
                "fields_acquired": min(fields_acquired, n_fields), "status": status.value,
                "duration_s": round(duration, 1), "error": error}
