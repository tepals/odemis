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

The FAST-EM capabilities of the automation API (proof of concept): system state, recipes and stop.
Each method returns a ResultEnvelope, or raises AutomationError.
"""
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from odemis import model
from odemis.acq import fastem
from odemis.acq.align.fastem import Calibrations, align
from odemis.automation.audit import AuditLog
from odemis.automation.envelope import AutomationError, ErrorCode, ResultEnvelope, Status
from odemis.automation.fastem import PRODUCT
from odemis.automation.fastem.recipe import Recipe, load_recipe
from odemis.automation.fastem.roa_file import load_roa_file
from odemis.automation.fastem.runner import FastEMComponents, RecipeRunner, is_autostig_before
from odemis.automation.governor import GovernorHook
from odemis.automation.jobs import Job, JobManager

DEFAULT_AUTOSTIG_TIME = 90  # s, used when the calibration cannot estimate its own duration


class FastEMCapabilities:
    """
    The FAST-EM tools, independent of the MCP transport.
    """

    def __init__(self, components: FastEMComponents, jobs: JobManager, governor: GovernorHook,
                 audit: Optional[AuditLog] = None, settings_obs: Optional[Any] = None,
                 storage_path: Path = Path.home(),
                 acquire_fn: Callable[..., model.ProgressiveFuture] = fastem.acquire,
                 align_fn: Callable[..., model.ProgressiveFuture] = align) -> None:
        """
        :param components: The microscope components.
        :param jobs: The job manager.
        :param governor: The governor, asked before every hardware action.
        :param audit: The audit log, for the job steps.
        :param settings_obs: (SettingsObserver or None) Settings to store as megafield metadata.
        :param storage_path: A folder on the local storage, to report the free space.
        :param acquire_fn: The function starting an ROA acquisition (fastem.acquire).
        :param align_fn: The function starting calibrations (align.fastem.align).
        """
        self._comps = components
        self._jobs = jobs
        self._governor = governor
        self._audit = audit
        self._settings_obs = settings_obs
        self._storage_path = storage_path
        self._acquire = acquire_fn
        self._align = align_fn
        self._recipes: Dict[str, Recipe] = {}

    def get_system_state(self) -> ResultEnvelope:
        """
        Report what the system is doing. Values which cannot be read are reported as None.

        :returns: The envelope, with the state in "result".
        """
        comps = self._comps
        warnings: List[str] = []

        def read(name: str, fn: Callable[[], Any]) -> Any:
            try:
                return fn()
            except Exception as err:
                warnings.append(f"Cannot read {name}: {err}")
                return None

        stage_pos = read("stage position", lambda: {a: p * 1e3 for a, p in comps.stage.position.value.items()})
        hv = read("high voltage", lambda: comps.ebeam.accelVoltage.value / 1e3)
        blanked = read("blanker", lambda: comps.ebeam.blanker.value)
        dwell = read("multibeam dwell time", lambda: comps.multibeam.dwellTime.value)
        pxs = read("multibeam pixel size", lambda: comps.multibeam.pixelSize.value[0])
        free_gb = read("free storage", lambda: shutil.disk_usage(self._storage_path).free / 1e9)
        active = self._jobs.active
        result = {
            "stage_position_mm": stage_pos,
            "hv_kv": hv,
            "beam_blanked": blanked,
            "beam_mode": "multi",
            "multibeam_dwell_time_s": dwell,
            "multibeam_pixel_size_m": pxs,
            "free_storage_gb": round(free_gb, 1) if free_gb is not None else None,
            "storage_path": str(self._storage_path),
            "active_job": {"job_id": active.id, "kind": active.kind, "state": active.state.value}
            if active else None,
            "governor_status": self._governor.status,
            "autostigmation_available": Calibrations.AUTOSTIGMATION.value is not None,
            "loaded_recipes": {rid: r.name for rid, r in self._recipes.items()},
        }
        return ResultEnvelope(status=Status.SUCCEEDED, product=PRODUCT, result=result, warnings=warnings)

    def load_recipe(self, path: str) -> ResultEnvelope:
        """
        Load and validate a recipe, and estimate its duration. Does not access the hardware.

        :param path: The recipe file (YAML).
        :returns: The envelope, with the recipe handle, the ROAs, field count and estimated duration.
        :raises AutomationError: INVALID_INPUT if the recipe or ROA file is invalid.
        """
        recipe = load_recipe(Path(path))
        comps = self._comps
        settings, roas = load_roa_file(recipe.roa_file, recipe.project, comps.field_size(),
                                       recipe.sample_carrier, comps.mppc)
        warnings = []
        dwell_time = settings.dwell_time if settings.dwell_time is not None else comps.multibeam.dwellTime.value
        try:
            autostig_t = Calibrations.AUTOSTIGMATION.value.estimate_calibration_time()
        except Exception:
            autostig_t = DEFAULT_AUTOSTIG_TIME

        roa_info = []
        total_t = 0.0
        for n, roa in enumerate(roas):
            try:
                roa_t = roa.estimate_acquisition_time(dwell_time)
            except Exception as err:
                warnings.append(f"Cannot estimate the duration of ROA {roa.index}: {err}")
                roa_t = None
            autostig = is_autostig_before(n, recipe.autostig_every)
            info = {"index": roa.index, "name": roa.name.value, "slice_index": roa.slice_index.value,
                    "scintillator": roa.scintillator, "centre_m": roa.position,
                    "fields": len(roa.field_indices), "estimated_duration_s": roa_t,
                    "autostigmation_before": autostig}
            if autostig:
                info["autostigmation_position_m"] = fastem.get_calibration_position(roa, comps.multibeam,
                                                                                    comps.scan_stage)
                total_t += autostig_t
            total_t += roa_t or 0
            roa_info.append(info)

        recipe_id = f"r-{uuid.uuid4().hex[:8]}"
        self._recipes[recipe_id] = recipe
        result = {
            "recipe_id": recipe_id,
            "recipe": recipe.to_dict(),
            "project_settings": settings.raw,
            "roa_count": len(roas),
            "field_count": sum(r["fields"] for r in roa_info),
            "estimated_duration_s": round(total_t, 1),
            "roas": roa_info,
        }
        return ResultEnvelope(status=Status.SUCCEEDED, product=PRODUCT, result=result,
                              success={"criterion": "0 validation errors", "met": True},
                              defaults_applied=recipe.defaults_applied, warnings=warnings)

    def run_recipe(self, recipe_id: str) -> ResultEnvelope:
        """
        Start running a loaded recipe as a job. Returns at once.

        :param recipe_id: The handle returned by load_recipe.
        :returns: The envelope, with status accepted and the job ID.
        :raises AutomationError: INVALID_INPUT if the recipe is unknown, BUSY if a job runs.
        """
        try:
            recipe = self._recipes[recipe_id]
        except KeyError:
            raise AutomationError(ErrorCode.INVALID_INPUT, f"Unknown recipe {recipe_id}, call load_recipe first",
                                  field="recipe_id")
        runner = RecipeRunner(self._comps, recipe, self._governor, self._audit, self._settings_obs,
                              acquire_fn=self._acquire, align_fn=self._align)
        job = Job("run_recipe", {"recipe_id": recipe_id, "path": str(recipe.path)})
        self._jobs.start(job, runner.run)
        return ResultEnvelope(status=Status.ACCEPTED, product=PRODUCT, job_id=job.id,
                              result={"job_id": job.id, "recipe": recipe.to_dict()})

    def stop_all(self) -> ResultEnvelope:
        """
        Stop all motion, scanning and acquisition now: cancel the active job without waiting for it, stop the
        stages and blank the beam.

        :returns: The envelope, with the components stopped and the job cancelled.
        """
        comps = self._comps
        job = self._jobs.active
        if job:
            job.cancel()
        stopped = []
        warnings = []
        for name, action in (("stage", lambda: comps.stage.stop()),
                             ("scan-stage", lambda: comps.scan_stage.stop()),
                             ("e-beam blanker", lambda: setattr(comps.ebeam.blanker, "value", True))):
            try:
                action()
                stopped.append(name)
            except Exception as err:
                logging.exception("Failed to stop %s", name)
                warnings.append(f"Failed to stop {name}: {err}")
        return ResultEnvelope(status=Status.SUCCEEDED if not warnings else Status.FAILED, product=PRODUCT,
                              result={"components_stopped": stopped, "jobs_cancelled": [job.id] if job else []},
                              warnings=warnings)
