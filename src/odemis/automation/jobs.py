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

Jobs: long-running actions of the automation API, run in their own thread, with progress and cancellation.
At most one job runs at a time, because a job holds the hardware.
"""
import copy
import logging
import threading
import time
import uuid
from concurrent.futures import CancelledError, Future
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from odemis.automation.audit import AuditLog
from odemis.automation.envelope import AutomationError, ErrorCode, ResultEnvelope, Status

JOB_RETENTION_S = 24 * 3600  # how long a finished job stays available (FR-6)


class JobState(str, Enum):
    """
    The state of a job.
    """
    ACCEPTED = "accepted"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINAL_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}


class Job:
    """
    A long-running action. The function running the job fills in the progress, steps and result.
    All public methods are thread-safe.
    """

    def __init__(self, kind: str, inputs: Dict[str, Any]) -> None:
        """
        :param kind: The kind of job, for example "run_recipe".
        :param inputs: The inputs of the job, for reporting.
        """
        self.id = f"j-{uuid.uuid4().hex[:8]}"
        self.kind = kind
        self.inputs = inputs
        self.state = JobState.ACCEPTED
        self.created = time.time()
        self.started: Optional[float] = None
        self.ended: Optional[float] = None
        self.progress: Dict[str, Any] = {}
        self.steps: List[Dict[str, Any]] = []
        self.result: Dict[str, Any] = {}
        self.success: Optional[Dict[str, Any]] = None
        self.defaults_applied: Dict[str, Any] = {}
        self.warnings: List[str] = []
        self.error: Optional[Dict[str, Any]] = None
        self.done = threading.Event()  # set when the job has ended
        self._lock = threading.RLock()
        self._cancel_requested = threading.Event()
        self._current_future: Optional[Future] = None

    @property
    def cancel_requested(self) -> bool:
        """
        :returns: True if the job was asked to cancel.
        """
        return self._cancel_requested.is_set()

    def check_cancelled(self) -> None:
        """
        To be called by the job function between steps.

        :raises CancelledError: If the job was asked to cancel.
        """
        if self._cancel_requested.is_set():
            raise CancelledError()

    def set_current_future(self, future: Optional[Future]) -> None:
        """
        Register the Odemis future of the step running now, so that cancel() can cancel it.
        If the job was already asked to cancel, the future is cancelled at once.

        :param future: The future, or None when no step is running.
        """
        with self._lock:
            self._current_future = future
        if future is not None and self._cancel_requested.is_set():
            future.cancel()

    def cancel(self) -> None:
        """
        Ask the job to cancel: cancel the current future, and stop before the next step. Does not wait.
        """
        self._cancel_requested.set()
        with self._lock:
            future = self._current_future
        if future is not None and not future.done():
            logging.info("[job %s] Cancelling current step", self.id)
            future.cancel()

    def add_step(self, kind: str, **info: Any) -> Dict[str, Any]:
        """
        Record the start of a step.

        :param kind: The kind of step, for example "autostigmation" or "acquire_roa".
        :param info: Extra information to store with the step.
        :returns: The step record, to pass to end_step().
        """
        step = {"kind": kind, "status": Status.RUNNING.value, "start": time.time(), "end": None,
                "warnings": [], **info}
        with self._lock:
            self.steps.append(step)
        return step

    def end_step(self, step: Dict[str, Any], status: Status, **info: Any) -> None:
        """
        Record the end of a step.

        :param step: The step record returned by add_step().
        :param status: The final status of the step.
        :param info: Extra information to store with the step.
        """
        with self._lock:
            step.update(info)
            step["status"] = Status(status).value
            step["end"] = time.time()

    def update_progress(self, **progress: Any) -> None:
        """
        Update the progress of the job.

        :param progress: The progress values to set, for example roas_done=1.
        """
        with self._lock:
            self.progress.update(progress)

    def add_warning(self, warning: str) -> None:
        """
        :param warning: A warning to report in the job result.
        """
        logging.warning("[job %s] %s", self.id, warning)
        with self._lock:
            self.warnings.append(warning)

    def to_dict(self) -> Dict[str, Any]:
        """
        :returns: A snapshot of the job state, progress, steps and result.
        """
        with self._lock:
            return copy.deepcopy({
                "job_id": self.id,
                "kind": self.kind,
                "state": self.state.value,
                "inputs": self.inputs,
                "created": self.created,
                "started": self.started,
                "ended": self.ended,
                "progress": self.progress,
                "steps": self.steps,
                "result": self.result,
            })

    def to_envelope(self, product: str = "") -> ResultEnvelope:
        """
        :param product: The product name.
        :returns: The job state as a result envelope. While the job runs, the result holds the progress.
        """
        with self._lock:
            start = self.started or self.created
            duration = (self.ended or time.time()) - start
            return ResultEnvelope(
                status=Status(self.state.value),
                product=product,
                result=self.to_dict(),
                success=copy.deepcopy(self.success),
                defaults_applied=copy.deepcopy(self.defaults_applied),
                duration_s=duration,
                warnings=list(self.warnings),
                job_id=self.id,
                error=copy.deepcopy(self.error),
            )


class JobManager:
    """
    Runs jobs, one at a time, and keeps finished jobs for JOB_RETENTION_S.
    """

    def __init__(self, audit: Optional[AuditLog] = None) -> None:
        """
        :param audit: Where to record the end of each job, if not None.
        """
        self._audit = audit
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    @property
    def active(self) -> Optional[Job]:
        """
        :returns: The job which is accepted or running, if any.
        """
        with self._lock:
            for job in self._jobs.values():
                if job.state not in FINAL_STATES:
                    return job
        return None

    def start(self, job: Job, target: Callable[[Job], None]) -> Job:
        """
        Start a job in its own thread.

        :param job: The job to start.
        :param target: The function running the job. It fills in job.result and job.success, raises
            CancelledError when cancelled, and AutomationError (or any exception) when it fails.
        :returns: The job.
        :raises AutomationError: BUSY if another job is running (nothing is queued).
        """
        with self._lock:
            self._purge()
            for other in self._jobs.values():
                if other.state not in FINAL_STATES:
                    raise AutomationError(ErrorCode.BUSY, f"Job {other.id} ({other.kind}) holds the hardware")
            self._jobs[job.id] = job

        thread = threading.Thread(target=self._run, args=(job, target), name=f"Job {job.id}", daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> Job:
        """
        :param job_id: The job ID.
        :returns: The job.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        with self._lock:
            self._purge()
            try:
                return self._jobs[job_id]
            except KeyError:
                raise AutomationError(ErrorCode.INVALID_INPUT, f"Unknown job {job_id}", field="job_id")

    def cancel(self, job_id: str, timeout: float = 30) -> Job:
        """
        Cancel a job, and wait for it to end.

        :param job_id: The job ID.
        :param timeout: The maximum time to wait for the job to end, in s.
        :returns: The job. Its state is not final if it did not end within the timeout.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        job = self.get(job_id)
        if job.state not in FINAL_STATES:
            logging.info("[job %s] Cancel requested", job.id)
            job.cancel()
            if not job.done.wait(timeout):
                job.add_warning(f"Job did not end within {timeout} s after cancel")
        return job

    def _purge(self) -> None:
        """
        Forget the jobs which ended more than JOB_RETENTION_S ago. Must be called with the lock held.
        """
        now = time.time()
        for job_id in [jid for jid, j in self._jobs.items()
                       if j.ended is not None and now - j.ended > JOB_RETENTION_S]:
            del self._jobs[job_id]

    def _run(self, job: Job, target: Callable[[Job], None]) -> None:
        """
        Run the job function and set the final state of the job.

        :param job: The job.
        :param target: The job function.
        """
        job.started = time.time()
        job.state = JobState.RUNNING
        logging.info("[job %s] Started %s with %s", job.id, job.kind, job.inputs)
        try:
            target(job)
            if job.cancel_requested:
                state = JobState.CANCELLED
            elif job.success is not None and not job.success.get("met", False):
                state = JobState.FAILED
            else:
                state = JobState.SUCCEEDED
        except CancelledError:
            state = JobState.CANCELLED
            job.error = AutomationError(ErrorCode.CANCELLED, "Cancelled by the client").to_dict()
        except AutomationError as err:
            state = JobState.FAILED
            job.error = err.to_dict()
            logging.warning("[job %s] Failed: %s", job.id, err)
        except Exception as err:
            state = JobState.FAILED
            job.error = AutomationError(ErrorCode.HARDWARE_FAULT, str(err)).to_dict()
            logging.exception("[job %s] Failed", job.id)
        finally:
            job.set_current_future(None)

        job.ended = time.time()
        job.state = state
        job.done.set()
        logging.info("[job %s] Ended with state %s after %.1f s", job.id, state.value, job.ended - job.started)
        if self._audit:
            self._audit.record("job", job.kind, job.inputs, state.value, job.ended - job.started,
                               job_id=job.id, error=job.error)
