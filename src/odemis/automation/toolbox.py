# -*- coding: utf-8 -*-
"""
Created on 22 Dec 2026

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

The toolbox: the automation tools as plain Python methods. This is the primary interface. Other interfaces,
such as the MCP server in odemis.automation.api, are generated from it, so a tool is written only once.

A tool is a method decorated with @tool. Its name, description and parameter descriptions come from the method
name, signature and docstring. Every call, from Python or through another interface, goes through the same
path: the result envelope is completed, errors become AutomationError, and the call is written to the audit log.
"""
import functools
import inspect
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from odemis.automation.audit import AuditLog
from odemis.automation.envelope import AutomationError, ErrorCode, ResultEnvelope
from odemis.automation.governor import GovernorHook
from odemis.automation.jobs import FINAL_STATES, JobManager

MAX_WAIT_S = 300  # s, the longest wait_job() can block

_TOOL_ATTR = "_automation_tool"
_F = TypeVar("_F", bound=Callable[..., ResultEnvelope])


@dataclass(frozen=True)
class ToolSpec:
    """
    The description of one tool, as other interfaces (MCP...) present it.
    """
    name: str
    description: str
    params: Dict[str, str]  # parameter name -> description
    read_only: bool


def tool(read_only: bool = False) -> Callable[[_F], _F]:
    """
    Mark a Toolbox method as a tool. The method returns a ResultEnvelope, and raises AutomationError on failure.

    :param read_only: True if the tool does not change the hardware (it may keep state, such as a loaded recipe).
    :returns: The decorator.
    """
    def decorator(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(self: "Toolbox", *args: Any, **kwargs: Any) -> ResultEnvelope:
            return self._run_tool(fn, args, kwargs)

        setattr(wrapper, _TOOL_ATTR, {"read_only": read_only})
        return wrapper  # type: ignore[return-value]

    return decorator


def parse_docstring(doc: Optional[str]) -> Tuple[str, Dict[str, str]]:
    """
    Split a reStructuredText docstring into its description and its parameter descriptions.

    :param doc: The docstring.
    :returns: The description, and the description of each parameter.
    """
    doc = inspect.cleandoc(doc or "")
    m = re.search(r"^:(param|returns|raises)", doc, re.MULTILINE)
    description = " ".join(doc[:m.start() if m else None].split())
    params = {name: " ".join(desc.split())
              for name, desc in re.findall(r"^:param (\w+):(.*?)(?=^:|\Z)", doc, re.MULTILINE | re.DOTALL)}
    return description, params


class Toolbox:
    """
    Base class of the product toolboxes. Provides the call path (envelope, errors, audit) and the job tools.
    """
    product = ""

    def __init__(self, jobs: JobManager, governor: GovernorHook, audit: AuditLog, client: str = "python") -> None:
        """
        :param jobs: The job manager.
        :param governor: The governor, asked before every hardware action.
        :param audit: The audit log.
        :param client: Which interface calls the tools ("python", "mcp"...), recorded in the audit log.
        """
        self.jobs = jobs
        self.governor = governor
        self.audit = audit
        self.client = client

    @classmethod
    def tool_specs(cls) -> List[ToolSpec]:
        """
        :returns: The tools of this toolbox, in the order they are defined (base class tools last).
        """
        specs = []
        seen = set()
        for klass in cls.__mro__:
            for name, attr in vars(klass).items():
                if name in seen or not hasattr(attr, _TOOL_ATTR):
                    continue
                seen.add(name)
                description, params = parse_docstring(attr.__doc__)
                specs.append(ToolSpec(name, description, params, getattr(attr, _TOOL_ATTR)["read_only"]))
        return specs

    def _run_tool(self, fn: Callable[..., ResultEnvelope], args: tuple, kwargs: Dict[str, Any]) -> ResultEnvelope:
        """
        Run a tool: complete its envelope, convert unexpected errors to AutomationError, and audit the call.

        :param fn: The (undecorated) tool method.
        :param args: The positional arguments.
        :param kwargs: The keyword arguments.
        :returns: The result envelope.
        :raises AutomationError: If the tool failed or was refused.
        """
        start = time.time()
        try:
            bound = inspect.signature(fn).bind(self, *args, **kwargs)
        except TypeError as err:
            raise AutomationError(ErrorCode.INVALID_INPUT, f"{fn.__name__}: {err}")
        inputs = {k: v for k, v in bound.arguments.items() if k != "self"}

        try:
            env = fn(*bound.args, **bound.kwargs)
        except AutomationError as err:
            self._audit_call(fn.__name__, inputs, ResultEnvelope.from_error(err), start)
            raise
        except Exception as err:
            logging.exception("Tool %s failed", fn.__name__)
            auto_err = AutomationError(ErrorCode.HARDWARE_FAULT, str(err))
            self._audit_call(fn.__name__, inputs, ResultEnvelope.from_error(auto_err), start)
            raise auto_err from err

        env.product = self.product
        if not env.duration_s:
            env.duration_s = time.time() - start
        self._audit_call(fn.__name__, inputs, env, start)
        return env

    def _audit_call(self, name: str, inputs: Dict[str, Any], env: ResultEnvelope, start: float) -> None:
        """
        Write one tool call to the audit log.

        :param name: The tool name.
        :param inputs: The tool inputs.
        :param env: The result (or error) envelope.
        :param start: When the call started (time.time()).
        """
        self.audit.record("tool", name, inputs, env.to_dict()["status"], time.time() - start, job_id=env.job_id,
                          governor=env.governor, error=env.error, client=self.client)

    @tool(read_only=True)
    def get_job(self, job_id: str) -> ResultEnvelope:
        """
        Report a job's state, progress, steps and, once ended, its result. Returns at once.

        :param job_id: The job ID, as returned by the tool which started the job.
        :returns: The job envelope. Its status is the job state.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        return self.jobs.get(job_id).to_envelope()

    @tool(read_only=True)
    def wait_job(self, job_id: str, timeout_s: float = 60) -> ResultEnvelope:
        """
        Wait for a job to end, or for the timeout, then report it like get_job. Use it instead of calling get_job
        in a loop.

        :param job_id: The job ID, as returned by the tool which started the job.
        :param timeout_s: The maximum time to wait, in seconds (at most 300).
        :returns: The job envelope. Its status is still running if the timeout passed first.
        :raises AutomationError: INVALID_INPUT if the job is unknown or the timeout is out of range.
        """
        if not 0 <= timeout_s <= MAX_WAIT_S:
            raise AutomationError(ErrorCode.INVALID_INPUT, f"timeout_s must be between 0 and {MAX_WAIT_S}",
                                  field="timeout_s")
        job = self.jobs.get(job_id)
        if job.state not in FINAL_STATES:
            job.done.wait(timeout_s)
        return job.to_envelope()

    @tool()
    def cancel_job(self, job_id: str) -> ResultEnvelope:
        """
        Cancel a job, leave the hardware safe, and wait (up to 30 s) for it to end. Data already written is kept.

        :param job_id: The job ID.
        :returns: The job envelope after cancellation.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        return self.jobs.cancel(job_id).to_envelope()
