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

The automation API server (proof of concept): exposes the capabilities as MCP tools, over Streamable HTTP
bound to localhost. It runs as its own process, next to the Odemis back-end, and connects to it.

Run with: python3 -m odemis.automation.api [--port 8765] [--audit-log PATH]
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from odemis.automation.audit import DEFAULT_AUDIT_PATH, AuditLog
from odemis.automation.envelope import API_VERSION, AutomationError, ErrorCode, ResultEnvelope
from odemis.automation.governor import GovernorHook
from odemis.automation.jobs import JobManager

DEFAULT_PORT = 8765
LOCALHOST = "127.0.0.1"  # NFR-5: listen on the Odemis host only
MCP_PROTOCOL_VERSION = "2026-07-28"  # pinned, NFR-6


class AutomationServer:
    """
    Product independent part of the server: runs every tool call through the envelope, error model and audit
    log, and provides the job control tools.
    """

    def __init__(self, product: str, capabilities: Any, jobs: JobManager, audit: AuditLog) -> None:
        """
        :param product: The product name, for example "fastem".
        :param capabilities: The product capabilities. Must have a stop_all() method returning a ResultEnvelope.
        :param jobs: The job manager.
        :param audit: The audit log.
        """
        self.product = product
        self.capabilities = capabilities
        self.jobs = jobs
        self.audit = audit

    def call(self, tool: str, inputs: Dict[str, Any], fn: Callable[[], ResultEnvelope]) -> Dict[str, Any]:
        """
        Run a tool, convert errors to the envelope, and record the call in the audit log.

        :param tool: The tool name.
        :param inputs: The tool inputs, for the audit log.
        :param fn: The function running the tool.
        :returns: The result envelope, as a dict.
        """
        start = time.time()
        try:
            env = fn()
        except AutomationError as err:
            env = ResultEnvelope.from_error(err, self.product)
        except Exception as err:
            logging.exception("Tool %s failed", tool)
            env = ResultEnvelope.from_error(AutomationError(ErrorCode.HARDWARE_FAULT, str(err)), self.product)
        env.product = self.product
        if env.duration_s == 0:
            env.duration_s = time.time() - start
        self.audit.record("tool", tool, inputs, env.status.value if hasattr(env.status, "value") else env.status,
                          time.time() - start, job_id=env.job_id, governor=env.governor, error=env.error)
        return env.to_dict()

    def get_job(self, job_id: str) -> ResultEnvelope:
        """
        :param job_id: The job ID.
        :returns: The job state, progress, steps and (once ended) result.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        return self.jobs.get(job_id).to_envelope(self.product)

    def cancel_job(self, job_id: str) -> ResultEnvelope:
        """
        Cancel a job and wait (up to 30 s) for it to end.

        :param job_id: The job ID.
        :returns: The job state after cancellation.
        :raises AutomationError: INVALID_INPUT if the job is unknown.
        """
        return self.jobs.cancel(job_id).to_envelope(self.product)


def build_mcp_server(app: AutomationServer) -> Any:
    """
    Create the MCP server with the FAST-EM tools.

    :param app: The automation server, with FastEMCapabilities as capabilities.
    :returns: (mcp.server.mcpserver.MCPServer) The MCP server, not started.
    """
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    caps = app.capabilities
    meta = {"api_version": API_VERSION, "product": app.product}
    read_only = ToolAnnotations(read_only_hint=True)
    mcp = MCPServer(name=f"odemis-{app.product}", version=API_VERSION,
                    instructions="Odemis automation API (proof of concept) for FAST-EM. Load a recipe with "
                                 "load_recipe, start it with run_recipe, follow it with get_job. "
                                 "Every result uses the same envelope; check 'status' and 'error'.")

    @mcp.tool(meta=meta, annotations=read_only)
    def get_system_state() -> Dict[str, Any]:
        """Report what the system is doing: stage position (mm), HV (kV), beam blanking, multibeam settings,
        free storage (GB), the active job and the governor status."""
        return app.call("get_system_state", {}, caps.get_system_state)

    @mcp.tool(meta=meta, annotations=read_only)
    def load_recipe(path: str) -> Dict[str, Any]:
        """Load and validate a FAST-EM ROA acquisition recipe (YAML file on the Odemis host). Returns a recipe
        handle, the ROAs with their field count and autostigmation positions, and the estimated duration.
        Does not move the hardware."""
        return app.call("load_recipe", {"path": path}, lambda: caps.load_recipe(path))

    @mcp.tool(meta=meta)
    def run_recipe(recipe_id: str) -> Dict[str, Any]:
        """Start a loaded recipe as a job: acquire every ROA, with autostigmation next to every Nth ROA before
        acquiring it. Returns a job ID at once; follow it with get_job. Fails with BUSY if a job runs."""
        return app.call("run_recipe", {"recipe_id": recipe_id}, lambda: caps.run_recipe(recipe_id))

    @mcp.tool(meta=meta, annotations=read_only)
    def get_job(job_id: str) -> Dict[str, Any]:
        """Report a job's state, progress (ROAs and fields done / total), steps and, once ended, its result."""
        return app.call("get_job", {"job_id": job_id}, lambda: app.get_job(job_id))

    @mcp.tool(meta=meta)
    def cancel_job(job_id: str) -> Dict[str, Any]:
        """Cancel one job and leave the hardware safe. Fields already written are kept."""
        return app.call("cancel_job", {"job_id": job_id}, lambda: app.cancel_job(job_id))

    @mcp.tool(meta=meta)
    def stop_all() -> Dict[str, Any]:
        """Stop all motion, scanning and acquisition now, whichever client owns the job."""
        return app.call("stop_all", {}, caps.stop_all)

    return mcp


def create_fastem_server(audit_path: Path = DEFAULT_AUDIT_PATH) -> AutomationServer:
    """
    Create the FAST-EM automation server, connected to the running Odemis back-end.

    :param audit_path: The audit log file.
    :returns: The automation server.
    :raises AutomationError: PRECONDITION_FAILED if the microscope is not a FAST-EM.
    """
    from odemis import model
    from odemis.acq.acqmng import SettingsObserver
    from odemis.automation.fastem import PRODUCT
    from odemis.automation.fastem.capabilities import FastEMCapabilities
    from odemis.automation.fastem.runner import FastEMComponents

    components = FastEMComponents.from_model()
    microscope = model.getMicroscope()
    settings_obs = SettingsObserver(microscope, {c for c in model.getComponents() if c.role is not None})
    audit = AuditLog(audit_path)
    jobs = JobManager(audit)
    caps = FastEMCapabilities(components, jobs, GovernorHook(), audit, settings_obs)
    return AutomationServer(PRODUCT, caps, jobs, audit)


def main(args: List[str]) -> int:
    """
    Start the automation server.

    :param args: The command line arguments, including the program name.
    :returns: The exit code.
    """
    parser = argparse.ArgumentParser(prog="odemis-automation",
                                     description="Odemis automation API server (MCP, proof of concept)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port on {LOCALHOST} (default: %(default)s)")
    parser.add_argument("--audit-log", type=Path, default=DEFAULT_AUDIT_PATH, help="Audit log file (JSON lines)")
    parser.add_argument("--log-level", type=int, default=1, choices=(0, 1, 2), help="0=warning, 1=info, 2=debug")
    options = parser.parse_args(args[1:])

    level = (logging.WARNING, logging.INFO, logging.DEBUG)[options.log_level]
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(module)s:%(lineno)d: %(message)s")

    from odemis.util import driver
    if driver.get_backend_status() != driver.BACKEND_RUNNING:
        logging.error("The Odemis back-end is not running, start it first")
        return 1

    try:
        app = create_fastem_server(options.audit_log)
    except AutomationError as err:
        logging.error("%s", err.message)
        return 1

    mcp = build_mcp_server(app)
    logging.info("Automation API %s for %s listening on http://%s:%d/mcp (MCP %s), audit log %s",
                 API_VERSION, app.product, LOCALHOST, options.port, MCP_PROTOCOL_VERSION, options.audit_log)
    try:
        mcp.run("streamable-http", host=LOCALHOST, port=options.port)
    except KeyboardInterrupt:
        pass
    finally:
        job = app.jobs.active
        if job:
            # NFR-4: the acquisition stops after the current field when the server ends
            logging.warning("Server stopping, cancelling job %s", job.id)
            app.jobs.cancel(job.id, timeout=60)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
