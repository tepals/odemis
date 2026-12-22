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

The automation API server (proof of concept): exposes the tools of a toolbox as MCP tools, over Streamable HTTP
bound to localhost. It runs as its own process, next to the Odemis back-end, and connects to it.

The MCP tools are generated from the toolbox (odemis.automation.toolbox): their names, descriptions and input
schemas come from the tool methods. This module only converts errors to the result envelope.

Run with: python3 -m odemis.automation.api [--port 8765] [--audit-log PATH]
"""
import argparse
import inspect
import logging
import sys
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List

from odemis.automation.audit import DEFAULT_AUDIT_PATH
from odemis.automation.envelope import API_VERSION, AutomationError, ResultEnvelope
from odemis.automation.toolbox import Toolbox, ToolSpec

DEFAULT_PORT = 8765
LOCALHOST = "127.0.0.1"  # NFR-5: listen on the Odemis host only
MCP_PROTOCOL_VERSION = "2026-07-28"  # pinned, NFR-6


def mcp_tool_function(toolbox: Toolbox, spec: ToolSpec) -> Callable[..., Dict[str, Any]]:
    """
    Create the function the MCP server calls for one tool. It has the signature of the tool method, with the
    parameter descriptions attached (so they appear in the input schema), and returns the envelope as a dict,
    also when the tool fails.

    :param toolbox: The toolbox providing the tool.
    :param spec: The tool.
    :returns: The function.
    """
    from pydantic import Field

    method = getattr(toolbox, spec.name)

    def call(**kwargs: Any) -> Dict[str, Any]:
        try:
            env = method(**kwargs)
        except AutomationError as err:
            env = ResultEnvelope.from_error(err, toolbox.product)
        return env.to_dict()

    sig = inspect.signature(method)
    params = [p.replace(annotation=Annotated[p.annotation, Field(description=spec.params.get(p.name, ""))])
              for p in sig.parameters.values()]
    call.__signature__ = sig.replace(parameters=params, return_annotation=Dict[str, Any])
    call.__name__ = spec.name
    call.__doc__ = spec.description
    return call


def build_mcp_server(toolbox: Toolbox) -> Any:
    """
    Create the MCP server with every tool of the toolbox.

    :param toolbox: The toolbox, for example a FastEMToolbox.
    :returns: (mcp.server.mcpserver.MCPServer) The MCP server, not started.
    """
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    mcp = MCPServer(name=f"odemis-{toolbox.product}", version=API_VERSION,
                    instructions=f"Odemis automation API (proof of concept) for {toolbox.product}. "
                                 "Every result uses the same envelope; check 'status' and 'error'. "
                                 "Long actions start a job: follow it with wait_job or get_job.")
    meta = {"api_version": API_VERSION, "product": toolbox.product}
    for spec in toolbox.tool_specs():
        mcp.add_tool(mcp_tool_function(toolbox, spec), name=spec.name, description=spec.description,
                     annotations=ToolAnnotations(read_only_hint=spec.read_only), meta=meta)
    return mcp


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

    from odemis.automation.fastem import connect
    try:
        toolbox = connect(options.audit_log, client="mcp")
    except AutomationError as err:
        logging.error("%s", err.message)
        return 1

    mcp = build_mcp_server(toolbox)
    logging.info("Automation API %s for %s listening on http://%s:%d/mcp (MCP %s), audit log %s",
                 API_VERSION, toolbox.product, LOCALHOST, options.port, MCP_PROTOCOL_VERSION, options.audit_log)
    try:
        mcp.run("streamable-http", host=LOCALHOST, port=options.port)
    except KeyboardInterrupt:
        pass
    finally:
        job = toolbox.jobs.active
        if job:
            # NFR-4: the acquisition stops after the current field when the server ends
            logging.warning("Server stopping, cancelling job %s", job.id)
            toolbox.jobs.cancel(job.id, timeout=60)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
