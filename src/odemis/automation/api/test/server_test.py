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

Tests of the MCP tools of the automation API, through an in-process MCP client (needs the mcp package).
They reuse the simulated components and the fake acquire() and align() of the recipe runner tests.
"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from odemis.automation.test.fastem_runner_test import RECIPE_PATH, SimulatedFastEMTestCase

try:
    from mcp import Client
    from odemis.automation.api.server import build_mcp_server
except ImportError:
    Client = None


class TestMCPServer(SimulatedFastEMTestCase):
    """The MCP tools, through an in-process MCP client (needs the mcp package)."""

    @classmethod
    def setUpClass(cls):
        if Client is None:
            raise unittest.SkipTest("mcp package not available")
        super().setUpClass()

    def _call_tools(self, *calls: Tuple[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Connect a client to a new server, run the tool calls in order and return their envelopes."""
        with tempfile.TemporaryDirectory() as d:
            toolbox = self._make_toolbox(Path(d) / "audit.jsonl", client="mcp")
            mcp_server = build_mcp_server(toolbox)

            async def run() -> List[Dict[str, Any]]:
                envs = []
                async with Client(mcp_server) as client:
                    self.tools = await client.list_tools()
                    for tool, args in calls:
                        res = await client.call_tool(tool, args)
                        env = res.structured_content
                        envs.append(env["result"] if set(env) == {"result"} else env)
                return envs

            envs = asyncio.run(run())
            if toolbox.jobs.active:
                toolbox.jobs.cancel(toolbox.jobs.active.id, timeout=10)
            self.audit_lines = (Path(d) / "audit.jsonl").read_text().splitlines()
        return envs

    def test_tools_and_recipe(self):
        load, = self._call_tools(("load_recipe", {"path": str(RECIPE_PATH)}))

        tools = {t.name: t for t in self.tools.tools}
        self.assertEqual(set(tools), {"get_system_state", "load_recipe", "run_recipe", "stop_all", "get_job",
                                      "wait_job", "cancel_job"})
        self.assertEqual(tools["load_recipe"].meta["product"], "fastem")
        self.assertIn("YAML", tools["load_recipe"].input_schema["properties"]["path"]["description"])
        self.assertEqual(load["status"], "succeeded")
        self.assertEqual(load["api_version"], "0.1.0")
        self.assertEqual(load["result"]["roa_count"], 3)
        self.assertEqual(len(self.audit_lines), 1)
        self.assertIn('"client": "mcp"', self.audit_lines[0])

    def test_invalid_input_and_unknown_job(self):
        load, job = self._call_tools(("load_recipe", {"path": "/no/such/recipe.yaml"}),
                                     ("get_job", {"job_id": "j-unknown"}))

        self.assertEqual(load["error"]["code"], "INVALID_INPUT")
        self.assertEqual(job["error"]["field"], "job_id")


if __name__ == "__main__":
    unittest.main()
