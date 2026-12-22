#!/usr/bin/env python3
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

Demo client of the Odemis automation API (MCP): runs a FAST-EM recipe and prints its progress.
Ctrl-C cancels the job. Requires the "mcp" Python package, and a running automation server:
    python3 -m odemis.automation.api

Usage:
    automation_run_recipe.py RECIPE.yaml [--url http://127.0.0.1:8765/mcp] [--poll 5]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

from mcp import Client

FINAL_STATES = ("succeeded", "failed", "cancelled")


async def call(client: Client, tool: str, **arguments: Any) -> Dict[str, Any]:
    """
    Call a tool and return its result envelope.

    :param client: The connected MCP client.
    :param tool: The tool name.
    :param arguments: The tool arguments.
    :returns: The result envelope.
    :raises RuntimeError: If the call failed at the protocol level.
    """
    res = await client.call_tool(tool, arguments)
    if res.is_error:
        raise RuntimeError(f"{tool} failed: {res.content}")
    env = res.structured_content
    if isinstance(env, dict) and set(env) == {"result"}:
        env = env["result"]
    if env is None:  # fall back to the text content
        env = json.loads(res.content[0].text)
    return env


def show_error(env: Dict[str, Any]) -> None:
    """
    Print the error of an envelope.

    :param env: The result envelope.
    """
    err = env.get("error") or {}
    print(f"  status={env['status']} error={err.get('code')} field={err.get('field')}: {err.get('message')}")


async def run(url: str, recipe: Path, poll: float) -> int:
    """
    Run the recipe through the automation server.

    :param url: The MCP endpoint.
    :param recipe: The recipe file.
    :param poll: The time between two progress updates, in s.
    :returns: The exit code: 0 if the job succeeded.
    """
    async with Client(url) as client:
        tools = await client.list_tools()
        print("Tools:", ", ".join(t.name for t in tools.tools))

        state = await call(client, "get_system_state")
        print("System state:", json.dumps(state["result"], indent=2))

        env = await call(client, "load_recipe", path=str(recipe.resolve()))
        if env["status"] != "succeeded":
            show_error(env)
            return 1
        res = env["result"]
        print(f"Recipe {res['recipe']['name']} ({res['recipe_id']}): {res['roa_count']} ROAs, "
              f"{res['field_count']} fields, estimated {res['estimated_duration_s'] / 60:.1f} min")
        for w in env["warnings"]:
            print("  warning:", w)

        env = await call(client, "run_recipe", recipe_id=res["recipe_id"])
        if env["status"] != "accepted":
            show_error(env)
            return 1
        job_id = env["job_id"]
        print("Started job", job_id)

        try:
            while True:
                env = await call(client, "get_job", job_id=job_id)
                job = env["result"]
                p = job["progress"]
                print(f"  [{job['state']}] ROAs {p.get('roas_done', 0)}/{p.get('roas_total', '?')}, "
                      f"fields ~{p.get('fields_done', 0)}/{p.get('fields_total', '?')}, "
                      f"step: {p.get('current_step')}")
                if job["state"] in FINAL_STATES:
                    break
                await asyncio.sleep(poll)
        except (KeyboardInterrupt, asyncio.CancelledError):
            # On Ctrl-C, asyncio cancels the main task: undo it, to still be able to call cancel_job
            task = asyncio.current_task()
            if task is not None and hasattr(task, "uncancel"):  # Python 3.11+
                task.uncancel()
            print("Cancelling job", job_id)
            env = await call(client, "cancel_job", job_id=job_id)

        print("Final result:", json.dumps({k: env[k] for k in ("status", "success", "warnings", "error")}, indent=2))
        for roa in env["result"].get("result", {}).get("roas", []):
            print(f"  ROA {roa['roa_index']} slice {roa['slice_index']}: {roa['fields_acquired']}/"
                  f"{roa['fields_total']} fields -> {roa['dataset_path']} ({roa['status']})")
        return 0 if env["status"] == "succeeded" else 1


def main(args: list) -> int:
    """
    :param args: The command line arguments, including the program name.
    :returns: The exit code.
    """
    parser = argparse.ArgumentParser(description="Run a FAST-EM recipe through the Odemis automation API")
    parser.add_argument("recipe", type=Path, help="Recipe file (YAML)")
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp", help="MCP endpoint (default: %(default)s)")
    parser.add_argument("--poll", type=float, default=5, help="Seconds between progress updates")
    options = parser.parse_args(args[1:])
    sys.stdout.reconfigure(line_buffering=True)  # show the progress also when piped
    try:
        return asyncio.run(run(options.url, options.recipe, options.poll))
    except KeyboardInterrupt:
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
