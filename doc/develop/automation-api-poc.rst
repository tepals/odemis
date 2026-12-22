*****************************************************
Automation API (MCP) for FAST-EM: proof of concept
*****************************************************

This proof of concept implements a small part of spec *API-01 Automation API (MCP) v0 – FAST-EM v2*.
It runs one kind of recipe: it acquires every ROA of a project saved by the FAST-EM GUI, and runs
autostigmation next to every Nth ROA, before acquiring it.

The code is in ``src/odemis/automation/``:

- ``toolbox``: the ``Toolbox`` base class and the ``@tool`` decorator. The tools are plain Python methods;
  this is the primary interface.
- ``envelope``, ``governor``, ``audit``, ``jobs``: product independent engine (result envelope and errors,
  governor stub, audit log, long-running jobs).
- ``fastem/``: the FAST-EM toolbox (``FastEMToolbox``), recipe, ROA file and recipe runner.
- ``api/``: the MCP server only. It generates one MCP tool per toolbox tool, and is the only part which
  depends on the ``mcp`` package.

A tool is written once, as a method of the toolbox::

    @tool(read_only=True)
    def load_recipe(self, path: str) -> ResultEnvelope:
        """
        Load and validate a FAST-EM ROA acquisition recipe...

        :param path: The recipe file (YAML), on the Odemis host.
        ...
        """

Its name, description, parameters (with their types, defaults and the ``:param:`` descriptions) and the
read-only hint are taken from the method. The MCP server reads them from ``Toolbox.tool_specs()``. Every
call, from Python or MCP, goes through ``Toolbox._run_tool()``: it completes the envelope, turns unexpected
exceptions into ``HARDWARE_FAULT``, and writes the call to the audit log, with the client (``python`` or
``mcp``). To add a tool, add a decorated method; nothing changes in the MCP server.


Calling the tools from Python
=============================

Start the Odemis back-end, then, in any Python process which can reach it::

    from odemis.automation.fastem import connect

    tb = connect()
    print(tb.get_system_state().result)
    recipe_id = tb.load_recipe("src/odemis/automation/fastem/examples/recipe-roa-autostig.yaml").result["recipe_id"]
    job_id = tb.run_recipe(recipe_id).job_id
    env = tb.wait_job(job_id, timeout_s=300)  # returns when the job ends, or after the timeout
    print(env.status, env.result["progress"])

A tool returns a ``ResultEnvelope`` and raises ``AutomationError`` (with ``code`` and ``field``) when it
fails or is refused. It does not need the ``mcp`` package.

The jobs run in the process which called ``run_recipe``. The busy check is per process: do not run jobs from
a Python process and the MCP server at the same time.


Running the MCP server
======================

The server needs the ``mcp`` Python package (version 2.x, MCP protocol 2026-07-28). It is not packaged for
Debian yet, so install it in a virtual environment which also sees the system packages (Odemis, numpy…)::

    python3 -m venv --system-site-packages ~/.venvs/odemis-automation
    ~/.venvs/odemis-automation/bin/pip install "mcp==2.4.0"

In such a venv, ``libtiff`` (used by ``odemis.dataio``) cannot find ``tiff.h``. Set ``TIFF_HEADER_PATH``
(for example to ``/usr/include/x86_64-linux-gnu/tiff.h``), or add a ``.pth`` file in the venv's
``site-packages`` containing::

    import os; os.environ.setdefault('TIFF_HEADER_PATH', '/usr/include/x86_64-linux-gnu/tiff.h')

Start the Odemis back-end of a FAST-EM (or the ``fastem-sim-asm.odm.yaml`` simulator, with the XT and ASM
simulators running), then the automation server::

    ~/.venvs/odemis-automation/bin/python -m odemis.automation.api [--port 8765] [--audit-log PATH]

It listens on ``http://127.0.0.1:8765/mcp`` (Streamable HTTP, localhost only). The default audit log is
``~/.local/share/odemis/automation/audit.jsonl``.

The demo client runs a recipe, prints the progress every few seconds, and cancels the job on Ctrl-C::

    ~/.venvs/odemis-automation/bin/python scripts/automation_run_recipe.py \
        src/odemis/automation/fastem/examples/recipe-roa-autostig.yaml


Tools
=====

Over MCP, every tool returns the result envelope of the spec (``api_version``, ``product``, ``status``, ``result``,
``success``, ``defaults_applied``, ``governor``, ``duration_s``, ``warnings``, ``job_id``), and ``error``
(``code``, ``message``, ``field``) when it fails. The error codes are the ones of the spec.

``get_system_state``
    Stage position (mm), HV (kV), beam blanking, multibeam dwell time and pixel size, free storage (GB),
    the active job and the governor status.
``load_recipe(path)``
    Validates the recipe and its ROA file, without hardware access. Returns a recipe handle, the ROAs with
    their field count and autostigmation position, and the estimated duration.
``run_recipe(recipe_id)``
    Starts the recipe as a job and returns its ``job_id`` at once. Returns ``BUSY`` if a job runs.
``get_job(job_id)``
    State, progress (ROAs and fields done), steps and, once ended, the result per ROA (dataset path,
    fields acquired).
``wait_job(job_id, timeout_s=60)``
    Like ``get_job``, but waits for the job to end first, at most ``timeout_s`` (up to 300 s).
``cancel_job(job_id)``
    Cancels the job (the current Odemis future) and waits for it to end.
``stop_all``
    Cancels the active job without waiting, stops the stages and blanks the beam. Works from any client.


Recipe
======

A YAML file, validated against ``RECIPE_SCHEMA`` in ``fastem/recipe.py``:

.. code-block:: yaml

    recipe_version: 1
    name: roa-acquisition-autostig
    roa_file: example-roas.json        # ROA file saved by the GUI; relative to the recipe folder
    sample_carrier: "9 rectangle sample carrier"  # optional if the file holds one sample carrier
    project: Project-1
    autostig_every: 2                  # autostigmation before ROA i when i % autostig_every == 0; 0 = never
    username: automation               # first folder of the megafield path on the external storage
    stop_on_roa_failure: false         # false: record the failed ROA and continue

Only rectangle ROAs are supported. From the project settings, only the multi-beam dwell time is applied.
The pixel size and resolution are the ones of the multibeam scanner; a different pixel size in the file is
reported as a warning.


The recipe loop
===============

``RecipeRunner.run()`` (``fastem/runner.py``) runs in the job thread:

1. Load the ROAs (``HeadlessROA``, which does not need the GUI) and compute their field indices with
   ``odemis.acq.fastem.calculate_field_indices()``, the same function as the GUI uses.
2. Set the multibeam dwell time.
3. For each ROA: if it is an autostigmation ROA, move the scan stage to
   ``fastem.get_calibration_position()`` (one field left of the top-left field, as the pre-calibrations do)
   and run ``align(calibrations=[Calibrations.AUTOSTIGMATION])``; then acquire the ROA with
   ``fastem.acquire()``. A failed autostigmation is a warning; the ROA is still acquired.
4. Blank the beam at the end, whatever happens.

The calibration regions (ROC 2 and 3) are empty, so the detector keeps its current dark offset, digital
gain and cell translation. Before each hardware action the runner asks the governor, which is a stub
allowing everything. Each tool call, step and job end is written to the audit log, and the job ID is in the
Odemis log lines.


Differences from the spec
=========================

* The spec rejects a ``run_project`` tool; here the recipe loop runs on the server as one job, so it does not
  depend on the client staying connected. The thin tools of the spec (``acquire_roa``, ``run_calibration``…)
  are not implemented.
* There is no control lock with the GUI: do not start acquisitions or live streams in the GUI during a run.
* The governor is a stub, and there is no ``notify_user``, ``check_quality``, focus plane, overview, storage
  check or resume from a missing field.
* The field progress during an ROA is estimated from the acquisition time, as ``AcquisitionTask`` does not
  report progress per field.
* There is one job manager per process: the busy check does not span a Python client and the MCP server.
* Jobs are kept in memory only: they are lost when the server stops. Stopping the server cancels the job.
