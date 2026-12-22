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

The audit log: one JSON line per tool call and per job step.
"""
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_AUDIT_PATH = Path.home() / ".local" / "share" / "odemis" / "automation" / "audit.jsonl"


class AuditLog:
    """
    Appends audit records to a JSON-lines file. Thread-safe.
    """

    def __init__(self, path: Path = DEFAULT_AUDIT_PATH) -> None:
        """
        :param path: The file to append the records to. Its folder is created if needed.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, kind: str, name: str, inputs: Dict[str, Any], status: str,
               duration_s: float = 0.0, job_id: Optional[str] = None,
               governor: Optional[Dict[str, Any]] = None, error: Optional[Dict[str, Any]] = None,
               client: Optional[str] = None) -> None:
        """
        Append one record.

        :param kind: "tool" for a tool call, "step" for a step of a job.
        :param name: The tool or step name.
        :param inputs: The inputs of the call or step.
        :param status: The resulting status.
        :param duration_s: How long it took, in s.
        :param job_id: The job concerned, if any.
        :param governor: The governor decision, if any.
        :param error: The error, if any.
        :param client: Which interface made the call ("python", "mcp"...), if known.
        """
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "kind": kind,
            "name": name,
            "inputs": inputs,
            "status": status,
            "duration_s": round(duration_s, 3),
            "job_id": job_id,
            "governor": governor,
            "error": error,
            "client": client,
        }
        line = json.dumps(entry, default=str)
        try:
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            logging.exception("Failed to write audit record %s", line)
