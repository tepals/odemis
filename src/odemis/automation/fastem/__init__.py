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

FAST-EM automation: the toolbox (tools callable from Python), recipes, ROA files and the recipe runner.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from odemis.automation.fastem.toolbox import FastEMToolbox

PRODUCT = "fastem"


def connect(audit_path: Optional[Path] = None, client: str = "python") -> "FastEMToolbox":
    """
    Create a FAST-EM toolbox connected to the running Odemis back-end. The toolbox module is imported only
    here, so that importing this package does not load the acquisition code.

    :param audit_path: The audit log file. None for the default one.
    :param client: Which interface calls the tools ("python", "mcp"...), recorded in the audit log.
    :returns: The toolbox.
    :raises AutomationError: PRECONDITION_FAILED if the back-end does not run, or the microscope is not a
        FAST-EM.
    """
    from odemis.automation.audit import DEFAULT_AUDIT_PATH
    from odemis.automation.fastem import toolbox
    return toolbox.connect(audit_path or DEFAULT_AUDIT_PATH, client)
