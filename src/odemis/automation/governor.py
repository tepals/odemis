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

The governor hook: every hardware action of the automation API is checked here first.
In the proof of concept, the governor is a stub which allows everything.
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from odemis.automation.envelope import AutomationError, ErrorCode

ALLOWED = "allowed"
CLAMPED = "clamped"
BLOCKED = "blocked"


@dataclass
class GovernorDecision:
    """
    The decision of the governor on one action.
    """
    action: str
    decision: str  # ALLOWED, CLAMPED or BLOCKED
    rule_id: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)  # the parameters, possibly clamped

    def to_dict(self) -> Dict[str, Any]:
        """
        :returns: The decision as stored in the envelope and the audit log.
        """
        return {"action": self.action, "decision": self.decision, "rule_id": self.rule_id}


class GovernorHook:
    """
    Checks a hardware action before it is sent. This stub allows every action (no rules).
    """
    status = "stub"

    def check(self, action: str, params: Dict[str, Any]) -> GovernorDecision:
        """
        Decide on an action.

        :param action: The name of the action, for example "move", "autostigmation" or "acquire_roa".
        :param params: The parameters of the action.
        :returns: The decision.
        """
        logging.debug("Governor stub allows action %s with %s", action, params)
        return GovernorDecision(action, ALLOWED, None, dict(params))

    def require(self, action: str, params: Dict[str, Any]) -> GovernorDecision:
        """
        Same as check(), but raise an error if the action is blocked.

        :param action: The name of the action.
        :param params: The parameters of the action.
        :returns: The decision, which is allowed or clamped.
        :raises AutomationError: BLOCKED_BY_GOVERNOR if the action is blocked.
        """
        decision = self.check(action, params)
        if decision.decision == BLOCKED:
            raise AutomationError(ErrorCode.BLOCKED_BY_GOVERNOR,
                                  f"Action {action} blocked by governor rule {decision.rule_id}")
        return decision
