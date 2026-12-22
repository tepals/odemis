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

The result envelope and the error model shared by all tools of the automation API.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

API_VERSION = "0.1.0"


class ErrorCode(str, Enum):
    """
    The error codes of the automation API.
    """
    INVALID_INPUT = "INVALID_INPUT"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    BLOCKED_BY_GOVERNOR = "BLOCKED_BY_GOVERNOR"
    BUSY = "BUSY"
    NOT_CONVERGED = "NOT_CONVERGED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    HARDWARE_FAULT = "HARDWARE_FAULT"
    STORAGE_FAULT = "STORAGE_FAULT"


class Status(str, Enum):
    """
    The status of a tool result. ACCEPTED and RUNNING are only used for job handles.
    """
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"
    NEEDS_USER = "needs_user"
    ACCEPTED = "accepted"
    RUNNING = "running"


class AutomationError(Exception):
    """
    An error that is reported to the client with one of the error codes of the API.
    """

    def __init__(self, code: ErrorCode, message: str, field: Optional[str] = None) -> None:
        """
        :param code: The error code.
        :param message: A description of the error, for the client.
        :param field: The name of the input field which caused the error, if any.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def to_dict(self) -> Dict[str, Any]:
        """
        :returns: The error, as stored in the "error" entry of the envelope.
        """
        return {"code": self.code.value, "message": self.message, "field": self.field}


@dataclass
class ResultEnvelope:
    """
    The common envelope of every tool result.
    """
    status: Status
    product: str = ""
    result: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)
    success: Optional[Dict[str, Any]] = None  # {"criterion": str, "met": bool}
    defaults_applied: Dict[str, Any] = field(default_factory=dict)
    governor: Optional[Dict[str, Any]] = None  # {"decision": str, "rule_id": str or None}
    duration_s: float = 0.0
    warnings: List[str] = field(default_factory=list)
    job_id: Optional[str] = None
    error: Optional[Dict[str, Any]] = None

    @classmethod
    def from_error(cls, err: AutomationError, product: str = "", duration_s: float = 0.0,
                   job_id: Optional[str] = None) -> "ResultEnvelope":
        """
        Create the envelope of a refused or failed call.

        :param err: The error to report.
        :param product: The product name.
        :param duration_s: How long the call took, in s.
        :param job_id: The job concerned, if any.
        :returns: The envelope, with status blocked if the governor refused the call, cancelled if it was cancelled,
            and failed otherwise.
        """
        if err.code == ErrorCode.BLOCKED_BY_GOVERNOR:
            status = Status.BLOCKED
        elif err.code == ErrorCode.CANCELLED:
            status = Status.CANCELLED
        else:
            status = Status.FAILED
        return cls(status=status, product=product, error=err.to_dict(), duration_s=duration_s, job_id=job_id)

    def to_dict(self) -> Dict[str, Any]:
        """
        :returns: The envelope as a JSON-serializable dict.
        """
        return {
            "api_version": API_VERSION,
            "product": self.product,
            "status": Status(self.status).value,
            "result": self.result,
            "quality": self.quality,
            "success": self.success,
            "defaults_applied": self.defaults_applied,
            "governor": self.governor,
            "duration_s": round(self.duration_s, 3),
            "warnings": self.warnings,
            "job_id": self.job_id,
            "error": self.error,
        }
