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

FAST-EM recipe: a YAML file which says which ROAs to acquire, and how often to run autostigmation.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import jsonschema
import yaml

from odemis.automation.envelope import AutomationError, ErrorCode
from odemis.automation.fastem.roa_file import find_project, read_roa_file

MAX_RECIPE_FILE_SIZE = 1024 * 1024  # bytes

RECIPE_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "FAST-EM ROA acquisition recipe",
    "type": "object",
    "properties": {
        "recipe_version": {"const": 1},
        "name": {"type": "string", "minLength": 1},
        "roa_file": {"type": "string", "minLength": 1,
                     "description": "ROA file saved by the FAST-EM GUI, relative to the recipe folder or absolute"},
        "sample_carrier": {"type": "string", "description": "Optional if the ROA file holds one sample carrier"},
        "project": {"type": "string", "minLength": 1},
        "autostig_every": {"type": "integer", "minimum": 0, "default": 2,
                           "description": "Run autostigmation before ROA i when i % autostig_every == 0. 0 = never"},
        "username": {"type": "string", "minLength": 1, "default": "automation",
                     "description": "User name, first folder of the path on the external storage"},
        "stop_on_roa_failure": {"type": "boolean", "default": False,
                                "description": "Stop the recipe when an ROA fails, instead of going to the next"},
    },
    "required": ["recipe_version", "name", "roa_file", "project"],
    "additionalProperties": False,
}


@dataclass
class Recipe:
    """
    A validated FAST-EM ROA acquisition recipe.
    """
    path: Path
    name: str
    roa_file: Path
    project: str
    sample_carrier: Optional[str]
    autostig_every: int
    username: str
    stop_on_roa_failure: bool
    defaults_applied: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """
        :returns: The recipe as a JSON-serializable dict.
        """
        return {
            "path": str(self.path),
            "name": self.name,
            "roa_file": str(self.roa_file),
            "project": self.project,
            "sample_carrier": self.sample_carrier,
            "autostig_every": self.autostig_every,
            "username": self.username,
            "stop_on_roa_failure": self.stop_on_roa_failure,
        }


def _error_field(err: jsonschema.ValidationError) -> str:
    """
    Find the name of the field which caused a validation error.

    :param err: The validation error.
    :returns: The field name, or "recipe" if the error is about the whole recipe.
    """
    if err.absolute_path:
        return ".".join(str(p) for p in err.absolute_path)
    if err.validator == "required" and isinstance(err.instance, dict):
        missing = [p for p in err.validator_value if p not in err.instance]
        if missing:
            return missing[0]
    if err.validator == "additionalProperties" and isinstance(err.instance, dict):
        extra = [p for p in err.instance if p not in RECIPE_SCHEMA["properties"]]
        if extra:
            return extra[0]
    return "recipe"


def validate_recipe(data: Any) -> Dict[str, Any]:
    """
    Validate recipe content against the schema, and fill in the defaults.

    :param data: The parsed recipe.
    :returns: The defaults which were applied, as {field: value}.
    :raises AutomationError: INVALID_INPUT naming the first invalid field.
    """
    validator = jsonschema.Draft202012Validator(RECIPE_SCHEMA)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        err = errors[0]
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Invalid recipe: {err.message}", field=_error_field(err))

    defaults = {}
    for key, prop in RECIPE_SCHEMA["properties"].items():
        if key not in data and "default" in prop:
            data[key] = prop["default"]
            defaults[key] = prop["default"]
    return defaults


def load_recipe(path: Path) -> Recipe:
    """
    Load and validate a recipe file. It checks that the ROA file exists and holds the project, but does not
    access any hardware.

    :param path: The recipe file (YAML).
    :returns: The recipe.
    :raises AutomationError: INVALID_INPUT if the recipe or its ROA file is invalid.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Recipe file {path} not found", field="path")
    if path.stat().st_size > MAX_RECIPE_FILE_SIZE:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Recipe file {path} is too large", field="path")
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as err:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Cannot read recipe {path}: {err}", field="path")

    defaults = validate_recipe(data)

    roa_file = Path(data["roa_file"]).expanduser()
    if not roa_file.is_absolute():
        roa_file = path.parent / roa_file
    carrier = data.get("sample_carrier")
    find_project(read_roa_file(roa_file), data["project"], carrier)

    return Recipe(path=path,
                  name=data["name"],
                  roa_file=roa_file,
                  project=data["project"],
                  sample_carrier=carrier,
                  autostig_every=data["autostig_every"],
                  username=data["username"],
                  stop_on_roa_failure=data["stop_on_roa_failure"],
                  defaults_applied=defaults)
