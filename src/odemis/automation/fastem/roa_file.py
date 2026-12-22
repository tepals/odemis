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

Read the ROA (region of acquisition) file saved by the FAST-EM GUI, and create ROAs which do not need the GUI.

The file is structured as:
{sample carrier name: {"projects": {project name: {"settings": {...}, "roas": [...], ...}}}}
Each ROA entry has an "index", the grid "data" and the "roa" itself (name, slice_index, overlap and shape).
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import Polygon

from odemis import model
from odemis.acq import fastem
from odemis.automation.envelope import AutomationError, ErrorCode
from odemis.util import units

MAX_ROA_FILE_SIZE = 10 * 1024 * 1024  # bytes, the file is parsed only below this size

# Keys of the project settings in the file, as written by the GUI
DWELL_TIME_MULTI_BEAM = "Dwell time (multi-beam)"
PIXEL_SIZE = "Pixel size"

SUPPORTED_SHAPES = ("RectangleOverlay",)


@dataclass
class ProjectSettings:
    """
    The settings of a project, as stored in the ROA file.
    """
    dwell_time: Optional[float] = None  # s, multi-beam dwell time
    pixel_size: Optional[float] = None  # m
    raw: Dict[str, Any] = field(default_factory=dict)


class HeadlessShape:
    """
    The minimal shape interface which the FAST-EM acquisition code uses: a name and its points.
    """

    def __init__(self, name: str, points: List[Tuple[float, float]]) -> None:
        """
        :param name: Name of the shape.
        :param points: The points (x, y) of the shape, in the sample carrier coordinate system (role='stage'), in m.
        """
        self.name = model.StringVA(name)
        self.points = model.ListVA(list(points))


class HeadlessROA:
    """
    A FAST-EM region of acquisition (megafield) which does not depend on the GUI. It has the attributes which
    odemis.acq.fastem.AcquisitionTask uses. The field indices are computed once, at creation.
    """

    def __init__(self, name: str, slice_index: int, overlap: float, shape: HeadlessShape,
                 field_size: Tuple[float, float], scintillator: Optional[int] = None, index: int = 0,
                 detector: Optional[model.Detector] = None) -> None:
        """
        :param name: Name of the ROA. It is the stack_id of the megafield on the external storage.
        :param slice_index: The slice index of the ROA. It is the z_position of the megafield on the external storage.
        :param overlap: The overlap between neighbouring fields, as a ratio.
        :param shape: The shape of the ROA.
        :param field_size: The size (x, y) of a single field image in m.
        :param scintillator: The number of the scintillator the ROA is on, if known.
        :param index: The position of the ROA in the project.
        :param detector: The mppc detector, used to estimate the acquisition time.
        """
        self.name = model.StringVA(name)
        self.slice_index = model.IntVA(slice_index)
        self.overlap = overlap
        self.shape = shape
        self.scintillator = scintillator
        self.index = index
        self._detector = detector
        self.polygon_shape = Polygon(shape.points.value)
        self.field_indices = fastem.calculate_field_indices(self.polygon_shape, field_size, overlap)
        # Regions of calibration without calibrated parameters: the detector keeps its current settings
        # (dark offset, digital gain and cell translation).
        scint = scintillator if scintillator is not None else 0
        self.roc_2 = model.VigilantAttribute(fastem.FastEMROC(f"{name}_roc2", scint))
        self.roc_3 = model.VigilantAttribute(fastem.FastEMROC(f"{name}_roc3", scint))

    @property
    def position(self) -> Tuple[float, float]:
        """
        :returns: The centre (x, y) of the ROA, in the sample carrier coordinate system, in m.
        """
        c = self.polygon_shape.centroid
        return c.x, c.y

    def estimate_acquisition_time(self, acq_dwell_time: Optional[float] = None) -> float:
        """
        Computes the approximate time it will take to run the ROA (megafield) acquisition, with the same
        formula as the GUI ROA.

        :param acq_dwell_time: The acquisition dwell time, in s.
        :returns: The estimated time for the ROA acquisition in s.
        :raises ValueError: If no detector was given at creation.
        """
        if self._detector is None:
            raise ValueError("No detector, cannot estimate the acquisition time")
        # There is about 1.5 seconds overhead per field
        field_time = self._detector.getTotalFieldScanTime(acq_dwell_time) + 1.5
        return (len(self.field_indices) + 1) * field_time  # +1 because the first field is acquired twice


def read_roa_file(path: Path) -> Dict[str, Any]:
    """
    Read and parse an ROA file, with a size limit.

    :param path: The ROA file.
    :returns: The parsed content.
    :raises AutomationError: INVALID_INPUT if the file is missing, too large or not valid JSON.
    """
    path = Path(path)
    if not path.is_file():
        raise AutomationError(ErrorCode.INVALID_INPUT, f"ROA file {path} not found", field="roa_file")
    if path.stat().st_size > MAX_ROA_FILE_SIZE:
        raise AutomationError(ErrorCode.INVALID_INPUT,
                              f"ROA file {path} is larger than {MAX_ROA_FILE_SIZE} bytes", field="roa_file")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as err:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Cannot read ROA file {path}: {err}", field="roa_file")
    if not isinstance(data, dict):
        raise AutomationError(ErrorCode.INVALID_INPUT, "ROA file must contain a JSON object", field="roa_file")
    return data


def find_project(data: Dict[str, Any], project: str, carrier: Optional[str] = None) -> Dict[str, Any]:
    """
    Find a project in the content of an ROA file.

    :param data: The content of the ROA file.
    :param project: The project name.
    :param carrier: The sample carrier name. If None, the file must hold exactly one sample carrier.
    :returns: The project entry, with "settings" and "roas".
    :raises AutomationError: INVALID_INPUT if the carrier or project is not in the file.
    """
    if carrier is None:
        if len(data) != 1:
            raise AutomationError(ErrorCode.INVALID_INPUT,
                                  f"ROA file holds {len(data)} sample carriers ({', '.join(data)}), select one",
                                  field="sample_carrier")
        carrier = next(iter(data))
    if carrier not in data:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Sample carrier {carrier!r} not in ROA file",
                              field="sample_carrier")
    projects = data[carrier].get("projects", {})
    if project not in projects:
        raise AutomationError(ErrorCode.INVALID_INPUT,
                              f"Project {project!r} not in ROA file, available: {', '.join(projects)}",
                              field="project")
    return projects[project]


def parse_settings(settings: Dict[str, Any]) -> ProjectSettings:
    """
    Parse the project settings stored in the ROA file.

    :param settings: The "settings" entry of a project.
    :returns: The parsed settings. Unknown or unreadable values are left as None.
    """
    ps = ProjectSettings(raw=dict(settings))
    dt = settings.get(DWELL_TIME_MULTI_BEAM)
    if isinstance(dt, (int, float)):
        ps.dwell_time = float(dt)
    pxs = settings.get(PIXEL_SIZE)
    if isinstance(pxs, str):
        val, prefix, unit = units.decompose_si_prefix(pxs, "m")
        try:
            ps.pixel_size = units.si_scale_val(float(val), prefix or "")
        except ValueError:
            logging.warning("Cannot read pixel size %r", pxs)
    return ps


def _parse_points(shape: Dict[str, Any]) -> List[Tuple[float, float]]:
    """
    Get the points of a shape entry.

    :param shape: The "shape" entry of an ROA.
    :returns: The points (x, y) in m.
    :raises AutomationError: INVALID_INPUT if the shape type is not supported or malformed.
    """
    shape_type = shape.get("type")
    if shape_type not in SUPPORTED_SHAPES:
        raise AutomationError(ErrorCode.INVALID_INPUT,
                              f"Shape type {shape_type!r} is not supported yet, only {', '.join(SUPPORTED_SHAPES)}",
                              field="roa_file")
    state = shape.get("state", {})
    try:
        return [(float(state[f"p_point{i}"][0]), float(state[f"p_point{i}"][1])) for i in range(1, 5)]
    except (KeyError, IndexError, TypeError, ValueError) as err:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Malformed rectangle shape: {err}", field="roa_file")


def load_roa_file(path: Path, project: str, field_size: Tuple[float, float], carrier: Optional[str] = None,
                  detector: Optional[model.Detector] = None) -> Tuple[ProjectSettings, List[HeadlessROA]]:
    """
    Load the settings and ROAs of a project from an ROA file saved by the FAST-EM GUI.

    :param path: The ROA file.
    :param project: The project name.
    :param field_size: The size (x, y) of a single field image in m, used to compute the field indices.
    :param carrier: The sample carrier name. If None, the file must hold exactly one sample carrier.
    :param detector: The mppc detector, used to estimate the acquisition times.
    :returns: The project settings, and the ROAs sorted by their index in the project.
    :raises AutomationError: INVALID_INPUT if the file, carrier, project or an ROA is invalid.
    """
    proj = find_project(read_roa_file(path), project, carrier)
    settings = parse_settings(proj.get("settings", {}))

    roas = []
    for entry in sorted(proj.get("roas", []), key=lambda e: e.get("index", 0)):
        try:
            r = entry["roa"]
            shape = r["shape"]
            points = _parse_points(shape)
            roa = HeadlessROA(name=str(r["name"]),
                              slice_index=int(r["slice_index"]),
                              overlap=float(r["overlap"]),
                              shape=HeadlessShape(shape.get("name", r["name"]), points),
                              field_size=field_size,
                              scintillator=entry.get("data", {}).get("Scintillator"),
                              index=int(entry.get("index", len(roas))),
                              detector=detector)
        except (KeyError, TypeError, ValueError) as err:
            raise AutomationError(ErrorCode.INVALID_INPUT,
                                  f"Malformed ROA {entry.get('index')} in project {project!r}: {err}",
                                  field="roa_file")
        if not roa.field_indices:
            raise AutomationError(ErrorCode.INVALID_INPUT, f"ROA {roa.index} covers no field", field="roa_file")
        roas.append(roa)

    if not roas:
        raise AutomationError(ErrorCode.INVALID_INPUT, f"Project {project!r} has no ROA", field="project")
    return settings, roas
