"""E1 – yaw prior from the camera description and river geometry (NLDI flowlines).

* Cardinal phrases ("looking north", "(northeast)", "west-facing") -> von Mises, sd 25 deg.
  These are also used as validation proxies (run with the prior disabled).
* Up/downstream phrases -> local NHD flow bearing (+180 for upstream), sd 35-45 deg.
* Bank phrases ("from left bank", "REW ... across") -> perpendicular to flow, toward the
  opposite bank, sd 60 deg.
* Weak "river in view" term: bearing from the camera to the nearest flowline, sd 75 deg,
  only when the camera coordinates are 25 m - 1 km from the river (gauge coordinates are
  often reused for the camera, which makes this term meaningless at ~0 m).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..geometry.circular import vonmises_ll
from .base import Context, Evidence

CARDINALS = {
    "north": 0, "north-northeast": 22.5, "northeast": 45, "east-northeast": 67.5, "east": 90,
    "east-southeast": 112.5, "southeast": 135, "south-southeast": 157.5, "south": 180,
    "south-southwest": 202.5, "southwest": 225, "west-southwest": 247.5, "west": 270,
    "west-northwest": 292.5, "northwest": 315, "north-northwest": 337.5,
}
ABBR = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
        "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}

_CARD = r"(north|south|east|west)(?:[\s-]?(north|south|east|west))?(?:[\s-]?(north|south|east|west))?"
# "direct" takes only verb endings: "directly north/downstream of ..." states a location
_VERB = (r"(?:look\w*|view\w*|fac\w*|point\w*|aim\w*|orient\w*|turn\w*|direct(?:ed|s|ing)?"
         r"|toward\w*)")
_FILL = r"(?:(?:to|towards?|the|due|slightly|generally|mostly|almost|roughly|approximately|more|in|a|direction|of)\s+)*"

RE_VERB_CARD = re.compile(rf"\b{_VERB}\s+{_FILL}{_CARD}(?:ward|erly|ern)?\b", re.I)
RE_PAREN_CARD = re.compile(rf"\(\s*(?:{_VERB}\s+)?{_FILL}{_CARD}(?:ward|erly)?\s*\)", re.I)
RE_CARD_FACING = re.compile(rf"\b{_CARD}(?:ward)?[\s-](?:facing|looking|pointing|view)\b", re.I)
RE_VERB_ABBR = re.compile(rf"(?i:\b{_VERB}\s+{_FILL})\b(N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW)\b")

RE_VERB_STREAM = re.compile(rf"\b{_VERB}\s+(?:\w+\s+){{0,3}}?(up|down)(?:stream|river)\b", re.I)
RE_STREAM_TAG = re.compile(r"(?:\b|-\s*)(up|down)(?:stream|river)\s*(?:camera|cam|view|\.|,|$|\))", re.I)
RE_STREAM_SIDE = re.compile(r"(up|down)stream\s+(?:side|face)\s+of", re.I)
RE_BANK = re.compile(r"\b(?:from|on|at)\s+(?:the\s+)?(left|right)\s+(?:edge\s+of\s+water|bank)\b|\b(LEW|REW|LB|RB)\b", re.I)


@dataclass
class Directive:
    kind: str           # 'cardinal' | 'downstream' | 'upstream' | 'bank_left' | 'bank_right'
    azimuth: float | None
    sigma: float
    text: str


def _card_to_az(groups) -> float | None:
    words = [g.lower() for g in groups if g]
    key = "-".join(words) if len(words) == 3 else "".join(words) if len(words) == 2 else words[0]
    if len(words) == 3:  # e.g. north-north-east -> north-northeast
        key = f"{words[0]}-{words[1]}{words[2]}"
    if key in CARDINALS:
        return float(CARDINALS[key])
    if len(words) == 2 and f"{words[1]}{words[0]}" in CARDINALS:  # "east north" -> northeast
        return float(CARDINALS[f"{words[1]}{words[0]}"])
    return None


def parse_description(desc: str) -> list[Directive]:
    desc = desc or ""
    out: list[Directive] = []
    seen_spans: list[tuple[int, int]] = []

    def add(m, d: Directive):
        if any(m.start() < e and s < m.end() for s, e in seen_spans):
            return
        seen_spans.append((m.start(), m.end()))
        out.append(d)

    for rx in (RE_VERB_CARD, RE_PAREN_CARD, RE_CARD_FACING):
        for m in rx.finditer(desc):
            az = _card_to_az(m.groups())
            if az is not None:
                add(m, Directive("cardinal", az, 25.0, m.group(0)))
    for m in RE_VERB_ABBR.finditer(desc):
        add(m, Directive("cardinal", float(ABBR[m.group(1)]), 25.0, m.group(0)))

    if not RE_STREAM_SIDE.search(desc):
        for m in RE_VERB_STREAM.finditer(desc):
            if re.search(r"\bacross\b", m.group(0), re.I):
                continue   # "looking across the upstream cross section": a cross-channel view
            add(m, Directive(m.group(1).lower() + "stream", None, 35.0, m.group(0)))
        if not any(d.kind.endswith("stream") for d in out):
            for m in RE_STREAM_TAG.finditer(desc):
                add(m, Directive(m.group(1).lower() + "stream", None, 45.0, m.group(0)))
    if not any(d.kind.endswith("stream") or d.kind == "cardinal" for d in out):
        for m in RE_BANK.finditer(desc):
            side = (m.group(1) or m.group(2) or "").upper()
            left = side.startswith("L")
            add(m, Directive("bank_left" if left else "bank_right", None, 60.0, m.group(0)))
    return out


def stated_azimuth(desc: str) -> float | None:
    """Explicit cardinal direction in the description (validation proxy), if unique."""
    az = {d.azimuth for d in parse_description(desc) if d.kind == "cardinal"}
    return az.pop() if len(az) == 1 else None


def run(ctx: Context, use_cardinal: bool = True) -> Evidence:
    grid = ctx.grid
    desc = ctx.cam.get("camDesc") or ""
    directives = parse_description(desc)
    ll = np.zeros_like(grid)
    used = []
    flow = ctx.flow
    for d in directives:
        mu = None
        if d.kind == "cardinal":
            if not use_cardinal:
                continue
            mu = d.azimuth
        elif flow is not None:
            fb = flow.downstream_bearing_deg
            mu = {"downstream": fb, "upstream": fb + 180.0,
                  "bank_left": fb + 90.0, "bank_right": fb - 90.0}.get(d.kind)
        if mu is None:
            continue
        ll += vonmises_ll(grid, mu % 360.0, d.sigma)
        used.append({"kind": d.kind, "azimuth": float(mu % 360.0), "sigma": d.sigma, "text": d.text})
    if flow is not None and 25.0 <= flow.distance_to_river_m <= 1000.0:
        ll += vonmises_ll(grid, flow.bearing_to_river_deg, 75.0)
        used.append({"kind": "river_in_view", "azimuth": flow.bearing_to_river_deg, "sigma": 75.0,
                     "text": f"river {flow.distance_to_river_m:.0f} m away"})
    params = {"directives": used, "stated_azimuth_deg": stated_azimuth(desc)}
    if flow is not None:
        params["flow_downstream_bearing_deg"] = flow.downstream_bearing_deg
        params["distance_to_river_m"] = flow.distance_to_river_m
    return Evidence("E1_metadata_prior", available=bool(used), ll_yaw=ll if used else None,
                    params=params, is_prior=True,
                    note="; ".join(u["kind"] for u in used) or "no usable directional metadata")
