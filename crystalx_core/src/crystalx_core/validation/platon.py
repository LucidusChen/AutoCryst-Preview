"""PLATON structure diagnostics: the invocation contract and the ALERT report.

## Invocation, from PLATON's own documentation

The README shipped with the owner's PLATON distribution (``platon_instruction/README``) states::

    platon -u sk5555.cif        ->  the check-output can be found in: sk5555.chk

and that ``check.def`` must be "present in the current directory" or located through the
``CHECKDEF`` environment variable. Later PLATON versions carry a built-in ``check.def`` and create
one in the current directory when none is found (Spek 2018, 2020). This adapter therefore runs
PLATON in an isolated stage directory with ``CHECKDEF`` *unset*, so a stale ``check.def`` elsewhere
on the machine cannot be picked up silently, and whatever PLATON writes stays inside the run.

``platon_special`` -- the build without X11 graphics, intended for validation -- is preferred, with
the standard ``platon`` as fallback; ``DISPLAY`` is removed either way.

## Prerequisites, made explicit

* ``<stem>.cif`` -- **required**. Written by SHELXL when ``ACTA`` is set.
* ``<stem>.fcf`` -- **required by this workflow**. Spek (Acta Cryst. C82, 2026) notes that when no
  FCF is present PLATON "launches an external SHELXL job to reconstruct the final refinement
  result". On this machine that would be a second, uncontrolled x86_64 process outside the run's
  limits and provenance, so a missing FCF *blocks* the diagnostic with an explanation instead.

## The report

``.chk`` lines carrying ALERTs include prefixed checkCIF codes such as ``PLAT220_ALERT_2_C``
and locally observed three-digit codes such as ``220_ALERT_2_C``: a code, an alert *type* 1-5,
and a *level* A/B/C/G. Selected local patterns have been checked, but overall dialect coverage
remains unverified. The parser keeps an unrecognised ALERT-line sample and sets
``format_verified=False``.

An ALERT is a prompt to look, not a verdict. Zero level-A alerts on a four-cycle isotropic skeleton
is not validation, and the user interface says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from crystalx_core.tools.runner import ResourceLimits

__all__ = [
    "PlatonAlert",
    "HooftEstimate",
    "PlatonReport",
    "PlatonSettings",
    "validation_prerequisites",
    "parse_hooft_text",
    "parse_chk",
    "parse_chk_text",
    "ALERT_LEVEL_MEANING",
]

_ALERT = re.compile(r"^\s*([A-Z][A-Z0-9]{2,7}|[0-9]{3})_ALERT_([1-5])_([ABCG])\b\s*(.*?)\s*$")
_CHIRALITY_ALERT_CODES = frozenset(
    {
        "PLAT032", "PLAT033", "PLAT034", "PLAT790", "PLAT791", "PLAT792", "PLAT793", "PLAT794",
        "PLAT919", "PLAT920",
        "032", "033", "034", "790", "791", "792", "793", "794", "919", "920",
    }
)
_HOOFT_Y = re.compile(r"Hooft\s+y\s*=\s*([-+]?[0-9.]+)\s*(?:\(\s*([0-9.]+)\s*\))?", re.IGNORECASE)
_HOOFT_G = re.compile(r"\bG\s*=\s*([-+]?[0-9.]+)\s*(?:\(\s*([0-9.]+)\s*\))?")
_HOOFT_P2 = re.compile(r"P2\s*\(\s*true\s*\)\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE)
_HOOFT_P3_TRUE = re.compile(r"P3\s*\(\s*true\s*\)\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE)
_HOOFT_P3_RAC = re.compile(r"P3\s*\(\s*rac[- ]?twin\s*\)\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE)
_HOOFT_P3_FALSE = re.compile(r"P3\s*\(\s*false\s*\)\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE)
_BIJVOET_PAIRS = re.compile(r"(?:Bijvoet\s+Pairs|Pairs\s+used)\s*[:=]?\s*(\d+)", re.IGNORECASE)
_HOOFT_HINT = re.compile(r"\b(?:Hooft|Bijvoet|P2\(true\)|P3\(true\)|P3\(rac)\b", re.IGNORECASE)

#: The conventional checkCIF meanings, for display only.
ALERT_LEVEL_MEANING = {
    "A": "most likely a serious problem; resolve or explain",
    "B": "a potentially serious problem; consider carefully",
    "C": "check; ensure it is not caused by an omission or oversight",
    "G": "general information; check that it is not something unexpected",
}


def _parse_esd(val_s: str, su_s: str | None) -> tuple[float, float | None]:
    val = float(val_s)
    if su_s is None or not su_s.strip():
        return val, None
    s = su_s.strip()
    if "." in s:
        return val, float(s)
    digits = int(s)
    if "." in val_s:
        return val, digits * (10.0 ** (-len(val_s.split(".", 1)[1])))
    return val, float(digits)


@dataclass(frozen=True)
class PlatonSettings:
    timeout_s: float = 600.0
    limits: ResourceLimits | None = None

    def to_record(self) -> dict[str, object]:
        return {
            "timeout_s": self.timeout_s,
            "limits": self.limits.to_record() if self.limits else None,
            "argv_shape": ["<platon>", "-u", "<stem>.cif"],
            "env_unset": ["DISPLAY", "CHECKDEF"],
        }


@dataclass(frozen=True)
class PlatonAlert:
    code: str
    alert_type: int
    level: str
    text: str

    @property
    def token(self) -> str:
        return f"{self.code}_ALERT_{self.alert_type}_{self.level}"


@dataclass(frozen=True)
class HooftEstimate:
    """Bayesian Bijvoet-pair (Hooft y / G / P2 / P3) statistics from PLATON output."""

    y: float | None = None
    su: float | None = None
    g_value: float | None = None
    g_su: float | None = None
    p2_true: float | None = None
    p3_true: float | None = None
    p3_rac_twin: float | None = None
    p3_false: float | None = None
    n_bijvoet_pairs: int | None = None
    raw_lines: tuple[str, ...] = ()
    format_verified: bool = False

    def to_record(self) -> dict[str, object]:
        return {
            "y": self.y,
            "su": self.su,
            "g_value": self.g_value,
            "g_su": self.g_su,
            "p2_true": self.p2_true,
            "p3_true": self.p3_true,
            "p3_rac_twin": self.p3_rac_twin,
            "p3_false": self.p3_false,
            "n_bijvoet_pairs": self.n_bijvoet_pairs,
            "raw_lines": list(self.raw_lines),
            "format_verified": self.format_verified,
        }


@dataclass(frozen=True)
class PlatonReport:
    source: Path | None
    alerts: tuple[PlatonAlert, ...] = ()
    hooft: HooftEstimate | None = None
    format_verified: bool = False
    lines_read: int = 0
    unrecognised_sample: tuple[str, ...] = field(default_factory=tuple)

    def count(self, level: str) -> int:
        return sum(1 for a in self.alerts if a.level == level)

    @property
    def counts(self) -> dict[str, int]:
        return {level: self.count(level) for level in "ABCG"}

    @property
    def chirality_alerts(self) -> tuple[PlatonAlert, ...]:
        return tuple(a for a in self.alerts if a.code.upper() in _CHIRALITY_ALERT_CODES)

    def to_record(self) -> dict[str, object]:
        return {
            "counts": self.counts,
            "alerts": [
                {"token": a.token, "level": a.level, "type": a.alert_type, "text": a.text}
                for a in self.alerts
            ],
            "chirality_alerts": [a.token for a in self.chirality_alerts],
            "hooft": self.hooft.to_record() if self.hooft is not None else None,
            "format_verified": self.format_verified,
            "lines_read": self.lines_read,
            "unrecognised_sample": list(self.unrecognised_sample),
            "meaning": ALERT_LEVEL_MEANING,
        }


def validation_prerequisites(workdir: Path, stem: str) -> list[str]:
    """Return one human-readable reason per missing prerequisite. Empty means ready."""
    missing: list[str] = []
    if not (workdir / f"{stem}.cif").is_file():
        missing.append(
            f"{stem}.cif is missing. PLATON validates a CIF; SHELXL writes one only when ACTA is "
            "set and the refinement completes."
        )
    if not (workdir / f"{stem}.fcf").is_file():
        missing.append(
            f"{stem}.fcf is missing. Without it PLATON would launch its own external SHELXL job "
            "to regenerate structure factors -- an uncontrolled process outside this run's limits "
            "and provenance -- so the diagnostic is blocked instead. SHELXL writes the FCF when "
            "LIST 4 is set."
        )
    return missing


def parse_hooft_text(text: str) -> HooftEstimate | None:
    """Parse PLATON Hooft y / G / P2 / P3 Bayesian Bijvoet statistics from .chk/.lis text."""
    y = su = g_val = g_su = p2_t = p3_t = p3_r = p3_f = None
    n_pairs: int | None = None
    raw: list[str] = []

    for line in text.splitlines():
        matched_line = False
        if (m := _HOOFT_Y.search(line)) is not None:
            y, su = _parse_esd(m.group(1), m.group(2))
            matched_line = True
        if (m := _HOOFT_G.search(line)) is not None and ("hooft" in line.lower() or "bijvoet" in line.lower() or "p2(" in line.lower() or "g =" in line.lower()):
            g_val, g_su = _parse_esd(m.group(1), m.group(2))
            matched_line = True
        if (m := _HOOFT_P2.search(line)) is not None:
            p2_t = float(m.group(1))
            matched_line = True
        if (m := _HOOFT_P3_TRUE.search(line)) is not None:
            p3_t = float(m.group(1))
            matched_line = True
        if (m := _HOOFT_P3_RAC.search(line)) is not None:
            p3_r = float(m.group(1))
            matched_line = True
        if (m := _HOOFT_P3_FALSE.search(line)) is not None:
            p3_f = float(m.group(1))
            matched_line = True
        if (m := _BIJVOET_PAIRS.search(line)) is not None:
            n_pairs = int(m.group(1))
            matched_line = True
        if (matched_line or _HOOFT_HINT.search(line)) and len(raw) < 12:
            raw.append(line.strip())

    # Derive y = (1 - G) / 2 when only G is reported (Hooft et al., J. Appl. Cryst. 2008).
    if y is None and g_val is not None:
        y = (1.0 - g_val) / 2.0
        if g_su is not None:
            su = g_su / 2.0

    if all(v is None for v in (y, g_val, p2_t, p3_t, p3_r, p3_f, n_pairs)):
        return None
    return HooftEstimate(
        y=y,
        su=su,
        g_value=g_val,
        g_su=g_su,
        p2_true=p2_t,
        p3_true=p3_t,
        p3_rac_twin=p3_r,
        p3_false=p3_f,
        n_bijvoet_pairs=n_pairs,
        raw_lines=tuple(dict.fromkeys(raw)),
    )


def parse_chk(path: Path) -> PlatonReport:
    if not path.is_file():
        return PlatonReport(source=path)
    return parse_chk_text(path.read_text(encoding="utf-8", errors="replace"), source=path)


def parse_chk_text(text: str, *, source: Path | None = None) -> PlatonReport:
    alerts: list[PlatonAlert] = []
    unrecognised: list[str] = []
    lines = text.splitlines()
    for line in lines:
        match = _ALERT.match(line)
        if match:
            alerts.append(
                PlatonAlert(
                    code=match.group(1),
                    alert_type=int(match.group(2)),
                    level=match.group(3),
                    text=match.group(4),
                )
            )
        elif "ALERT" in line.upper() and len(unrecognised) < 20:
            unrecognised.append(line.strip())
    return PlatonReport(
        source=source,
        alerts=tuple(alerts),
        hooft=parse_hooft_text(text),
        lines_read=len(lines),
        unrecognised_sample=tuple(unrecognised),
    )
