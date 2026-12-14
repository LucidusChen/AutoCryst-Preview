"""Strict, dependency-free SHELX subset. Original observations remain byte-pinned."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re

ELEMENTS = tuple("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf".split())
MAX_MODEL_BYTES = 2 * 1024 * 1024
MAX_HKL_BYTES = 64 * 1024 * 1024
MAX_SITES = 2000
MAX_REFLECTIONS = 500000

class NativeInputError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(code + (": " + detail if detail else ""))

def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _numbers(fields):
    try:
        values = tuple(float(x) for x in fields)
    except (ValueError, OverflowError) as exc:
        raise NativeInputError("native_invalid_number") from exc
    if not all(math.isfinite(x) for x in values):
        raise NativeInputError("native_nonfinite_number")
    return values

@dataclass(frozen=True)
class Site:
    label: str
    element: str
    fractional: tuple[float, float, float]
    shelx_sof: float
    u_iso: float

@dataclass(frozen=True)
class Model:
    title: str
    wavelength: float
    cell: tuple[float, float, float, float, float, float]
    latt: int
    symmetry: tuple[str, ...]
    elements: tuple[str, ...]
    unit: tuple[float, ...]
    sites: tuple[Site, ...]
    scale: float = 1.0
    # The input weighting is retained; omitted WGHT uses SHELXL's a=0.1,b=0.
    weighting: tuple[float, float] = (0.1, 0.0)
    cell_zerr: tuple[float, ...] | None = None
    temperature: float | None = None
    controls: tuple[str, ...] = ()
    source_sha256: str = ""
    dispersion: tuple[tuple[str, float, float], ...] = ()

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class Observation:
    h: int
    k: int
    l: int
    intensity: float
    sigma: float
    batch: int | None = None

@dataclass(frozen=True)
class Reflections:
    rows: tuple[Observation, ...]
    original_text: str
    source_sha256: str

    def to_dict(self):
        return asdict(self)

# These have semantics beyond the first native MVP. Never silently discard them.
_UNSUPPORTED = frozenset("DISP ANIS PART RESI AFIX HFIX EXYZ EADP SADI DFIX DANG FLAT CHIV SIMU DELU RIGU ISOR BUMP SAME FREE BIND FVARX TWIN BASF EXTI SWAT ABIN MERG OMIT SHEL SUMP DAMP CGLS TREF TEXP PHAN HKLF5 MASK SOLV FRAG FEND FEND CONF DEFS NEUT SIZE WIGL MORE RTAB HTAB MPLA STIR STAG MOVE ACTA LIST BOND FMAP PLAN GRID L.S.X".split())
_TRAILER_KEYWORDS = frozenset({"TITL", "REM", "CELL", "ZERR", "LATT", "SYMM", "SFAC", "UNIT", "TREF", "L.S.", "PLAN", "HKLF", "END"})


def _logical_lines(text):
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not pending and (not stripped or stripped.startswith("!")):
            continue
        if not pending and stripped.split(maxsplit=1)[0].upper() in ("TITL", "REM"):
            yield stripped
            continue
        raw = raw.split("!", 1)[0].strip()
        if raw.endswith("="):
            pending += raw[:-1] + " "
            continue
        yield pending + raw
        pending = ""
    if pending:
        raise NativeInputError("native_unterminated_continuation")


def parse_model(text: str, *, allow_empty: bool = True, allow_disp: bool = False) -> Model:
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_MODEL_BYTES:
        raise NativeInputError("native_model_size_limit")
    values = {}
    symmetry, sites, controls, dispersion = [], [], [], []
    title = "Native backup engine"
    seen_labels = set()
    ended = False
    for line in _logical_lines(text):
        fields = line.split()
        if not fields:
            continue
        key = fields[0].upper()
        if key == "REM":
            continue
        if ended:
            raise NativeInputError("native_content_after_end", key)
        if key == "END":
            if len(fields) != 1:
                raise NativeInputError("native_invalid_end")
            ended = True
            continue
        if key == "DISP" and allow_disp:
            if len(fields) not in (4, 5):
                raise NativeInputError("native_invalid_disp", line)
            el = fields[1].strip().capitalize()
            if el not in ELEMENTS:
                raise NativeInputError("native_invalid_disp_element", el)
            fp, fdp = _numbers(fields[2:4])
            if len(fields) == 5:
                _numbers((fields[4],))
            dispersion.append((el, float(fp), float(fdp)))
            continue
        if key in _UNSUPPORTED or key.startswith(("+", "@")):
            raise NativeInputError("native_unsupported_instruction", key)
        if key == "TITL":
            title = line[4:].strip()
        elif key == "SYMM":
            expr = line[4:].strip()
            if not re.fullmatch(r"[xyzXYZ0-9+/, .-]+", expr):
                raise NativeInputError("native_invalid_symmetry")
            symmetry.append(expr)
        elif key in {"CELL", "ZERR", "LATT", "SFAC", "UNIT", "FVAR", "WGHT", "HKLF", "TEMP"}:
            if key in values:
                raise NativeInputError("native_duplicate_instruction", key)
            values[key] = tuple(fields[1:])
        elif key == "L.S.":
            if len(fields) != 2 or not fields[1].isdigit() or not 0 <= int(fields[1]) <= 1000:
                raise NativeInputError("native_unsupported_instruction", key)
            controls.append(line)
        else:
            if key.startswith("Q") and len(fields) >= 7:
                raise NativeInputError("native_q_peaks_not_model_sites", key)
            if (len(fields) != 7 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,3}", fields[0])
                    or not fields[1].isdigit()):
                raise NativeInputError("native_unsupported_instruction_or_atom", key)
            if key in seen_labels:
                raise NativeInputError("native_duplicate_site_label", key)
            seen_labels.add(key)
            sfac = values.get("SFAC", ())
            element_index = int(fields[1]) - 1
            if not 0 <= element_index < len(sfac):
                raise NativeInputError("native_invalid_sfac_index", key)
            x, y, z, sof, u = _numbers(fields[2:])
            if any(abs(v) >= 10 for v in (x, y, z)):
                raise NativeInputError("native_encoded_or_fixed_coordinate", key)
            if not 10 < sof <= 11:
                raise NativeInputError("native_refined_or_encoded_occupancy", key)
            if not 0 <= u <= 5:
                raise NativeInputError("native_nonisotropic_or_encoded_u", key)
            sites.append(Site(fields[0], sfac[element_index], (x, y, z), sof, u))
            if len(sites) > MAX_SITES:
                raise NativeInputError("native_site_count_limit")
    if not all(k in values for k in ("CELL", "LATT", "SFAC", "UNIT", "HKLF")):
        raise NativeInputError("native_missing_required_instruction")
    cell = _numbers(values["CELL"])
    if len(cell) != 7 or cell[0] <= 0 or any(x <= 0 for x in cell[1:4]) or any(not 0 < x < 180 for x in cell[4:]):
        raise NativeInputError("native_invalid_cell")
    latt_values = _numbers(values["LATT"])
    if len(latt_values) != 1 or int(latt_values[0]) != latt_values[0] or not 1 <= abs(latt_values[0]) <= 7:
        raise NativeInputError("native_invalid_latt")
    elements = values["SFAC"]
    if not elements or any(e not in ELEMENTS for e in elements) or len(set(elements)) != len(elements):
        raise NativeInputError("native_custom_or_invalid_sfac")
    unit = _numbers(values["UNIT"])
    if len(unit) != len(elements) or any(x < 0 for x in unit) or sum(unit) <= 0:
        raise NativeInputError("native_invalid_unit")
    if values["HKLF"] != ("4",):
        raise NativeInputError("native_only_plain_hklf4_supported")
    scale = _numbers(values.get("FVAR", ("1",)))
    if len(scale) != 1 or scale[0] <= 0:
        raise NativeInputError("native_nontrivial_free_variables")
    weight = _numbers(values.get("WGHT", ("0.1", "0")))
    if not 1 <= len(weight) <= 2 or any(x < 0 for x in weight):
        raise NativeInputError("native_unsupported_weighting")
    weight = weight if len(weight) == 2 else (weight[0], 0.0)
    zerr = _numbers(values["ZERR"]) if "ZERR" in values else None
    if zerr is not None and (len(zerr) != 7 or zerr[0] <= 0 or any(x < 0 for x in zerr[1:])):
        raise NativeInputError("native_invalid_zerr")
    temp = _numbers(values["TEMP"]) if "TEMP" in values else None
    if temp is not None and len(temp) != 1:
        raise NativeInputError("native_invalid_temperature")
    if not allow_empty and not sites:
        raise NativeInputError("native_model_has_no_sites")
    return Model(title, cell[0], cell[1:], int(latt_values[0]), tuple(symmetry), elements,
                 unit, tuple(sites), scale[0], weight, zerr, temp[0] if temp else None,
                 tuple(controls), digest(text), tuple(dispersion))


def write_model(model: Model, *, include_disp: bool = False) -> str:
    def fmt(values):
        return " ".join(format(x, ".15g") for x in values)
    lines = ["TITL " + model.title, "CELL " + fmt((model.wavelength,) + model.cell)]
    if model.cell_zerr is not None:
        lines.append("ZERR " + fmt(model.cell_zerr))
    lines.append("LATT " + str(model.latt))
    lines += ["SYMM " + op for op in model.symmetry]
    lines += ["SFAC " + " ".join(model.elements)]
    if include_disp:
        for el, fp, fdp in model.dispersion:
            lines.append(f"DISP {el} {fmt((fp, fdp))} 0")
    lines += ["UNIT " + fmt(model.unit)]
    if model.temperature is not None:
        lines.append("TEMP " + fmt((model.temperature,)))
    lines += list(model.controls)
    lines += ["WGHT " + fmt(model.weighting), "FVAR " + fmt((model.scale,))]
    for site in model.sites:
        lines.append(site.label + " " + str(model.elements.index(site.element) + 1) + " "
                     + fmt(site.fractional + (site.shelx_sof, site.u_iso)))
    lines += ["HKLF 4", "END"]
    text = "\n".join(lines) + "\n"
    parse_model(text, allow_disp=include_disp)  # Enforce the same export subset, never emit unchecked semantics.
    return text


def parse_hkl(text: str) -> Reflections:
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_HKL_BYTES:
        raise NativeInputError("native_hkl_size_limit")
    rows = []
    ended = False
    for line in text.splitlines():
        if not line.strip():
            continue
        if ended:
            keyword = line.split()[0].upper()
            if keyword in _TRAILER_KEYWORDS or keyword.startswith("_"):
                continue
            raise NativeInputError("native_hkl_data_after_terminator")
        if len(line) < 28:
            raise NativeInputError("native_hkl_fixed_width_required")
        try:
            indices = tuple(int(line[i:i+4]) for i in (0, 4, 8))
        except ValueError as exc:
            raise NativeInputError("native_invalid_miller_index") from exc
        obs, sigma = _numbers((line[12:20], line[20:28]))
        tail = line[28:32].strip()
        extra_tail = line[32:].strip()
        if extra_tail:
            raise NativeInputError("native_unsupported_hkl_columns")
        try:
            batch = int(tail) if tail else None
        except ValueError as exc:
            raise NativeInputError("native_unsupported_hkl_columns") from exc
        if batch is not None and (batch < 0 or batch > 999):
            raise NativeInputError("native_batch_or_heldout_hkl_not_supported")
        if indices == (0, 0, 0):
            if obs != 0 or sigma != 0:
                raise NativeInputError("native_nonzero_hkl_terminator")
            ended = True
            continue
        if sigma <= 0:
            raise NativeInputError("native_nonpositive_observation_sigma")
        rows.append(Observation(*indices, obs, sigma, batch))
        if len(rows) > MAX_REFLECTIONS:
            raise NativeInputError("native_reflection_count_limit")
    if not rows:
        raise NativeInputError("native_no_observations")
    return Reflections(tuple(rows), text, digest(text))
