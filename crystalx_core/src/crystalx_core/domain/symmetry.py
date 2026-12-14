"""Symmetry facts that can be decided exactly, from a SHELX instruction file alone.

This module deliberately does **not** try to be a symmetry engine. It answers one question, and
answers it exactly:

    Does the declared space group contain any improper operation?

That question needs nothing but the ``LATT`` sign and the rotation part of each ``SYMM`` record, and
it decides a hard physical constraint:

    **A homochiral material cannot crystallise in a space group containing an improper operation.**

An inversion centre, a mirror, a glide plane or a rotoinversion axis all map a molecule onto its
mirror image. If every molecule in the crystal has the same handedness -- which is true of any
peptide built from L-amino acids, and of any enantiopure ligand -- there is nothing for those
operations to map onto. The 65 space groups that contain only proper rotations are the **Sohncke**
groups; a homochiral crystal must be in one of them.

A hand-authored synthetic example with ``LATT 1`` is centrosymmetric even when every explicit
``SYMM`` record is a proper rotation: SHELX adds inversion implicitly. A declared homochiral
prior therefore requires review of that input symmetry. This generic constraint does not infer
the correct space group or replace examination of diffraction evidence.

## What ``LATT`` means

The magnitude selects the centring; the **sign** carries the inversion centre:

* positive -- the space group is centrosymmetric, and the inversion centre is *not* listed among
  the ``SYMM`` records because SHELX adds it implicitly.
* negative -- no inversion centre is added.

So a positive ``LATT`` settles the question on its own. A negative ``LATT`` does not: the group may
still contain a mirror or a glide, which will appear as a ``SYMM`` record whose rotation part has
determinant -1.
"""

from __future__ import annotations

import enum
from itertools import product
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

__all__ = [
    "SymmetryOperator",
    "ImproperOperation",
    "ChiralityCompatibility",
    "SpaceGroupSymmetry",
    "ProperSubgroupSuggestion",
    "PseudoSymmetryOp",
    "AnchorPseudoSymmetryReport",
    "parse_symm",
    "format_symm",
    "expand_space_group",
    "polar_origin_axes",
    "proper_subgroup",
    "anchor_pseudo_symmetry",
    "analyse_symmetry",
    "LATT_CENTRING",
    "LATT_CENTRING_VECTORS",
]

#: ``abs(LATT)`` to the centring letter it selects. Only used for reporting.
LATT_CENTRING: dict[int, str] = {
    1: "P", 2: "I", 3: "R (rhombohedral obverse on hexagonal axes)", 4: "F",
    5: "A", 6: "B", 7: "C",
}

#: Exact centring translation vectors for ``abs(LATT)`` 1..7.
LATT_CENTRING_VECTORS: dict[int, tuple[tuple[Fraction, Fraction, Fraction], ...]] = {
    1: ((Fraction(0), Fraction(0), Fraction(0)),),
    2: ((Fraction(0), Fraction(0), Fraction(0)), (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2))),
    3: (
        (Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(2, 3), Fraction(1, 3), Fraction(1, 3)),
        (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)),
    ),
    4: (
        (Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(0), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(0)),
    ),
    5: ((Fraction(0), Fraction(0), Fraction(0)), (Fraction(0), Fraction(1, 2), Fraction(1, 2))),
    6: ((Fraction(0), Fraction(0), Fraction(0)), (Fraction(1, 2), Fraction(0), Fraction(1, 2))),
    7: ((Fraction(0), Fraction(0), Fraction(0)), (Fraction(1, 2), Fraction(1, 2), Fraction(0))),
}

_TERM_RE = re.compile(
    r"""(?P<sign>[+-]?)\s*
        (?:
            (?P<num>\d+)\s*/\s*(?P<den>\d+)     # 1/2
          | (?P<dec>\d*\.\d+)                   # 0.5
          | (?P<int>\d+)(?!\s*[/xyzXYZ])        # bare integer translation
        )?
        \s*(?P<axis>[xyzXYZ])?
    """,
    re.VERBOSE,
)


class ImproperOperation(str, enum.Enum):
    """The kind of improper operation found, named the way a crystallographer would name it."""

    INVERSION_CENTRE = "inversion_centre"
    """From a positive ``LATT``. SHELX adds it implicitly; it is never a ``SYMM`` record."""

    MIRROR_OR_GLIDE = "mirror_or_glide"
    """Rotation part has determinant -1 and is an involution: a mirror, or a glide if it
    carries a translation."""

    ROTOINVERSION = "rotoinversion"
    """Determinant -1 but not an involution: a -3, -4 or -6 axis."""


class ChiralityCompatibility(str, enum.Enum):
    """Whether the declared group can hold a homochiral structure."""

    SOHNCKE = "sohncke"
    """Only proper rotations. A homochiral material can crystallise here."""

    CONTAINS_IMPROPER = "contains_improper"
    """At least one improper operation. **Impossible** for a homochiral material."""

    UNKNOWN = "unknown"
    """No ``LATT`` was declared, so the question cannot be decided from this file."""


@dataclass(frozen=True)
class SymmetryOperator:
    """One ``SYMM`` record, split into its rotation matrix and translation vector.

    ``rotation`` is a 3x3 integer matrix in row-major order. SHELX operators are always integral in
    the crystallographic basis, so no floating point is involved and the determinant is exact.
    """

    text: str
    rotation: tuple[tuple[int, int, int], ...]
    translation: tuple[Fraction, Fraction, Fraction]

    @property
    def determinant(self) -> int:
        """+1 for a proper rotation, -1 for an improper one. Exact; never rounded."""
        (a, b, c), (d, e, f), (g, h, i) = self.rotation
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

    @property
    def is_proper(self) -> bool:
        return self.determinant == 1

    @property
    def is_identity(self) -> bool:
        return self.rotation == ((1, 0, 0), (0, 1, 0), (0, 0, 1)) and not any(self.translation)

    @property
    def has_translation(self) -> bool:
        return any(t % 1 != 0 for t in self.translation)

    def improper_kind(self) -> ImproperOperation | None:
        """Classify an improper operation, or ``None`` when the operator is proper."""
        if self.is_proper:
            return None
        squared = _matmul(self.rotation, self.rotation)
        if squared == ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            return ImproperOperation.MIRROR_OR_GLIDE
        return ImproperOperation.ROTOINVERSION


@dataclass(frozen=True)
class SpaceGroupSymmetry:
    """What the instruction file's ``LATT``/``SYMM`` records amount to."""

    latt: int | None
    operators: tuple[SymmetryOperator, ...]
    compatibility: ChiralityCompatibility
    improper_operations: tuple[ImproperOperation, ...]
    unparsed: tuple[str, ...] = ()
    """``SYMM`` records that could not be parsed. Their presence forces ``UNKNOWN`` rather than a
    confident ``SOHNCKE``, because an unread operator might be the improper one."""

    @property
    def centring(self) -> str | None:
        if self.latt is None:
            return None
        return LATT_CENTRING.get(abs(self.latt))

    @property
    def is_centrosymmetric(self) -> bool | None:
        """``None`` when no ``LATT`` was declared -- absence is not evidence of absence."""
        if self.latt is None:
            return None
        return self.latt > 0

    @property
    def is_trivially_sohncke(self) -> bool:
        """True for ``P1``: Sohncke because it imposes no symmetry at all.

        This distinction matters when the verdict is used as reassurance. ``P1`` passes a chirality
        check the way an empty list passes "contains no negative numbers" -- correctly, and without
        telling you anything. A reduction left in ``P1`` is usually a decision to *postpone* the
        space group, not a determination of it, so a pass here is not evidence that the symmetry is
        right. It only means nothing has been asserted that is wrong.
        """
        return (
            self.compatibility is ChiralityCompatibility.SOHNCKE
            and not self.operators
            and self.latt is not None
            and abs(self.latt) == 1
        )

    def explain(self) -> str:
        """One sentence a crystallographer can check, naming the evidence."""
        if self.compatibility is ChiralityCompatibility.UNKNOWN:
            if self.latt is None:
                return "No LATT record, so the presence of an inversion centre is undeclared."
            return (
                f"{len(self.unparsed)} SYMM record(s) could not be parsed, so the group cannot be "
                "classified with confidence."
            )
        if self.is_trivially_sohncke:
            return (
                "LATT -1 with no SYMM records is P1, which imposes no symmetry at all. It is "
                "Sohncke trivially, so nothing here contradicts a homochiral structure -- but "
                "nothing here confirms the symmetry either. A reduction left in P1 has postponed "
                "the space group rather than determined it."
            )
        if self.compatibility is ChiralityCompatibility.SOHNCKE:
            return (
                f"LATT {self.latt} is negative (no inversion centre) and all {len(self.operators)} "
                "SYMM operator(s) are proper rotations, so this is a Sohncke group."
            )
        reasons: list[str] = []
        if self.is_centrosymmetric:
            reasons.append(f"LATT {self.latt} is positive, which adds an inversion centre")
        for op in self.operators:
            kind = op.improper_kind()
            if kind is not None:
                reasons.append(f"SYMM {op.text!r} has determinant -1 ({kind.value})")
        return "; ".join(reasons) + "."

    def proper_subgroup(self) -> "ProperSubgroupSuggestion | None":
        """Return the maximal orientation-preserving Sohncke subgroup if improper ops exist."""
        if self.latt is None or self.unparsed:
            return None
        return proper_subgroup(self.latt, tuple(op.text for op in self.operators))


def _matmul(
    a: tuple[tuple[int, int, int], ...], b: tuple[tuple[int, int, int], ...]
) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3)) for r in range(3)
    )


def parse_symm(text: str) -> SymmetryOperator | None:
    """Parse one ``SYMM`` record such as ``-x, y+1/2, -z``.

    Returns ``None`` rather than raising when the record cannot be read, so that an exotic operator
    downgrades the verdict to ``UNKNOWN`` instead of crashing a diagnosis. SHELX writes the three
    components comma-separated; some files use spaces, which is also accepted.
    """
    body = text.strip()
    if body.upper().startswith("SYMM"):
        body = body[4:].strip()
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != 3:
        parts = [p for p in re.split(r"\s+", body) if p]
        if len(parts) != 3:
            return None

    rows: list[tuple[int, int, int]] = []
    shifts: list[Fraction] = []
    for part in parts:
        row, shift = _parse_component(part)
        if row is None:
            return None
        rows.append(row)
        shifts.append(shift)

    return SymmetryOperator(
        text=body,
        rotation=(rows[0], rows[1], rows[2]),
        translation=(shifts[0], shifts[1], shifts[2]),
    )


def _parse_component(part: str) -> tuple[tuple[int, int, int] | None, Fraction]:
    """Split one component (``-x+1/2``) into its axis coefficients and its translation."""
    coefficients = [0, 0, 0]
    shift = Fraction(0)
    cursor = 0
    text = part.replace(" ", "")
    if not text:
        return None, shift

    # Walk the string with an explicit cursor and refuse any gap. Scanning with ``finditer`` and
    # only checking the final end position lets unmatched characters slip through silently:
    # "3x" would match the "x" at position 1, end at 2 == len, and be accepted as "+x" with the
    # coefficient 3 quietly discarded. A wrong operator is worse than an unread one.
    while cursor < len(text):
        match = _TERM_RE.match(text, cursor)
        if match is None or match.end() == match.start():
            return None, shift
        cursor = match.end()
        sign = -1 if match.group("sign") == "-" else 1
        axis = match.group("axis")

        if match.group("num") is not None:
            magnitude = Fraction(int(match.group("num")), int(match.group("den")))
        elif match.group("dec") is not None:
            magnitude = Fraction(match.group("dec")).limit_denominator(24)
        elif match.group("int") is not None:
            magnitude = Fraction(int(match.group("int")))
        else:
            magnitude = Fraction(1)

        if axis is None:
            shift += sign * magnitude
        else:
            index = "xyz".index(axis.lower())
            # A coefficient other than +/-1 is not a SHELX operator; refuse rather than round.
            if magnitude != 1:
                return None, shift
            coefficients[index] += sign

    if all(c == 0 for c in coefficients) and shift == 0:
        return None, shift
    if any(abs(c) > 1 for c in coefficients):
        return None, shift
    return (coefficients[0], coefficients[1], coefficients[2]), shift


def analyse_symmetry(latt: int | None, symm: tuple[str, ...] | list[str]) -> SpaceGroupSymmetry:
    """Decide whether the declared group is Sohncke.

    The identity is implicit in SHELX and is not listed; a group with no ``SYMM`` records at all is
    ``P1`` (``LATT -1``) or ``P-1`` (``LATT 1``), and both are handled correctly by the ``LATT``
    sign alone.
    """
    operators: list[SymmetryOperator] = []
    unparsed: list[str] = []
    for record in symm:
        parsed = parse_symm(record)
        if parsed is None:
            unparsed.append(record)
        else:
            operators.append(parsed)

    improper: list[ImproperOperation] = []
    if latt is not None and latt > 0:
        improper.append(ImproperOperation.INVERSION_CENTRE)
    for op in operators:
        kind = op.improper_kind()
        if kind is not None:
            improper.append(kind)

    if improper:
        # An improper operation that WAS read is decisive even if others were not; you cannot
        # un-find a mirror.
        compatibility = ChiralityCompatibility.CONTAINS_IMPROPER
    elif latt is None or unparsed:
        compatibility = ChiralityCompatibility.UNKNOWN
    else:
        compatibility = ChiralityCompatibility.SOHNCKE

    return SpaceGroupSymmetry(
        latt=latt,
        operators=tuple(operators),
        compatibility=compatibility,
        improper_operations=tuple(dict.fromkeys(improper)),
        unparsed=tuple(unparsed),
    )


_IDENTITY_ROT: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_INVERSION_ROT: tuple[tuple[int, int, int], ...] = ((-1, 0, 0), (0, -1, 0), (0, 0, -1))


def _neg_mat(r: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
    return tuple(tuple(-v for v in row) for row in r)


def _matvec_frac(
    r: tuple[tuple[int, int, int], ...], t: tuple[Fraction, Fraction, Fraction]
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2],
        r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2],
        r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2],
    )


def _mod1_frac(t: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    return (t[0] % Fraction(1), t[1] % Fraction(1), t[2] % Fraction(1))


def _compose_ops(a: SymmetryOperator, b: SymmetryOperator) -> SymmetryOperator:
    rot = _matmul(a.rotation, b.rotation)
    rb_t = _matvec_frac(a.rotation, b.translation)
    trans = _mod1_frac((rb_t[0] + a.translation[0], rb_t[1] + a.translation[1], rb_t[2] + a.translation[2]))
    return SymmetryOperator(text="", rotation=rot, translation=trans)


def format_symm(op: SymmetryOperator) -> str:
    """Format a :class:`SymmetryOperator` into canonical SHELX ``SYMM`` notation."""
    axes = ("x", "y", "z")
    parts: list[str] = []
    for row, shift in zip(op.rotation, op.translation):
        t = shift % Fraction(1)
        terms: list[str] = []
        if t != 0:
            terms.append(f"{t.numerator}/{t.denominator}" if t.denominator != 1 else str(t.numerator))
        for coef, ax in zip(row, axes):
            if coef == 0:
                continue
            if coef == 1:
                terms.append(f"+{ax}" if terms else ax)
            elif coef == -1:
                terms.append(f"-{ax}")
            else:
                terms.append(f"{coef:+d}*{ax}" if terms else f"{coef}*{ax}")
        parts.append("".join(terms) or "0")
    return ", ".join(parts)


def expand_space_group(
    latt: int | None,
    symm: tuple[str, ...] | list[str],
    *,
    include_centring: bool = True,
    max_ops: int = 192,
) -> tuple[SymmetryOperator, ...]:
    """Compute exact finite group closure from SHELX ``LATT`` and ``SYMM`` records."""
    if latt is None or abs(latt) not in LATT_CENTRING_VECTORS:
        raise ValueError(f"Unsupported or missing LATT code: {latt!r}")

    generators: list[SymmetryOperator] = [
        SymmetryOperator(
            text="x, y, z",
            rotation=_IDENTITY_ROT,
            translation=(Fraction(0), Fraction(0), Fraction(0)),
        )
    ]
    for raw in symm:
        parsed = parse_symm(raw)
        if parsed is None:
            raise ValueError(f"Unparseable SYMM record: {raw!r}")
        t = _mod1_frac(parsed.translation)
        generators.append(SymmetryOperator(text=parsed.text, rotation=parsed.rotation, translation=t))

    if latt > 0:
        generators.append(
            SymmetryOperator(
                text="-x, -y, -z",
                rotation=_INVERSION_ROT,
                translation=(Fraction(0), Fraction(0), Fraction(0)),
            )
        )

    if include_centring:
        for vec in LATT_CENTRING_VECTORS[abs(latt)]:
            if any(vec):
                generators.append(
                    SymmetryOperator(text="", rotation=_IDENTITY_ROT, translation=vec)
                )

    closed: dict[tuple[tuple[tuple[int, int, int], ...], tuple[Fraction, Fraction, Fraction]], SymmetryOperator] = {}
    queue: list[SymmetryOperator] = []
    for gen in generators:
        key = (gen.rotation, gen.translation)
        if key not in closed:
            op = SymmetryOperator(
                text=format_symm(gen),
                rotation=gen.rotation,
                translation=gen.translation,
            )
            closed[key] = op
            queue.append(op)

    idx = 0
    while idx < len(queue):
        cur = queue[idx]
        idx += 1
        for gen in generators:
            prod = _compose_ops(cur, gen)
            key = (prod.rotation, prod.translation)
            if key not in closed:
                if len(closed) >= max_ops:
                    raise ValueError(f"Space-group closure exceeded max_ops={max_ops}")
                op = SymmetryOperator(
                    text=format_symm(prod),
                    rotation=prod.rotation,
                    translation=prod.translation,
                )
                closed[key] = op
                queue.append(op)

    # Canonical deterministic order: identity first, then sorted by (not is_proper, rotation, translation).
    ordered = sorted(
        closed.values(),
        key=lambda o: (
            not o.is_identity,
            not o.is_proper,
            o.rotation,
            tuple(float(v) for v in o.translation),
        ),
    )
    return tuple(ordered)


def polar_origin_axes(operators: Sequence[SymmetryOperator]) -> tuple[str, ...]:
    """Return crystallographic axes ``('x'|'y'|'z')`` left invariant by every rotation in ``operators``."""
    axes: list[str] = []
    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for i, name in enumerate(("x", "y", "z")):
        e = basis[i]
        if all(
            tuple(row[i] for row in op.rotation) == e
            for op in operators
        ):
            axes.append(name)
    return tuple(axes)


@dataclass(frozen=True)
class ProperSubgroupSuggestion:
    """Maximal orientation-preserving (Sohncke) index-2 subgroup of an improper space group."""

    source_latt: int
    source_symm: tuple[str, ...]
    subgroup_latt: int
    subgroup_symm: tuple[str, ...]
    index: int
    z_prime_multiplier: int
    dropped_improper_symm: tuple[str, ...]
    coset_representative: SymmetryOperator | None
    candidate_twin_laws: tuple[tuple[tuple[int, int, int], ...], ...]
    subgroup_hm_name: str | None = None
    preserves_hkl_indexing: bool = True

    def to_record(self) -> dict[str, object]:
        return {
            "source_latt": self.source_latt,
            "source_symm": list(self.source_symm),
            "subgroup_latt": self.subgroup_latt,
            "subgroup_symm": list(self.subgroup_symm),
            "index": self.index,
            "z_prime_multiplier": self.z_prime_multiplier,
            "dropped_improper_symm": list(self.dropped_improper_symm),
            "coset_representative": format_symm(self.coset_representative)
            if self.coset_representative is not None
            else None,
            "candidate_twin_laws": [
                [list(row) for row in mat] for mat in self.candidate_twin_laws
            ],
            "subgroup_hm_name": self.subgroup_hm_name,
            "preserves_hkl_indexing": self.preserves_hkl_indexing,
        }


def _lookup_hm_name(latt: int, symm: tuple[str, ...]) -> str | None:
    try:
        import gemmi

        ops = [gemmi.Op("x,y,z"), *(gemmi.Op(s) for s in symm)]
        group = gemmi.GroupOps(ops)
        cen_map = {
            1: [[0, 0, 0]],
            2: [[0, 0, 0], [12, 12, 12]],
            3: [[0, 0, 0], [16, 8, 8], [8, 16, 16]],
            4: [[0, 0, 0], [0, 12, 12], [12, 0, 12], [12, 12, 0]],
            5: [[0, 0, 0], [0, 12, 12]],
            6: [[0, 0, 0], [12, 0, 12]],
            7: [[0, 0, 0], [12, 12, 0]],
        }
        group.cen_ops = cen_map[abs(latt)]
        group.add_missing_elements()
        if latt > 0:
            group.add_inversion()
        sg = gemmi.find_spacegroup_by_ops(group)
        return sg.hm if sg is not None else None
    except Exception:
        return None


def proper_subgroup(
    latt: int | None, symm: tuple[str, ...] | list[str]
) -> ProperSubgroupSuggestion | None:
    """Derive the exact index-2 orientation-preserving Sohncke subgroup and lost Laue twin laws.

    Returns ``None`` if the input space group is already Sohncke or cannot be expanded.
    """
    if latt is None or abs(latt) not in LATT_CENTRING_VECTORS:
        return None
    try:
        full_ops = expand_space_group(latt, symm, include_centring=True)
    except ValueError:
        return None

    proper = [op for op in full_ops if op.is_proper]
    improper = [op for op in full_ops if not op.is_proper]
    if not improper:
        return None
    if len(full_ops) != 2 * len(proper):
        return None

    centring = LATT_CENTRING_VECTORS[abs(latt)]
    sub_latt = -abs(latt)

    # Reduce proper operations modulo centring vectors to minimal non-identity SHELX SYMM lines.
    seen_cosets: set[tuple[tuple[tuple[int, int, int], ...], tuple[Fraction, Fraction, Fraction]]] = set()
    sub_symm_ops: list[SymmetryOperator] = []
    for op in proper:
        if op.rotation == _IDENTITY_ROT and op.translation in centring:
            continue
        coset_keys = [
            (op.rotation, _mod1_frac((op.translation[0] + c[0], op.translation[1] + c[1], op.translation[2] + c[2])))
            for c in centring
        ]
        if any(k in seen_cosets for k in coset_keys):
            continue
        seen_cosets.update(coset_keys)
        sub_symm_ops.append(op)

    # Reduce dropped improper operations modulo centring for concise reporting.
    seen_imp: set[tuple[tuple[tuple[int, int, int], ...], tuple[Fraction, Fraction, Fraction]]] = set()
    dropped_ops: list[SymmetryOperator] = []
    for op in improper:
        coset_keys = [
            (op.rotation, _mod1_frac((op.translation[0] + c[0], op.translation[1] + c[1], op.translation[2] + c[2])))
            for c in centring
        ]
        if any(k in seen_imp for k in coset_keys):
            continue
        seen_imp.update(coset_keys)
        dropped_ops.append(op)

    # Exact Laue-class lost proper twin laws: L+ = P(G+) U {-R : R in P(G-)}.
    proper_rots = {op.rotation for op in proper}
    laue_proper_rots = proper_rots | {_neg_mat(op.rotation) for op in improper}
    lost_rots = sorted(laue_proper_rots - proper_rots)
    twin_laws: list[tuple[tuple[int, int, int], ...]] = []
    covered_rots: set[tuple[tuple[int, int, int], ...]] = set()
    for rot in lost_rots:
        if rot in covered_rots:
            continue
        twin_laws.append(rot)
        for p_rot in proper_rots:
            covered_rots.add(_matmul(rot, p_rot))

    # Prefer -I as coset representative if present, else first pure mirror/dropped op.
    coset_rep = next((op for op in dropped_ops if op.rotation == _INVERSION_ROT), None)
    if coset_rep is None and dropped_ops:
        coset_rep = dropped_ops[0]

    sub_symm_texts = tuple(format_symm(op) for op in sub_symm_ops)
    hm_name = _lookup_hm_name(sub_latt, sub_symm_texts)

    return ProperSubgroupSuggestion(
        source_latt=latt,
        source_symm=tuple(symm),
        subgroup_latt=sub_latt,
        subgroup_symm=sub_symm_texts,
        index=2,
        z_prime_multiplier=2,
        dropped_improper_symm=tuple(format_symm(op) for op in dropped_ops),
        coset_representative=coset_rep,
        candidate_twin_laws=tuple(twin_laws),
        subgroup_hm_name=hm_name,
        preserves_hkl_indexing=True,
    )


def _det3(m: tuple[tuple[int, int, int], ...]) -> int:
    (a, b, c), (d, e, f), (g, h, i) = m
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _inv3_int(m: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
    d = _det3(m)
    if d not in (-1, 1):
        raise ValueError("Expected unimodular integer 3x3 matrix")
    rows = []
    for i in range(3):
        row = []
        for j in range(3):
            rr = [k for k in range(3) if k != j]
            cc = [k for k in range(3) if k != i]
            cof = ((-1) ** (i + j)) * (m[rr[0]][cc[0]] * m[rr[1]][cc[1]] - m[rr[0]][cc[1]] * m[rr[1]][cc[0]])
            row.append(cof * d)
        rows.append(tuple(row))
    return (rows[0], rows[1], rows[2])


def _apply_rot_float(
    r: tuple[tuple[int, int, int], ...], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    )


def _mod1_float(v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (v[0] % 1.0, v[1] % 1.0, v[2] % 1.0)


def _circular_mean_frac(points: Sequence[tuple[float, float, float]]) -> tuple[float, float, float]:
    if not points:
        return (0.0, 0.0, 0.0)
    out = []
    two_pi = 2.0 * math.pi
    for axis in range(3):
        s = sum(math.sin(two_pi * p[axis]) for p in points)
        c = sum(math.cos(two_pi * p[axis]) for p in points)
        if abs(s) < 1e-12 and abs(c) < 1e-12:
            out.append(points[0][axis] % 1.0)
        else:
            out.append((math.atan2(s, c) / two_pi) % 1.0)
    return (out[0], out[1], out[2])


def _periodic_dist_orth(
    orth: tuple[tuple[float, float, float], ...],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    from crystalx_core.geometry.model import frac_to_cart

    df = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    base = (df[0] - round(df[0]), df[1] - round(df[1]), df[2] - round(df[2]))
    best = float("inf")
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                cart = frac_to_cart(orth, (base[0] + sx, base[1] + sy, base[2] + sz))
                d2 = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2]
                if d2 < best:
                    best = d2
    return math.sqrt(best)


def _extract_op_rt(op) -> tuple[tuple[tuple[int, int, int], ...], tuple[float, float, float]]:
    """Accept either a :class:`SymmetryOperator` or a ``gemmi.Op``."""
    if isinstance(op, SymmetryOperator):
        return op.rotation, (float(op.translation[0]), float(op.translation[1]), float(op.translation[2]))
    # Duck-type gemmi.Op (op.rot, op.tran, op.DEN).
    den = float(getattr(op, "DEN", 24))
    rot = tuple(tuple(int(round(v / den)) for v in row) for row in op.rot)
    trans = tuple((float(v) / den) % 1.0 for v in op.tran)
    return (rot[0], rot[1], rot[2]), (trans[0], trans[1], trans[2])


@dataclass(frozen=True)
class PseudoSymmetryOp:
    """One extra improper symmetry operation satisfied by the anchor substructure."""

    kind: str  # "inversion" | "mirror" | "glide" | "rotoinversion"
    rotation: tuple[tuple[int, int, int], ...]
    translation: tuple[float, float, float]
    location_frac: tuple[float, float, float]
    normal_axis: tuple[int, int, int] | None
    glide_frac: tuple[float, float, float]
    max_deviation_angstrom: float
    coset_id: int
    label: str

    def apply(self, frac: tuple[float, float, float]) -> tuple[float, float, float]:
        rv = _apply_rot_float(self.rotation, frac)
        return _mod1_float((rv[0] + self.translation[0], rv[1] + self.translation[1], rv[2] + self.translation[2]))

    def shifted(self, delta_frac: tuple[float, float, float]) -> "PseudoSymmetryOp":
        """Translate the fixed locus by ``delta_frac`` via ``t' = (t + (I - R) @ delta) mod 1``."""
        rd = _apply_rot_float(self.rotation, delta_frac)
        new_t = _mod1_float(
            (
                self.translation[0] + delta_frac[0] - rd[0],
                self.translation[1] + delta_frac[1] - rd[1],
                self.translation[2] + delta_frac[2] - rd[2],
            )
        )
        new_loc = _mod1_float(
            (
                self.location_frac[0] + delta_frac[0],
                self.location_frac[1] + delta_frac[1],
                self.location_frac[2] + delta_frac[2],
            )
        )
        return PseudoSymmetryOp(
            kind=self.kind,
            rotation=self.rotation,
            translation=new_t,
            location_frac=new_loc,
            normal_axis=self.normal_axis,
            glide_frac=self.glide_frac,
            max_deviation_angstrom=self.max_deviation_angstrom,
            coset_id=self.coset_id,
            label=f"{self.label}@shifted",
        )

    def to_record(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "rotation": [list(row) for row in self.rotation],
            "translation": [round(v, 6) for v in self.translation],
            "location_frac": [round(v, 6) for v in self.location_frac],
            "normal_axis": list(self.normal_axis) if self.normal_axis is not None else None,
            "glide_frac": [round(v, 6) for v in self.glide_frac],
            "max_deviation_angstrom": round(self.max_deviation_angstrom, 5),
            "coset_id": self.coset_id,
            "label": self.label,
        }


@dataclass(frozen=True)
class AnchorPseudoSymmetryReport:
    """Pseudo-symmetry audit of a heavy-atom anchor substructure before ligand growth."""

    anchor_count: int
    anchor_orbit_size: int
    space_group_is_centrosymmetric: bool
    polar_axes: tuple[str, ...]
    extra_operations: tuple[PseudoSymmetryOp, ...]
    tol_angstrom: float

    @property
    def has_extra_inversion(self) -> bool:
        return any(op.kind == "inversion" for op in self.extra_operations)

    @property
    def has_extra_improper(self) -> bool:
        return bool(self.extra_operations)

    @property
    def max_deviation_angstrom(self) -> float | None:
        if not self.extra_operations:
            return None
        return max(op.max_deviation_angstrom for op in self.extra_operations)

    def unique_coset_operations(self) -> tuple[PseudoSymmetryOp, ...]:
        """Return one canonical operation per G-coset (preferring mirror, then inversion, then glide)."""
        rank = {"mirror": 0, "inversion": 1, "glide": 2, "rotoinversion": 3}
        by_coset: dict[int, PseudoSymmetryOp] = {}
        for op in self.extra_operations:
            prev = by_coset.get(op.coset_id)
            if prev is None or (rank.get(op.kind, 9), op.max_deviation_angstrom) < (
                rank.get(prev.kind, 9),
                prev.max_deviation_angstrom,
            ):
                by_coset[op.coset_id] = op
        return tuple(by_coset[k] for k in sorted(by_coset))

    def to_record(self) -> dict[str, object]:
        return {
            "anchor_count": self.anchor_count,
            "anchor_orbit_size": self.anchor_orbit_size,
            "space_group_is_centrosymmetric": self.space_group_is_centrosymmetric,
            "polar_axes": list(self.polar_axes),
            "has_extra_inversion": self.has_extra_inversion,
            "has_extra_improper": self.has_extra_improper,
            "max_deviation_angstrom": (
                round(self.max_deviation_angstrom, 5)
                if self.max_deviation_angstrom is not None
                else None
            ),
            "tol_angstrom": self.tol_angstrom,
            "extra_operations": [op.to_record() for op in self.extra_operations],
        }


def _metric_preserving_improper_rotations(
    orth: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Enumerate integer 3x3 matrices in {-1,0,1}^3 with det=-1 preserving the cell metric."""
    # Metric tensor M = O^T O.
    metric = [
        [sum(orth[k][i] * orth[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]

    def _bilin(u: tuple[int, int, int], v: tuple[int, int, int]) -> float:
        return sum(u[a] * metric[a][b] * v[b] for a in range(3) for b in range(3))

    vecs = [v for v in product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
    cols: list[list[tuple[int, int, int]]] = []
    for j in range(3):
        tol_diag = 0.05 * metric[j][j] + 0.10
        cols.append([v for v in vecs if abs(_bilin(v, v) - metric[j][j]) <= tol_diag])

    found: list[tuple[tuple[int, int, int], ...]] = [_INVERSION_ROT]
    seen = {_INVERSION_ROT}
    for c0, c1, c2 in product(cols[0], cols[1], cols[2]):
        mat = (
            (c0[0], c1[0], c2[0]),
            (c0[1], c1[1], c2[1]),
            (c0[2], c1[2], c2[2]),
        )
        if mat in seen or _det3(mat) != -1:
            continue
        ok = True
        pair_cols = (c0, c1, c2)
        for i in range(3):
            for j in range(i + 1, 3):
                tol_off = 0.05 * math.sqrt(metric[i][i] * metric[j][j]) + 0.10
                if abs(_bilin(pair_cols[i], pair_cols[j]) - metric[i][j]) > tol_off:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            seen.add(mat)
            found.append(mat)
    return tuple(found)


def _classify_pseudo_op(
    rot: tuple[tuple[int, int, int], ...],
    trans: tuple[float, float, float],
    orth: tuple[tuple[float, float, float], ...],
    max_dev: float,
    coset_id: int,
) -> PseudoSymmetryOp:
    if rot == _INVERSION_ROT:
        loc = ((trans[0] / 2.0) % 1.0, (trans[1] / 2.0) % 1.0, (trans[2] / 2.0) % 1.0)
        return PseudoSymmetryOp(
            kind="inversion",
            rotation=rot,
            translation=trans,
            location_frac=loc,
            normal_axis=None,
            glide_frac=(0.0, 0.0, 0.0),
            max_deviation_angstrom=max_dev,
            coset_id=coset_id,
            label=f"inv@({loc[0]:.3f},{loc[1]:.3f},{loc[2]:.3f})",
        )

    if _matmul(rot, rot) == _IDENTITY_ROT:
        # Mirror or glide: find integer eigenvector with R @ n == -n.
        normal: tuple[int, int, int] | None = None
        for v in product((-1, 0, 1), repeat=3):
            if v == (0, 0, 0):
                continue
            rv = (
                rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            )
            if rv == (-v[0], -v[1], -v[2]):
                # Canonical sign: first nonzero component positive.
                first_nz = next(c for c in v if c != 0)
                normal = v if first_nz > 0 else (-v[0], -v[1], -v[2])
                break
        rt = _apply_rot_float(rot, trans)
        # Intrinsic glide component g = (t + R t) / 2 mod 1 (modulo half-lattice if needed).
        raw_sum = ((trans[0] + rt[0]) % 1.0, (trans[1] + rt[1]) % 1.0, (trans[2] + rt[2]) % 1.0)
        glide = (raw_sum[0] / 2.0, raw_sum[1] / 2.0, raw_sum[2] / 2.0)
        # Check whether (t + R t) is close to an integer lattice vector (zero intrinsic glide).
        glide_cart = _periodic_dist_orth(orth, (0.0, 0.0, 0.0), raw_sum) / 2.0
        is_mirror = glide_cart <= 0.12
        # Fixed plane point: x0 satisfies (I - R) x0 = t - glide -> x0 = (t - R t) / 4 mod 1 (or t_perp / 2).
        t_perp = (
            (trans[0] - rt[0]) / 4.0 % 1.0,
            (trans[1] - rt[1]) / 4.0 % 1.0,
            (trans[2] - rt[2]) / 4.0 % 1.0,
        )
        # Verify whether t_perp or t_perp + 0.5*n maps closest to itself under (R, t).
        if normal is not None:
            cand_b = _mod1_float(
                (t_perp[0] + 0.5 * normal[0], t_perp[1] + 0.5 * normal[1], t_perp[2] + 0.5 * normal[2])
            )
            d_a = _periodic_dist_orth(
                orth,
                t_perp,
                _mod1_float(
                    (
                        _apply_rot_float(rot, t_perp)[0] + trans[0],
                        _apply_rot_float(rot, t_perp)[1] + trans[1],
                        _apply_rot_float(rot, t_perp)[2] + trans[2],
                    )
                ),
            )
            d_b = _periodic_dist_orth(
                orth,
                cand_b,
                _mod1_float(
                    (
                        _apply_rot_float(rot, cand_b)[0] + trans[0],
                        _apply_rot_float(rot, cand_b)[1] + trans[1],
                        _apply_rot_float(rot, cand_b)[2] + trans[2],
                    )
                ),
            )
            if d_b < d_a:
                t_perp = cand_b
        kind = "mirror" if is_mirror else "glide"
        axis_tag = f"({normal[0]},{normal[1]},{normal[2]})" if normal is not None else "plane"
        return PseudoSymmetryOp(
            kind=kind,
            rotation=rot,
            translation=trans,
            location_frac=t_perp,
            normal_axis=normal,
            glide_frac=(0.0, 0.0, 0.0) if is_mirror else glide,
            max_deviation_angstrom=max_dev,
            coset_id=coset_id,
            label=f"{kind}_{axis_tag}@({t_perp[0]:.3f},{t_perp[1]:.3f},{t_perp[2]:.3f})",
        )

    return PseudoSymmetryOp(
        kind="rotoinversion",
        rotation=rot,
        translation=trans,
        location_frac=(0.0, 0.0, 0.0),
        normal_axis=None,
        glide_frac=(0.0, 0.0, 0.0),
        max_deviation_angstrom=max_dev,
        coset_id=coset_id,
        label=f"rotoinv_c{coset_id}",
    )


def anchor_pseudo_symmetry(
    cell: tuple[float, float, float, float, float, float],
    operations: Sequence,
    anchors: Sequence[tuple[str, tuple[float, float, float]]],
    *,
    tol_angstrom: float = 0.25,
    special_position_tol_angstrom: float = 0.15,
) -> AnchorPseudoSymmetryReport:
    """Detect extra improper symmetry operations satisfied by a heavy-atom anchor set.

    Searches all metric-preserving improper matrices ``R in {-1, 0, 1}^{3x3}`` (``det(R) == -1``),
    deduplicates special-position anchor images via circular mean, refines candidate translations,
    excludes operations already in the declared crystal space group, and groups extra improper
    operations by crystal-group cosets.
    """
    from crystalx_core.geometry.model import orthogonalisation_matrix

    orth = orthogonalisation_matrix(cell)
    group_rt = [_extract_op_rt(op) for op in operations]
    if not group_rt:
        group_rt = [(_IDENTITY_ROT, (0.0, 0.0, 0.0))]

    sym_ops_for_polar = [
        SymmetryOperator(text="", rotation=r, translation=(Fraction(0), Fraction(0), Fraction(0)))
        for r, _t in group_rt
    ]
    polar = polar_origin_axes(sym_ops_for_polar)
    is_centro = any(r == _INVERSION_ROT for r, _t in group_rt)

    if not anchors:
        return AnchorPseudoSymmetryReport(
            anchor_count=0,
            anchor_orbit_size=0,
            space_group_is_centrosymmetric=is_centro,
            polar_axes=polar,
            extra_operations=(),
            tol_angstrom=tol_angstrom,
        )

    # Expand anchors under space group and deduplicate special positions via circular mean.
    orbit_by_elem: dict[str, list[tuple[float, float, float]]] = {}
    for elem, frac in anchors:
        el = elem.strip().capitalize()
        clusters: list[list[tuple[float, float, float]]] = []
        existing = orbit_by_elem.setdefault(el, [])
        for pt in existing:
            clusters.append([pt])
        for rot, trans in group_rt:
            rv = _apply_rot_float(rot, frac)
            img = _mod1_float((rv[0] + trans[0], rv[1] + trans[1], rv[2] + trans[2]))
            merged = False
            for cl in clusters:
                if _periodic_dist_orth(orth, img, cl[0]) <= special_position_tol_angstrom:
                    cl.append(img)
                    merged = True
                    break
            if not merged:
                clusters.append([img])
        orbit_by_elem[el] = [_circular_mean_frac(cl) for cl in clusters]

    orbit_size = sum(len(pts) for pts in orbit_by_elem.values())
    # If space group already contains an inversion centre, no *extra* inversion is possible,
    # though we still check for extra non-centrosymmetric mirrors if desired; wait: in a
    # centrosymmetric space group, handedness cannot exist anyway, so report no extra ops.
    if is_centro:
        return AnchorPseudoSymmetryReport(
            anchor_count=len(anchors),
            anchor_orbit_size=orbit_size,
            space_group_is_centrosymmetric=True,
            polar_axes=polar,
            extra_operations=(),
            tol_angstrom=tol_angstrom,
        )

    def _in_group(rot: tuple[tuple[int, int, int], ...], trans: tuple[float, float, float]) -> bool:
        for gr, gt in group_rt:
            if gr == rot and _periodic_dist_orth(orth, trans, gt) <= max(tol_angstrom, 0.25):
                return True
        return False

    # Choose reference element with smallest orbit size to minimize candidate pairs.
    ref_elem = min(orbit_by_elem, key=lambda e: (len(orbit_by_elem[e]), e))
    ref_pts = orbit_by_elem[ref_elem]
    p0 = ref_pts[0]

    candidate_rots = _metric_preserving_improper_rotations(orth)
    raw_extra: list[tuple[tuple[tuple[int, int, int], ...], tuple[float, float, float], float]] = []

    match_gate = max(tol_angstrom * 2.5, 0.75)
    for rot in candidate_rots:
        rp0 = _apply_rot_float(rot, p0)
        seen_t_for_rot: list[tuple[float, float, float]] = []
        for pj in ref_pts:
            t0 = _mod1_float((pj[0] - rp0[0], pj[1] - rp0[1], pj[2] - rp0[2]))
            # Quick dedup against already found translations for this R.
            if any(_periodic_dist_orth(orth, t0, st) <= tol_angstrom for st in seen_t_for_rot):
                continue

            # Test bijection across every element orbit and collect matched pairs for circular mean.
            matched_diffs: list[tuple[float, float, float]] = []
            matched_pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
            ok = True
            for _el, pts in orbit_by_elem.items():
                used: set[int] = set()
                for q in pts:
                    rq = _apply_rot_float(rot, q)
                    img = _mod1_float((rq[0] + t0[0], rq[1] + t0[1], rq[2] + t0[2]))
                    best_k = -1
                    best_d = match_gate + 1.0
                    for k, qp in enumerate(pts):
                        if k in used:
                            continue
                        d = _periodic_dist_orth(orth, img, qp)
                        if d < best_d:
                            best_d = d
                            best_k = k
                    if best_k < 0 or best_d > match_gate:
                        ok = False
                        break
                    used.add(best_k)
                    qp = pts[best_k]
                    matched_pairs.append((q, qp))
                    matched_diffs.append(_mod1_float((qp[0] - rq[0], qp[1] - rq[1], qp[2] - rq[2])))
                if not ok:
                    break
            if not ok:
                continue

            t_refined = _circular_mean_frac(matched_diffs)
            max_dev = 0.0
            for q, qp in matched_pairs:
                rq = _apply_rot_float(rot, q)
                img = _mod1_float((rq[0] + t_refined[0], rq[1] + t_refined[1], rq[2] + t_refined[2]))
                d = _periodic_dist_orth(orth, img, qp)
                if d > max_dev:
                    max_dev = d
            if max_dev > tol_angstrom:
                continue
            if _in_group(rot, t_refined):
                continue
            if any(_periodic_dist_orth(orth, t_refined, st) <= tol_angstrom for st in seen_t_for_rot):
                continue
            seen_t_for_rot.append(t_refined)
            raw_extra.append((rot, t_refined, max_dev))

    # Group extra improper operations into G-cosets: h1^{-1} o h2 in G.
    coset_reps: list[tuple[tuple[tuple[int, int, int], ...], tuple[float, float, float]]] = []
    coset_members: list[list[PseudoSymmetryOp]] = []
    for rot, trans, max_dev in raw_extra:
        assigned_coset = -1
        for cid, (r1, t1) in enumerate(coset_reps):
            r1_inv = _inv3_int(r1)
            comp_r = _matmul(r1_inv, rot)
            dt = (trans[0] - t1[0], trans[1] - t1[1], trans[2] - t1[2])
            comp_t = _mod1_float(_apply_rot_float(r1_inv, dt))
            if _in_group(comp_r, comp_t):
                assigned_coset = cid
                break
        if assigned_coset < 0:
            assigned_coset = len(coset_reps)
            coset_reps.append((rot, trans))
            coset_members.append([])
        coset_members[assigned_coset].append(
            _classify_pseudo_op(rot, trans, orth, max_dev, assigned_coset)
        )

    # In each coset, retain -I (if present) and the best pure mirror (if present), or else the best op.
    selected: list[PseudoSymmetryOp] = []
    for members in coset_members:
        invs = sorted([m for m in members if m.kind == "inversion"], key=lambda m: m.max_deviation_angstrom)
        mirrors = sorted([m for m in members if m.kind == "mirror"], key=lambda m: m.max_deviation_angstrom)
        kept: list[PseudoSymmetryOp] = []
        if invs:
            kept.append(invs[0])
        if mirrors:
            kept.append(mirrors[0])
        if not kept:
            members.sort(key=lambda m: (m.kind != "glide", m.max_deviation_angstrom, m.label))
            kept.append(members[0])
        selected.extend(kept)

    return AnchorPseudoSymmetryReport(
        anchor_count=len(anchors),
        anchor_orbit_size=orbit_size,
        space_group_is_centrosymmetric=False,
        polar_axes=polar,
        extra_operations=tuple(selected),
        tol_angstrom=tol_angstrom,
    )

