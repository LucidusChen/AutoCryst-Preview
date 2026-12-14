"""Bounded unimodular cell-setting alignment for post-seal grading only.

Niggli reduction tracks each P-lattice basis exactly. Reduced-cell lattice
isometries are enumerated in [-1,1]^3 and verified against the original metric;
arbitrary supercells/primitive-to-centred changes are not silently accepted.
See https://gemmi.readthedocs.io/en/stable/cell.html#unit-cell-reduction .
Gemmi's tracked operator maps reduced coordinates to the original setting.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import math
import time

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


class BasisUnsupported(ValueError):
    pass


def determinant(a):
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def multiply(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def inverse(a):
    d = determinant(a)
    if not d:
        raise BasisUnsupported("singular_cell_basis_operator")
    # Transposed cofactor matrix, using exact arithmetic for crystallographic operators.
    result = []
    for i in range(3):
        row = []
        for j in range(3):
            rr = [k for k in range(3) if k != j]
            cc = [k for k in range(3) if k != i]
            value = (a[rr[0]][cc[0]] * a[rr[1]][cc[1]] - a[rr[0]][cc[1]] * a[rr[1]][cc[0]])
            row.append(Fraction((-1) ** (i + j) * value, d))
        result.append(tuple(row))
    return tuple(result)


def apply(matrix, point):
    return tuple(sum(matrix[i][j] * point[j] for j in range(3)) for i in range(3))


def _integer(matrix):
    if any(Fraction(v).denominator != 1 for row in matrix for v in row):
        raise BasisUnsupported("nonintegral_cell_basis_operator")
    return tuple(tuple(int(v) for v in row) for row in matrix)


def _triplet(matrix):
    rows = []
    for row in matrix:
        text = ""
        for axis, value in zip("xyz", row):
            if value:
                text += ("+" if value > 0 else "-") + (str(abs(value)) + "*" if abs(value) != 1 else "") + axis
        rows.append(text.lstrip("+") or "0")
    return ",".join(rows)


def _metric(cell):
    orth = cell.orth.mat.tolist()
    return tuple(tuple(sum(orth[k][i] * orth[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _bilinear(a, metric, b):
    return sum(a[i] * metric[i][j] * b[j] for i in range(3) for j in range(3))


def _compatible(first, second, length_tolerance, angle_tolerance):
    return (max(abs(a - b) for a, b in zip(first.parameters[:3], second.parameters[:3])) <= length_tolerance
            and max(abs(a - b) for a, b in zip(first.parameters[3:], second.parameters[3:])) <= angle_tolerance)


def unimodular_transforms(first, second, *, gemmi, length_tolerance, angle_tolerance,
                          max_candidates, deadline):
    """Return candidate->expert fractional matrices, never transform raw files.

    Both declared conventional cells are reduced as P lattices. A determinant
    magnitude other than one is refused. Valid matrices are additionally checked
    by forward-transforming the original candidate cell within the unchanged
    length/angle tolerances. Search exhaustion remains explicit.
    """
    if time.monotonic() > deadline:
        raise BasisUnsupported("cell_basis_search_time_budget_exhausted")
    first_reduction = gemmi.GruberVector(first, "P", track_change_of_basis=True)
    second_reduction = gemmi.GruberVector(second, "P", track_change_of_basis=True)
    for reduction in (first_reduction, second_reduction):
        reduction.niggli_reduce(iteration_limit=100)
        if not reduction.is_niggli():
            raise BasisUnsupported("niggli_reduction_iteration_budget_exhausted")
    first_op, second_op = first_reduction.change_of_basis, second_reduction.change_of_basis
    first_matrix = tuple(tuple(Fraction(v, first_op.DEN) for v in row) for row in first_op.rot)
    second_matrix = tuple(tuple(Fraction(v, second_op.DEN) for v in row) for row in second_op.rot)
    if abs(determinant(first_matrix)) != 1 or abs(determinant(second_matrix)) != 1:
        raise BasisUnsupported("reduction_requires_nonunimodular_lattice_change")
    first_inverse = inverse(first_matrix)
    reduced_first, reduced_second = first_reduction.get_cell(), second_reduction.get_cell()
    first_metric, second_metric = _metric(reduced_first), _metric(reduced_second)
    longest = max(*reduced_first.parameters[:3], *reduced_second.parameters[:3])
    # Generous pruning only. The original-cell parameter check below remains authoritative.
    metric_bound = 12 * longest * length_tolerance + 12 * longest ** 2 * math.radians(angle_tolerance)
    vectors = [v for v in product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
    columns = [[v for v in vectors if abs(_bilinear(v, second_metric, v) - first_metric[i][i]) <= metric_bound]
               for i in range(3)]
    matches = set()
    if _compatible(first, second, length_tolerance, angle_tolerance):
        matches.add(IDENTITY)
    for columns_trial in product(*columns):
        if time.monotonic() > deadline:
            raise BasisUnsupported("cell_basis_search_time_budget_exhausted")
        trial = tuple(tuple(columns_trial[j][i] for j in range(3)) for i in range(3))
        if abs(determinant(trial)) != 1:
            continue
        if any(abs(_bilinear(columns_trial[i], second_metric, columns_trial[j]) - first_metric[i][j]) > metric_bound
               for i in range(3) for j in range(i)):
            continue
        matrix = _integer(multiply(multiply(second_matrix, trial), first_inverse))
        if abs(determinant(matrix)) != 1:
            continue
        transformed = first.changed_basis_forward(gemmi.Op(_triplet(matrix)), set_images=False)
        if _compatible(transformed, second, length_tolerance, angle_tolerance):
            matches.add(matrix)
    if not matches:
        raise BasisUnsupported("cell_metrics_not_equivalent_in_bounded_unimodular_search")
    ordered = sorted(matches, key=lambda m: (m != IDENTITY,
                     sum(abs(m[i][j] - IDENTITY[i][j]) for i in range(3) for j in range(3)), m))
    complete = len(ordered) <= max_candidates
    metadata = {"mode": "unimodular_niggli", "provider": "gemmi_" + gemmi.__version__,
                "candidate_reduced_cell": reduced_first.parameters, "expert_reduced_cell": reduced_second.parameters,
                "candidate_reduced_to_original": first_op.triplet(), "expert_reduced_to_original": second_op.triplet(),
                "reduced_isometry_vector_bound": 1, "verified_metric_candidate_count": len(ordered),
                "candidate_budget_exhausted": not complete,
                "scope": "same_lattice_index_integer_determinant_plus_or_minus_one_only",
                "raw_files_modified": False, "chirality_independently_validated": False}
    return tuple(ordered[:max_candidates]), metadata


def transform_operations(operations, matrix):
    inv = inverse(matrix)
    result = []
    for rotation, translation, text in operations:
        moved_rotation = _integer(multiply(multiply(matrix, rotation), inv))
        moved_translation = tuple(float(value) % 1 for value in apply(matrix, translation))
        result.append((moved_rotation, moved_translation, "basis(" + text + ")"))
    return tuple(result)


def apply_hkl_matrix(
    matrix: tuple[tuple[int, int, int], ...],
    hkl: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Transform Miller indices ``hkl`` by an integer 3x3 unimodular matrix ``h' = M h``."""
    return (
        int(matrix[0][0] * hkl[0] + matrix[0][1] * hkl[1] + matrix[0][2] * hkl[2]),
        int(matrix[1][0] * hkl[0] + matrix[1][1] * hkl[1] + matrix[1][2] * hkl[2]),
        int(matrix[2][0] * hkl[0] + matrix[2][1] * hkl[1] + matrix[2][2] * hkl[2]),
    )


def transpose_matrix(
    matrix: tuple[tuple[int, int, int], ...],
) -> tuple[tuple[int, int, int], ...]:
    return tuple(tuple(int(matrix[r][c]) for r in range(3)) for c in range(3))


def parse_shelxt_orientation(lxt_text: str, seed_stem: str) -> tuple[tuple[int, int, int], ...] | None:
    """Parse the unimodular orientation matrix printed by SHELXT in ``.lxt`` for ``seed_stem``.

    Returns ``IDENTITY`` when the solution line reports ``as input``, a verified 3x3 integer
    unimodular matrix when nine integer matrix entries appear on the solution row, or ``None``
    when the row uses a non-tabular format (caller should verify via ``unimodular_transforms``).
    """
    import re

    for raw in lxt_text.splitlines():
        tokens = raw.split()
        if seed_stem not in tokens:
            continue
        if "as input" in raw.lower():
            return IDENTITY
        # Match explicit 9-integer matrix blocks printed by SHELXT (e.g. "0 1 0 1 0 0 0 0 -1").
        ints = re.findall(r"(?<![.\w])[+-]?\d+(?![.\w])", raw)
        for start in range(0, max(0, len(ints) - 8)):
            chunk = [int(v) for v in ints[start : start + 9]]
            if all(-2 <= v <= 2 for v in chunk):
                mat = (
                    (chunk[0], chunk[1], chunk[2]),
                    (chunk[3], chunk[4], chunk[5]),
                    (chunk[6], chunk[7], chunk[8]),
                )
                if abs(determinant(mat)) == 1:
                    return mat
    return None

