"""atomforge's numbers against aimnet's own, computed outside atomforge by
aimnet2_values.py with aimnet's ASE calculator, for all 24 checkpoints:
neutral, charged and open-shell molecules, a Pd complex, a periodic water
box with stress and a water layer periodic in two directions, each with the
charge and multiplicity it is given.
Also checks the pinned hashes against the files aimnet downloaded, and that
rotating a molecule leaves every checkpoint's energy unchanged and rotates
its forces (the contracts check this for member 0 only), and that
atomforge's stress of the periodic water box matches a finite difference
of aimnet's energy under strain.

Runs every checkpoint, so it downloads all 24 (about 210 MB).

    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
import platform
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_aimnet2.definitions import CHECKPOINTS
from atomforge_aimnet2.spec import AIMNet2

VALUES = json.loads((Path(__file__).parent / "aimnet2_values.json").read_text())
CPU_F32 = ExecutionResources(accelerator="cpu", precision="f32", strict=True)

# Same checkpoint, same code, float32: what remains is float32 rounding.
ENERGY_PER_ATOM = 1e-5  # eV
FORCES_SAME_MACHINE = 1e-4  # eV/Å
# On another CPU architecture float32 kernels round differently: CI's x86
# runners reproduced the arm64 Mac's forces for nse-2 on the periodic water
# box only to 1.95e-4 eV/Å (relative 7.6e-5, on forces of about 3.6 eV/Å);
# energies and the other 23 checkpoints stayed within the same-machine
# tolerances.
FORCES_OTHER_MACHINE = 1e-3  # eV/Å
STRESS = 1e-5  # eV/Å³
# atomforge's stress against the finite difference of aimnet's energy
# (aimnet2_values.py, strain step 1e-3 on the 74 Å³ water box). The energy is
# float32 underneath: its rounding, up to about 4e-5 eV (1e-8 of the total
# energy), divided by step × volume (0.074 Å³), gives up to 5e-4 eV/Å³. The
# error shrinks as the step grows (nse-2: 5.4e-4 at 5e-4, 2.6e-4 at 1e-3),
# so it is rounding, not truncation. The water box's stress is 0.010 to
# 0.066 eV/Å³ at its largest, so a sign or component-order error is far
# outside this tolerance.
STRESS_FINITE_DIFFERENCE = 5e-4  # eV/Å³
RECORDED_ON = VALUES["recorded_on"]
SAME_MACHINE = RECORDED_ON == {
    "system": platform.system(),
    "machine": platform.machine(),
}
FORCES = FORCES_SAME_MACHINE if SAME_MACHINE else FORCES_OTHER_MACHINE

# A rotation changes only the float32 rounding.
ROTATION_ENERGY = 1e-4  # eV, for ethanol's total energy
ROTATION_FORCES = 1e-4  # eV/Å


def variant(name: str) -> tuple[str, int]:
    family, member = name.rsplit("-", 1)
    return family, int(member)


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def test_every_checkpoint_has_values():
    assert {variant(name) for name in VALUES["models"]} == set(CHECKPOINTS)


def test_pins_match_the_files_aimnet_downloaded():
    for name, model in VALUES["models"].items():
        assert model["checkpoint_sha256"] == CHECKPOINTS[variant(name)].sha256


def test_charged_and_open_shell_structures_are_covered():
    structures = VALUES["structures"]
    nse = VALUES["models"]["nse-0"]["values"]
    assert any(structures[name]["charge"] > 0 for name in nse)
    assert any(structures[name]["charge"] < 0 for name in nse)
    assert {structures[name]["spin_multiplicity"] for name in nse} >= {1, 2, 3}


@pytest.mark.parametrize("name", list(VALUES["models"]))
def test_rotation_leaves_the_energy_unchanged(name):
    rotation = VALUES["models"][name]["rotation"]
    assert rotation["energy"] <= ROTATION_ENERGY
    assert rotation["forces"] <= ROTATION_FORCES


@pytest.mark.parametrize("name", list(VALUES["models"]))
def test_finite_difference_stress_can_tell_a_wrong_sign(name):
    """A sign error would move the largest component by twice its size:
    require that to be at least ten times the tolerance."""
    fd = np.asarray(VALUES["models"][name]["stress_finite_difference"]["stress"])
    assert 2 * np.abs(fd).max() >= 10 * STRESS_FINITE_DIFFERENCE


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("name", list(VALUES["models"]))
def test_stress_matches_finite_difference(atomforge_backend, name):
    from atomforge_builtins.task.single_point import SinglePoint

    family, member = variant(name)
    recorded = VALUES["models"][name]["stress_finite_difference"]
    structure = StructureData(**VALUES["structures"][recorded["structure"]])
    task = SinglePoint(structure=structure, properties=frozenset({Property.STRESS}))
    result = atomforge_backend.execute(
        task, model=AIMNet2(model=family, member=member), exec_resources=CPU_F32
    )
    np.testing.assert_allclose(
        np.asarray(result.stress),
        recorded["stress"],
        rtol=0,
        atol=STRESS_FINITE_DIFFERENCE,
    )


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("name", list(VALUES["models"]))
def test_matches_aimnet(atomforge_backend, name):
    from atomforge_builtins.task.single_point import SinglePoint

    family, member = variant(name)
    spec = AIMNet2(model=family, member=member)
    for structure_name, expected in VALUES["models"][name]["values"].items():
        structure = StructureData(**VALUES["structures"][structure_name])
        properties = {Property.ENERGY, Property.FORCES}
        if all(structure.pbc):
            properties.add(Property.STRESS)
        task = SinglePoint(structure=structure, properties=frozenset(properties))
        result = atomforge_backend.execute(task, model=spec, exec_resources=CPU_F32)

        n_atoms = len(structure.numbers)
        assert abs(result.energy - expected["energy"]) / n_atoms <= ENERGY_PER_ATOM, (
            structure_name
        )
        np.testing.assert_allclose(
            np.asarray(result.forces),
            expected["forces"],
            rtol=0,
            atol=FORCES,
            err_msg=structure_name,
        )
        if "stress" in expected:
            np.testing.assert_allclose(
                voigt(result.stress),
                expected["stress"],
                rtol=0,
                atol=STRESS,
                err_msg=structure_name,
            )
