"""Local checkpoints: their structure support is known only after loading,
so the executor rejects what the loaded model cannot take (elements, net
charge, spin), and passes charge and spin on to the models that read them.
Uses the published checkpoints as local files, compared with aimnet's own
values (aimnet2_values.json).

    uv run pytest --atomforge-runtime tests/test_local_weights.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.model.weights import LocalWeights
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_aimnet2.cache import fetch_checkpoint
from atomforge_aimnet2.definitions import CHECKPOINTS
from atomforge_aimnet2.spec import AIMNet2

pytestmark = pytest.mark.atomforge_runtime

VALUES = json.loads((Path(__file__).parent / "aimnet2_values.json").read_text())
CPU_F32 = ExecutionResources(accelerator="cpu", precision="f32", strict=True)


def local(family: str, directory: Path) -> AIMNet2:
    checkpoint = CHECKPOINTS[(family, 0)]
    path = directory / f"{family}.pt"
    shutil.copyfile(fetch_checkpoint(checkpoint.url, checkpoint.sha256), path)
    return AIMNet2(weights=LocalWeights(path))


def structure(name: str) -> StructureData:
    return StructureData(**VALUES["structures"][name])


def single_point(backend, spec, structure):
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(
        structure=structure,
        properties=frozenset({Property.ENERGY, Property.FORCES}),
    )
    return backend.try_execute(task, model=spec, exec_resources=CPU_F32)


@pytest.mark.parametrize(
    ("family", "name", "reason"),
    [
        ("rxn", "ammonium", "net-charged"),
        ("wb97m-d3", "methyl-radical", "spin multiplicity"),
        ("wb97m-d3", "PdCl2(NH3)2", "atomic numbers"),
        ("rxn", "PdCl2(NH3)2", "atomic numbers"),
    ],
)
def test_what_the_loaded_model_cannot_take_is_an_incompatibility(
    atomforge_backend, tmp_path, family, name, reason
):
    record = single_point(atomforge_backend, local(family, tmp_path), structure(name))
    assert record.status == "incompatibility"
    assert reason in record.error.message


@pytest.mark.parametrize(
    ("family", "name"),
    [
        ("nse", "methyl-radical"),
        ("nse", "ammonia-radical-cation"),
        ("wb97m-d3", "formate"),
    ],
)
def test_charge_and_spin_reach_the_local_model(
    atomforge_backend, tmp_path, family, name
):
    record = single_point(atomforge_backend, local(family, tmp_path), structure(name))
    assert record.status == "success", record.error
    expected = VALUES["models"][f"{family}-0"]["values"][name]
    result = record.result
    n_atoms = len(result.forces)
    assert abs(result.energy - expected["energy"]) / n_atoms <= 1e-5
    np.testing.assert_allclose(result.forces, expected["forces"], rtol=0, atol=1e-4)
