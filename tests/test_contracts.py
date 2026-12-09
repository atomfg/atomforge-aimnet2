"""The atomforge-testing contracts for the aimnet2 kind.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model

The runtime contracts run member 0 of each of the six families (six
checkpoints of about 9 MB). The other members share their family's
architecture and code path; tests/test_values.py runs all 24 checkpoints.
--atomforge-all-variants runs the contracts on all 24 (about 210 MB).
"""

import platform
import shutil
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData
from atomforge_testing import ModelManifestCase, ModelPluginContract, structures
from atomforge_testing.physics import REFERENCE_TOLERANCES, ReferenceTolerances

from atomforge_aimnet2.cache import fetch_checkpoint
from atomforge_aimnet2.definitions import CHECKPOINTS
from atomforge_aimnet2.manifest import aimnet2_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# The references (tests/test_contracts/) were recorded on an arm64 Mac. On
# another CPU architecture float32 kernels round differently: CI's x86
# runners reproduced the b973c-d3-0 forces on the Si bulk only to 4.3e-4
# eV/Å (relative 1.9e-4), above the default 3e-4. Off the recording machine
# the forces get the 1e-3 eV/Å that test_values.py uses for the same reason;
# energies and stress keep the defaults.
RECORDING_MACHINE = ("Darwin", "arm64")
if (platform.system(), platform.machine()) == RECORDING_MACHINE:
    REFERENCES = REFERENCE_TOLERANCES
else:
    REFERENCES = ReferenceTolerances(
        energy_per_atom=REFERENCE_TOLERANCES.energy_per_atom,
        forces=1e-3,
        stress=REFERENCE_TOLERANCES.stress,
    )


def water_box() -> StructureData:
    """Two water molecules in a periodic 4.2 Å cube, slightly distorted.
    Only H and O, which every family supports, and periodic, so the stress
    contract can run on every variant (the default periodic structure is Si,
    which rxn does not support)."""
    return StructureData(
        positions=[
            [0.62, 0.55, 0.71],
            [1.55, 0.61, 0.49],
            [0.31, 1.43, 0.93],
            [2.71, 2.65, 2.58],
            [3.52, 2.98, 2.97],
            [2.86, 1.72, 2.79],
        ],
        numbers=[8, 1, 1, 8, 1, 1],
        cell=[[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 4.2]],
        pbc=[True, True, True],
    )


def water_slab() -> StructureData:
    """The water box as a layer with 12 Å of vacuum along z, in place of the
    default Cu slab, whose element no family supports. Periodic in all three
    directions, as the default slab is, so that the contracts can ask for
    its stress."""
    box = water_box()
    return box.model_copy(
        update={"cell": [[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 16.2]]}
    )


def aimnet2_local_weights(spec, directory: Path) -> LocalWeights:
    # The variant's own published checkpoint, from the plugin's cache
    # (standard library only, so it runs in the test process).
    checkpoint = CHECKPOINTS[(spec.model, spec.member)]
    path = directory / f"aimnet2-{spec.model}_{spec.member}.pt"
    shutil.copyfile(fetch_checkpoint(checkpoint.url, checkpoint.sha256), path)
    return LocalWeights(path)


class TestAIMNet2(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=aimnet2_manifest,
        entry_point_name="aimnet2",
        entry_point_package="atomforge-aimnet2",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_aimnet2.manifest:aimnet2_manifest",
        runtime_structure=water_box(),
        runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        physics_structures={
            "molecule": structures.ethanol(),
            "slab": water_slab(),
            "bulk": structures.silicon_diamond(),
        },
        variants=(
            "wb97m-d3-0",
            "b973c-d3-0",
            "b973c-2025-d3-0",
            "nse-0",
            "pd-0",
            "rxn-0",
        ),
        local_weights_factory=aimnet2_local_weights,
        reference_tolerances=REFERENCES,
    )
