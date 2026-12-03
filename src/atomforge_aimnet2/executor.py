import warnings
from contextlib import contextmanager
from pathlib import Path

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData
from atomforge_core.structure_support import UnsupportedStructureError

from atomforge_aimnet2.cache import fetch_checkpoint
from atomforge_aimnet2.definitions import CHECKPOINTS
from atomforge_aimnet2.resources import torch_device
from atomforge_aimnet2.spec import AIMNet2

# aimnet warns on every periodic evaluation that it uses DSF Coulomb for
# it (its documented default for periodic systems), and when models of two
# families are loaded in one process (a worker may hold several sessions).
_IGNORED_WARNINGS = (
    r"Switching to DSF Coulomb for PBC",
    r"AIMNet2Calculator instances from different families",
)


@contextmanager
def _quiet():
    with warnings.catch_warnings():
        for message in _IGNORED_WARNINGS:
            warnings.filterwarnings("ignore", message=message)
        yield


class AIMNet2Executor(ModelExecutor[AIMNet2]):
    """Loads the checkpoint (downloaded and checked against its pinned hash,
    or the local weights, whose hash atomforge has checked) into aimnet's
    AIMNet2Calculator, and evaluates structures through its documented
    dictionary interface."""

    def __init__(self, spec: AIMNet2, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from aimnet.calculators import AIMNet2Calculator

        self._torch = torch
        self._local = spec.weights is not None
        # An absolute path, which aimnet always treats as a local file
        # (never as a registry name).
        path = self._checkpoint(spec).absolute()
        with _quiet():
            self._calc = AIMNet2Calculator(
                str(path), device=torch_device(resolved_resources)
            )
        metadata = self._calc.metadata or {}
        species = metadata.get("implemented_species")
        self._species = frozenset(species) if species else None
        self._charged = metadata.get("supports_charged_systems") is not False

    @staticmethod
    def _checkpoint(spec: AIMNet2) -> Path:
        if spec.weights is not None:
            return spec.weights.path
        checkpoint = CHECKPOINTS[(spec.model, spec.member)]
        return fetch_checkpoint(checkpoint.url, checkpoint.sha256)

    def _check_local(self, structure: StructureData) -> None:
        """What a local checkpoint cannot take, known only after loading. The
        published variants declare these limits, and the worker enforces
        them before compute."""
        if self._species is not None:
            unsupported = sorted(set(structure.numbers) - self._species)
            if unsupported:
                raise UnsupportedStructureError(
                    f"atomic numbers {unsupported} are not among the local "
                    f"checkpoint's elements {sorted(self._species)}"
                )
        if not self._charged and structure.charge not in (None, 0):
            raise UnsupportedStructureError(
                "the local checkpoint does not support net-charged systems"
            )
        if not self._calc.is_nse and structure.spin_multiplicity not in (None, 1):
            raise UnsupportedStructureError(
                "the local checkpoint is closed-shell and does not read the "
                "spin multiplicity"
            )

    @contextmanager
    def _model_state(self):
        # Strict float32: no TF32 in matrix multiplication. aimnet does not
        # change this or torch's default dtype when loading.
        torch = self._torch
        matmul = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(matmul)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        want_stress = Property.STRESS in properties
        if want_stress and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )
        if self._local:
            self._check_local(structure)

        data = {
            "coord": np.asarray(structure.positions, dtype=np.float64),
            "numbers": np.asarray(structure.numbers, dtype=np.int64),
            # None only for a variant that does not read charge (rxn), which
            # aimnet requires to be neutral; it still takes the input.
            "charge": 0.0 if structure.charge is None else float(structure.charge),
        }
        if self._calc.is_nse:
            # Set by the worker (a singlet for None): NSE reads spin.
            data["mult"] = float(structure.spin_multiplicity)
        if any(structure.pbc):
            data["cell"] = np.asarray(structure.cell, dtype=np.float64)
            data["pbc"] = np.asarray(structure.pbc, dtype=bool)

        with self._model_state(), _quiet():
            out = self._calc(
                data,
                forces=Property.FORCES in properties,
                stress=want_stress,
            )

        energy = forces = stress = None
        if Property.ENERGY in properties:
            energy = float(out["energy"].detach().reshape(-1)[0].cpu())
        if Property.FORCES in properties:
            forces = out["forces"].detach().cpu().numpy().astype(np.float64)
        if want_stress:
            # A 3x3 array in eV/Å³, with ASE's sign convention.
            stress = out["stress"].detach().cpu().numpy().astype(np.float64)
        return ModelResult(energy=energy, forces=forces, stress=stress)
