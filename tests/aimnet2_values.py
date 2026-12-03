"""Values from aimnet itself, outside atomforge, for test_values.py.

For every checkpoint the plugin offers (six families, four members each),
loads the model by its registry name through aimnet's own download (not the
plugin's pinned URL and cache), evaluates fixed structures with aimnet's ASE
calculator, AIMNet2ASE, with their charge and multiplicity, and writes
energy, forces and stress, the structures, the hashes of the files aimnet
downloaded and the versions to aimnet2_values.json. It also records, per
checkpoint, how much a rotation changes the energy and the rotated forces of
one molecule, for the members the contracts do not run, and the stress of
the periodic water box as a central finite difference of aimnet's energy
under symmetric strain (step STRAIN_STEP), an independent check of the
stress's sign, units and component order.

Run with the tested pins, outside the plugin's environment (aimnet caches
its downloads in ~/.cache/aimnet, or $AIMNET_CACHE_DIR):

    uv run --isolated --no-project --python 3.12 \
        --with aimnet==0.2.6 --with torch==2.15.0 --with warp-lang==1.20.0 \
        --with nvalchemi-toolkit-ops==0.5.0 --with numpy==2.5.4 \
        --with ase==3.30.0 python tests/aimnet2_values.py
"""

import hashlib
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import molecule

HERE = Path(__file__).parent
FAMILIES = ["wb97m-d3", "b973c-d3", "b973c-2025-d3", "nse", "pd", "rxn"]
MEMBERS = [0, 1, 2, 3]


def rattled(atoms: Atoms, seed: int) -> Atoms:
    atoms = atoms.copy()
    rng = np.random.default_rng(seed)
    atoms.positions += rng.uniform(-0.05, 0.05, atoms.positions.shape)
    return atoms


def tetrahedral(center: str, ligand: str, bond: float) -> Atoms:
    directions = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    positions = [[0.0, 0.0, 0.0], *(bond * directions / np.sqrt(3))]
    return Atoms(center + ligand * 4, positions=positions)


def formate() -> Atoms:
    acid = molecule("HCOOH")
    oxygens = [i for i, s in enumerate(acid.get_chemical_symbols()) if s == "O"]
    hydrogens = [i for i, s in enumerate(acid.get_chemical_symbols()) if s == "H"]
    # The acidic hydrogen is the one closest to an oxygen.
    acidic = min(hydrogens, key=lambda h: min(acid.get_distance(h, o) for o in oxygens))
    del acid[acidic]
    return acid


def trans_pdcl2_nh3_2() -> Atoms:
    atoms = Atoms(
        "PdClClNN",
        positions=[[0, 0, 0], [2.3, 0, 0], [-2.3, 0, 0], [0, 2.05, 0], [0, -2.05, 0]],
    )
    for sign in (1, -1):
        n = np.array([0, sign * 2.05, 0])
        for angle in (0, 2 * np.pi / 3, 4 * np.pi / 3):
            offset = np.array([0.95 * np.cos(angle), sign * 0.33, 0.95 * np.sin(angle)])
            atoms += Atoms("H", positions=[n + offset])
    return atoms


def water_box() -> Atoms:
    """The contracts' runtime structure (tests/test_contracts.py)."""
    return Atoms(
        "OHHOHH",
        positions=[
            [0.62, 0.55, 0.71],
            [1.55, 0.61, 0.49],
            [0.31, 1.43, 0.93],
            [2.71, 2.65, 2.58],
            [3.52, 2.98, 2.97],
            [2.86, 1.72, 2.79],
        ],
        cell=[4.2, 4.2, 4.2],
        pbc=True,
    )


def water_layer() -> Atoms:
    """The water box periodic in x and y only, with vacuum along z."""
    atoms = water_box()
    atoms.cell[2, 2] = 16.2
    atoms.pbc = [True, True, False]
    return atoms


def structures() -> dict[str, tuple[Atoms, int, int]]:
    """name -> (atoms, charge, multiplicity)."""
    return {
        "ethanol": (rattled(molecule("CH3CH2OH"), 1), 0, 1),
        "ammonium": (rattled(tetrahedral("N", "H", 1.03), 2), 1, 1),
        "formate": (rattled(formate(), 3), -1, 1),
        "methyl-radical": (rattled(molecule("CH3"), 4), 0, 2),
        "O2-triplet": (rattled(molecule("O2"), 5), 0, 3),
        "ammonia-radical-cation": (rattled(molecule("NH3"), 6), 1, 2),
        "PdCl2(NH3)2": (rattled(trans_pdcl2_nh3_2(), 7), 0, 1),
        "water-box": (water_box(), 0, 1),
        "water-layer": (water_layer(), 0, 1),
    }


# The structures each family can take: open-shell ones only for NSE, ions
# not for rxn, Pd only for pd, HCNO only for rxn.
CLOSED_SHELL = ["ethanol", "ammonium", "formate", "water-box", "water-layer"]
OPEN_SHELL = ["methyl-radical", "O2-triplet", "ammonia-radical-cation"]
PER_FAMILY = {
    "wb97m-d3": CLOSED_SHELL,
    "b973c-d3": CLOSED_SHELL,
    "b973c-2025-d3": CLOSED_SHELL,
    "nse": CLOSED_SHELL + OPEN_SHELL,
    "pd": CLOSED_SHELL + ["PdCl2(NH3)2"],
    "rxn": ["ethanol", "water-box", "water-layer"],
}


def rotation_matrix(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


# Strain step of the finite-difference stress. aimnet's energy is float32
# underneath: steps of 1e-4 and 3e-4 are dominated by its rounding, 3e-3
# by truncation; 1e-3 agreed best with the analytic stress (to 8e-5 eV/Å³
# or better, for member 0 of each family).
STRAIN_STEP = 1e-3


def finite_difference_stress(base, atoms: Atoms, charge: int, mult: int):
    """(1/V) dE/dε_ij by central differences, with the atoms strained along
    with the cell."""
    volume = atoms.get_volume()
    stress = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            energies = []
            for sign in (1, -1):
                strain = np.zeros((3, 3))
                strain[i, j] += sign * STRAIN_STEP / 2
                strain[j, i] += sign * STRAIN_STEP / 2
                strained = atoms.copy()
                strained.set_cell(
                    atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True
                )
                energies.append(evaluate(base, strained, charge, mult)["energy"])
            stress[i, j] = (energies[0] - energies[1]) / (2 * STRAIN_STEP) / volume
    return stress


def evaluate(base, atoms: Atoms, charge: int, mult: int) -> dict:
    from aimnet.calculators import AIMNet2ASE

    atoms = atoms.copy()
    atoms.calc = AIMNet2ASE(base, charge=charge, mult=mult)
    entry = {
        "energy": float(atoms.get_potential_energy()),
        "forces": atoms.get_forces().tolist(),
    }
    if atoms.pbc.all():
        entry["stress"] = atoms.get_stress().tolist()
    return entry


def main() -> None:
    warnings.simplefilter("ignore")
    from aimnet.calculators import AIMNet2Calculator
    from aimnet.calculators.model_registry import get_registry_model_path

    all_structures = structures()
    out = {
        "versions": {
            name: version(name)
            for name in ("aimnet", "torch", "warp-lang", "nvalchemi-toolkit-ops")
        },
        # float32 results differ between CPU architectures; test_values.py
        # widens the force tolerance when it runs on another one.
        "recorded_on": {"system": platform.system(), "machine": platform.machine()},
        "structures": {},
        "models": {},
    }
    for name, (atoms, charge, mult) in all_structures.items():
        out["structures"][name] = {
            "positions": atoms.positions.tolist(),
            "numbers": atoms.numbers.tolist(),
            "cell": atoms.cell.array.tolist(),
            "pbc": atoms.pbc.tolist(),
            "charge": charge,
            "spin_multiplicity": mult,
        }
    rotation = rotation_matrix(11)
    for family in FAMILIES:
        for member in MEMBERS:
            registry_name = f"aimnet2-{family}_{member}"
            path = Path(get_registry_model_path(registry_name))
            base = AIMNet2Calculator(registry_name, device="cpu")
            values = {
                name: evaluate(base, *all_structures[name])
                for name in PER_FAMILY[family]
            }
            ethanol, charge, mult = all_structures["ethanol"]
            turned = ethanol.copy()
            turned.positions = ethanol.positions @ rotation.T
            rotated = evaluate(base, turned, charge, mult)
            original = values["ethanol"]
            out["models"][f"{family}-{member}"] = {
                "registry_name": registry_name,
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "values": values,
                "rotation": {
                    "energy": abs(rotated["energy"] - original["energy"]),
                    "forces": float(
                        np.abs(
                            np.asarray(rotated["forces"])
                            - np.asarray(original["forces"]) @ rotation.T
                        ).max()
                    ),
                },
                "stress_finite_difference": {
                    "structure": "water-box",
                    "strain_step": STRAIN_STEP,
                    "stress": finite_difference_stress(
                        base, *all_structures["water-box"]
                    ).tolist(),
                },
            }
    (HERE / "aimnet2_values.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
