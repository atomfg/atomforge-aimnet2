"""Host-side facts about the AIMNet2 models: the published checkpoints with
their pinned URLs and hashes, and what the plugin declares about them.
Imports nothing heavy, so it can be tested without the model's packages."""

from dataclasses import dataclass

from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "aimnet2"


@dataclass(frozen=True)
class Family:
    """One AIMNet2 model family, with four ensemble members.

    ``elements`` are the checkpoints' ``implemented_species`` (the same for
    all four members), which aimnet itself refuses to go beyond.
    ``reads_charge`` and ``reads_spin`` say whether the model takes the
    molecular charge and the spin multiplicity as inputs: every family has a
    charge channel, but aimnet refuses a net charge for the rxn family
    (``supports_charged_systems: false`` in its registry), and only the NSE
    family has the second channel that reads the multiplicity
    (``num_charge_channels=2``); the others ignore it."""

    registry_name: str
    description: str
    level_of_theory: str
    elements: frozenset[str]
    reads_charge: bool
    reads_spin: bool
    parameters: int


@dataclass(frozen=True)
class Checkpoint:
    """A published ``.pt`` file: the URL and sha256 from the model registry
    of aimnet 0.2.6 (``aimnet/calculators/model_registry.yaml``), which the
    package itself checks after download."""

    url: str
    sha256: str


_MAIN = (
    "H B C N O F Si P S Cl As Se Br I".split()  # noqa: SIM905
)
_PD = "H B C N O F Si P S Cl Se Br Pd I".split()  # noqa: SIM905
_RXN = "H C N O".split()  # noqa: SIM905

# The six families of aimnet 0.2.6 (docs/models/guide.md). Parameter counts
# from the loaded member 0 of each.
FAMILIES: dict[str, Family] = {
    "wb97m-d3": Family(
        registry_name="aimnet2-wb97m-d3",
        description="AIMNet2, general organic and main-group chemistry.",
        level_of_theory="wB97M-D3/def2-TZVPP",
        elements=frozenset(_MAIN),
        reads_charge=True,
        reads_spin=False,
        parameters=2205593,
    ),
    "b973c-d3": Family(
        registry_name="aimnet2-b973c-d3",
        description="AIMNet2-B97-3c, the original B97-3c model.",
        level_of_theory="B97-3c",
        elements=frozenset(_MAIN),
        reads_charge=True,
        reads_spin=False,
        parameters=2205593,
    ),
    "b973c-2025-d3": Family(
        registry_name="aimnet2-b973c-2025-d3",
        description=("AIMNet2-2025, B97-3c with improved intermolecular interactions."),
        level_of_theory="B97-3c",
        elements=frozenset(_MAIN),
        reads_charge=True,
        reads_spin=False,
        parameters=2205593,
    ),
    "nse": Family(
        registry_name="aimnet2-nse",
        description="AIMNet2-NSE, open-shell molecules and radicals.",
        level_of_theory="UwB97M-D3/def2-TZVPP",
        elements=frozenset(_MAIN),
        reads_charge=True,
        reads_spin=True,
        parameters=2237005,
    ),
    "pd": Family(
        registry_name="aimnet2-pd",
        description="AIMNet2-Pd, Pd-catalysed chemistry in implicit THF.",
        level_of_theory="B97-3c/CPCM(THF)",
        elements=frozenset(_PD),
        reads_charge=True,
        reads_spin=False,
        parameters=2205593,
    ),
    "rxn": Family(
        registry_name="aimnet2-rxn",
        description="AIMNet2-rxn, closed-shell organic reactions (net-neutral).",
        level_of_theory="wB97M-D3/def2-TZVPP",
        elements=frozenset(_RXN),
        reads_charge=False,
        reads_spin=False,
        parameters=2205593,
    ),
}

MEMBERS = (0, 1, 2, 3)

_BUCKET = "https://storage.googleapis.com/aimnetcentral/aimnet2v2"

# (family, member) -> checkpoint.
CHECKPOINTS: dict[tuple[str, int], Checkpoint] = {
    ("wb97m-d3", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_wb97m_d3_0.pt",
        "f0f7c054539ad3261bd36f9b11c56d12f87cb723e25bea7521755bbd3ec24e28",
    ),
    ("wb97m-d3", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_wb97m_d3_1.pt",
        "0505ec73a1759bd1d9885fa5f396c79f2a0cc93d20c62ea388e92b30e9351432",
    ),
    ("wb97m-d3", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_wb97m_d3_2.pt",
        "a8c1ea27bd07e1bb1a5942f93cb7285cc7308c2a26fa4e1f82b7b5302feb7bfa",
    ),
    ("wb97m-d3", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_wb97m_d3_3.pt",
        "0c5f26b9de15c72a9ccb1d411b3b7814816bb06cca46f784dccd1f5efb2c334b",
    ),
    ("b973c-d3", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_b973c_d3_0.pt",
        "7ec7a3db67bd3a393ad59647d4020398deeb041c07dba1c9cf212d226268e549",
    ),
    ("b973c-d3", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_b973c_d3_1.pt",
        "01f29377a7a768d88fbee676702aae927336310f05c25ce11bf5f69345394283",
    ),
    ("b973c-d3", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_b973c_d3_2.pt",
        "1b7f2194c119deb35fa957fada50f43e47dac1c44e93ed4b7865de96823a2270",
    ),
    ("b973c-d3", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_b973c_d3_3.pt",
        "836f1c259914486ccda61850e9765fc3ce1e233c5ea86985e129735244427c89",
    ),
    ("b973c-2025-d3", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_2025_b973c_d3_0.pt",
        "043ed5418a104e31f79462f8e5ebeca64a2d24422174f5d29f894d32271981b5",
    ),
    ("b973c-2025-d3", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_2025_b973c_d3_1.pt",
        "912ae4f0923803cb38da3fe2bfccc1a47414fd1f9de32ad5a48465be9fe9d0a7",
    ),
    ("b973c-2025-d3", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_2025_b973c_d3_2.pt",
        "37c00223b32b8d614c8a9a68c3ccde0b424f5e3795d816c2b4e9d6295afe441c",
    ),
    ("b973c-2025-d3", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2/aimnet2_2025_b973c_d3_3.pt",
        "92ee4d1c252042b42622b96b6e0de05eb9c2630af84261780c5c1e558cf8f91d",
    ),
    ("nse", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2NSE/aimnet2nse_wb97m_0.pt",
        "b98b3449b2a3765de6a188edff9344a38cc72df75f9d9bf68f4b898a253c5864",
    ),
    ("nse", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2NSE/aimnet2nse_wb97m_1.pt",
        "69b50bf9938a10a16b70de49985ccf44f127c0bf4f9f736c87e862710f5259b8",
    ),
    ("nse", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2NSE/aimnet2nse_wb97m_2.pt",
        "da2da46e4c01e685083dbd4db0187b5a1615e1f2471752e84fc78ba8aeeef590",
    ),
    ("nse", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2NSE/aimnet2nse_wb97m_3.pt",
        "c56103cb3bd747a2a5e8d37c7a134c2662ea3c8209aee7abe0f64b9ebce6cf71",
    ),
    ("pd", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2Pd/aimnet2-pd_0.pt",
        "93f10dd5522e187d7d6aaf3b18d54c07746f5452c2e8063cf77fd0420dc39ebd",
    ),
    ("pd", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2Pd/aimnet2-pd_1.pt",
        "15a1a38078aa38bc4c8d0ceb1ee2aa3539efa50456238a85b54ffe5cecf9f73a",
    ),
    ("pd", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2Pd/aimnet2-pd_2.pt",
        "e8154bda79964da2b61c020efd602ead19a0310a9d7c8d7825771afb4da4dcbb",
    ),
    ("pd", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2Pd/aimnet2-pd_3.pt",
        "ccee19e33e894558da10f6e21de51bef4b0aeb92d11a799761f74b0e3a48cc91",
    ),
    ("rxn", 0): Checkpoint(
        f"{_BUCKET}/AIMNet2rxn/aimnet2_rxn_0.pt",
        "ce8bc2a4cc6fcb5ebaa1bc8897fcd75104e5a00fe86e9d5fc6a020d572174894",
    ),
    ("rxn", 1): Checkpoint(
        f"{_BUCKET}/AIMNet2rxn/aimnet2_rxn_1.pt",
        "bfb3ecee90f82400469db39ac5fc97a206c9aae29efcd57bd6aad3d0676a5bd8",
    ),
    ("rxn", 2): Checkpoint(
        f"{_BUCKET}/AIMNet2rxn/aimnet2_rxn_2.pt",
        "3fa85574702300350050bfbeb326ffccb7a6dc5d549e98560da117063b409bc3",
    ),
    ("rxn", 3): Checkpoint(
        f"{_BUCKET}/AIMNet2rxn/aimnet2_rxn_3.pt",
        "ee29df5ac76ab337913c41223bdc5c0fcd765aea84e34ccaa9ac22a53b018473",
    ),
}

# The models predict the energy; forces and stress are its derivatives with
# respect to positions and strain (aimnet's calculators/derivatives.py), and
# aimnet's calculator returns all three, stress as a 3x3 array in eV/Å³.
AIMNet2SupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

# aimnet's calculator converts coordinates to float32 (its keys_in) and keeps
# the per-element energy shifts in float64, so f32 is the only precision.
# CUDA is supported by aimnet (and its warp and nvalchemi-toolkit-ops kernels,
# which are NVIDIA-only, so no ROCm). MPS fails: torch cannot move the
# float64 shifts to an MPS device.
AIMNet2ResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

AIMNet2Metadata = ModelMetadata(
    id=model_kind,
    name="AIMNet2",
    method_family="mlip",
    implementation="aimnet",
    description=(
        "AIMNet2 neural network potentials for molecules: neutral, charged "
        "and open-shell, organic and main-group, Pd and reactive chemistry."
    ),
    references=(
        Reference(
            label="aimnetcentral repository",
            url="https://github.com/isayevlab/aimnetcentral",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://isayevlab.github.io/aimnetcentral/",
            kind="docs",
        ),
        Reference(
            label="AIMNet2",
            url="https://doi.org/10.1039/D4SC08572H",
            kind="paper",
        ),
        Reference(
            label="AIMNet2-NSE",
            url="https://doi.org/10.1002/anie.202516763",
            kind="paper",
        ),
        Reference(
            label="AIMNet2-Pd",
            url="https://doi.org/10.26434/chemrxiv-2025-n36r6",
            kind="paper",
        ),
        Reference(
            label="AIMNet2-2025",
            url="https://doi.org/10.1088/2632-2153/aea39f",
            kind="paper",
        ),
    ),
)


def registry_name(model: str, member: int) -> str:
    """aimnet's registry name of a checkpoint, e.g. ``aimnet2-nse_0``."""
    return f"{FAMILIES[model].registry_name}_{member}"


def aimnet2_variant_info(spec) -> VariantInfo:
    """Declared facts about each variant. Local weights (``model=None``) are
    the user's own checkpoint, whose elements and whether it reads charge and
    spin are known only after loading: they are declared to read both, and
    the executor raises UnsupportedStructureError for what the loaded model
    cannot take."""
    if spec.model is None:
        return VariantInfo(
            description="A local AIMNet2 checkpoint (.pt).",
            reads_charge=True,
            reads_spin=True,
        )
    family = FAMILIES[spec.model]
    if spec.environment_profile == "latest":
        # The newest files: whatever the installed aimnet's registry names,
        # checked against the hash in that registry.
        source = (
            f"aimnet registry {registry_name(spec.model, spec.member)} "
            "(the installed aimnet's file and hash)"
        )
    else:
        checkpoint = CHECKPOINTS[(spec.model, spec.member)]
        source = f"{checkpoint.url} (sha256 {checkpoint.sha256})"
    return VariantInfo(
        description=f"{family.description} Ensemble member {spec.member}.",
        level_of_theory=family.level_of_theory,
        checkpoint=source,
        parameters=family.parameters,
        elements=family.elements,
        reads_charge=family.reads_charge,
        reads_spin=family.reads_spin,
    )
