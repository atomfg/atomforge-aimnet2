"""Host-side tests of the spec, the definitions and the resource translation."""

import pytest
from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData
from atomforge_core.structure_support import (
    UnsupportedStructureError,
    check_structure_support,
)
from pydantic import ValidationError

from atomforge_aimnet2.definitions import (
    CHECKPOINTS,
    FAMILIES,
    MEMBERS,
    AIMNet2ResourceCapabilities,
    aimnet2_variant_info,
    registry_name,
)
from atomforge_aimnet2.resources import torch_device
from atomforge_aimnet2.spec import AIMNet2


def test_one_variant_per_published_checkpoint():
    names = [variant.variant_id for variant in AIMNet2.variants()]
    assert names == [
        f"aimnet2/{family}-{member}" for family in FAMILIES for member in MEMBERS
    ]
    assert len(names) == len(CHECKPOINTS) == 24


def test_every_variant_has_its_own_checkpoint():
    infos = [aimnet2_variant_info(variant) for variant in AIMNet2.variants()]
    assert len({info.checkpoint for info in infos}) == len(CHECKPOINTS)
    assert len({c.url for c in CHECKPOINTS.values()}) == len(CHECKPOINTS)
    assert len({c.sha256 for c in CHECKPOINTS.values()}) == len(CHECKPOINTS)


def test_pins_are_sha256():
    for checkpoint in CHECKPOINTS.values():
        assert len(checkpoint.sha256) == 64
        int(checkpoint.sha256, 16)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"not a real checkpoint")
    return LocalWeights(path)


def test_local_weights_bring_model_and_member_to_none(checkpoint):
    spec = AIMNet2(weights=checkpoint)
    assert spec.model is None and spec.member is None
    assert spec.variant_id == f"aimnet2/default+local:{checkpoint.short_sha256}"


def test_model_with_local_weights_is_ignored_with_a_warning(checkpoint):
    with pytest.warns(UserWarning, match="ignored"):
        spec = AIMNet2(model="nse", member=2, weights=checkpoint)
    assert spec == AIMNet2(weights=checkpoint)


@pytest.mark.parametrize("fields", [{"model": None}, {"member": None}])
def test_missing_model_or_member_is_rejected(fields):
    with pytest.raises(ValidationError, match="model and a member"):
        AIMNet2(**fields)


def molecule(numbers, charge=None, spin=None, pbc=False) -> StructureData:
    n = len(numbers)
    return StructureData(
        positions=[[float(i), 0.0, 0.0] for i in range(n)],
        numbers=numbers,
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=[pbc] * 3,
        charge=charge,
        spin_multiplicity=spin,
    )


def info(model):
    return aimnet2_variant_info(AIMNet2(model=model))


def test_only_nse_reads_spin():
    radical = molecule([6, 1, 1, 1], spin=2)
    assert check_structure_support(info("nse"), radical).spin_multiplicity == 2
    for family in set(FAMILIES) - {"nse"}:
        with pytest.raises(UnsupportedStructureError, match="spin"):
            check_structure_support(info(family), radical)


def test_rxn_rejects_charge_and_the_others_read_it():
    cation = molecule([7, 1, 1, 1, 1], charge=1)
    with pytest.raises(UnsupportedStructureError, match="charge"):
        check_structure_support(info("rxn"), cation)
    for family in set(FAMILIES) - {"rxn"}:
        assert check_structure_support(info(family), cation).charge == 1


def test_none_becomes_a_neutral_singlet_for_nse():
    filled = check_structure_support(info("nse"), molecule([8, 1, 1]))
    assert (filled.charge, filled.spin_multiplicity) == (0, 1)


def test_elements_per_family():
    pd = molecule([46, 17, 17])
    arsenic = molecule([33, 1, 1, 1])
    check_structure_support(info("pd"), pd)
    with pytest.raises(UnsupportedStructureError, match="As"):
        check_structure_support(info("pd"), arsenic)
    check_structure_support(info("wb97m-d3"), arsenic)
    with pytest.raises(UnsupportedStructureError, match="Pd"):
        check_structure_support(info("wb97m-d3"), pd)
    with pytest.raises(UnsupportedStructureError, match="S"):
        check_structure_support(info("rxn"), molecule([16, 1, 1]))


def test_periodic_structures_are_supported():
    check_structure_support(info("wb97m-d3"), molecule([8, 1, 1], pbc=True))


def test_local_weights_read_charge_and_spin(checkpoint):
    local = aimnet2_variant_info(AIMNet2(weights=checkpoint))
    assert local.reads_charge and local.reads_spin and local.elements is None


@pytest.mark.parametrize(
    ("accelerator", "expected"), [("cpu", "cpu"), ("cuda", "cuda"), (None, "cpu")]
)
def test_torch_device(accelerator, expected):
    resolved = ResolvedResources(accelerator=accelerator, precision="f32")
    assert torch_device(resolved) == expected


def test_every_declared_accelerator_has_a_translation():
    for accelerator, precision in AIMNet2ResourceCapabilities.pairs():
        torch_device(ResolvedResources(accelerator=accelerator, precision=precision))


def test_undeclared_accelerator_is_rejected():
    with pytest.raises(ValueError, match="mps"):
        torch_device(ResolvedResources(accelerator="mps", precision="f32"))


def test_checkpoint_per_profile():
    tested = aimnet2_variant_info(AIMNet2(model="nse", member=2))
    latest = aimnet2_variant_info(
        AIMNet2(model="nse", member=2, environment_profile="latest")
    )
    pinned = CHECKPOINTS[("nse", 2)]
    assert tested.checkpoint == f"{pinned.url} (sha256 {pinned.sha256})"
    assert "aimnet2-nse_2" in latest.checkpoint
    assert pinned.sha256 not in latest.checkpoint


def test_registry_names_follow_aimnet():
    assert registry_name("wb97m-d3", 0) == "aimnet2-wb97m-d3_0"
    assert registry_name("b973c-2025-d3", 3) == "aimnet2-b973c-2025-d3_3"
    assert registry_name("pd", 1) == "aimnet2-pd_1"
