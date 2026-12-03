from typing import Annotated, Literal
from warnings import warn

from atomforge_core.model.spec import ModelSpec, Variant
from atomforge_core.model.weights import LocalWeights
from pydantic import Field, model_validator

from atomforge_aimnet2.definitions import model_kind

FamilyName = Literal["wb97m-d3", "b973c-d3", "b973c-2025-d3", "nse", "pd", "rxn"]
Member = Literal[0, 1, 2, 3]


class AIMNet2(ModelSpec):
    """An AIMNet2 model: a published family and ensemble member, or a local
    checkpoint."""

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["aimnet2"] = model_kind

    model: Annotated[FamilyName | None, Variant] = Field(
        default="wb97m-d3",
        description=(
            "The model family, as in aimnet's registry names "
            "(aimnet2-<model>_<member>): 'wb97m-d3' (the default AIMNet2), "
            "'b973c-d3', 'b973c-2025-d3' (AIMNet2-2025), 'nse' (open-shell), "
            "'pd' (with Pd, in implicit THF) or 'rxn' (reactions, net-neutral). "
            "None with local weights."
        ),
    )
    member: Annotated[Member | None, Variant] = Field(
        default=0,
        description=(
            "The ensemble member, 0 to 3: four independently trained models "
            "per family. aimnet's short aliases load member 0. None with "
            "local weights."
        ),
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local AIMNet2 checkpoint in aimnet's .pt format, for example a "
            "fine-tuned model. It replaces the published model."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def canonical_local_weights(cls, data):
        """A local checkpoint holds the whole model, so ``model`` and
        ``member`` have no effect with local weights: bring them to None, so
        that the spec has one canonical form."""
        if isinstance(data, dict) and data.get("weights") is not None:
            ignored = {
                name: data[name]
                for name in ("model", "member")
                if data.get(name) is not None
            }
            if ignored:
                warn(f"{ignored} ignored: the local weights hold the whole model.")
            data = {**data, "model": None, "member": None}
        return data

    @model_validator(mode="after")
    def check_model_or_weights(self):
        if self.weights is None and (self.model is None or self.member is None):
            raise ValueError("Give a model and a member, or local weights.")
        return self
