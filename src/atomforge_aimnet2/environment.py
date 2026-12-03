from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_aimnet2.spec import AIMNet2

# aimnet's own dependencies include warp-lang and nvalchemi-toolkit-ops
# (its neighbour list, DFT-D3 and Coulomb kernels, which also run on CPU).
# They and torch are listed so that the versions in provenance are pinned
# explicitly. numpy is listed because ModelResult holds numpy arrays; its pin
# must exist on the CPU-only torch index that CI uses.
TESTED_REQUIREMENTS = (
    "aimnet==0.2.6",
    "torch==2.15.0",
    "warp-lang==1.20.0",
    "nvalchemi-toolkit-ops==0.5.0",
    "numpy==2.5.4",
)
LATEST_REQUIREMENTS = (
    "aimnet>=0.2.6",
    "torch>=2.15.0",
    "warp-lang>=1.20.0",
    "nvalchemi-toolkit-ops>=0.5.0",
    "numpy>=2.5.4",
)

# The cap on latest: nvalchemi-toolkit-ops 0.5.0 requires Python <3.15, and
# torch 2.15 has no wheels for CPython 3.15.
TESTED_PYTHON = "==3.12.*"
LATEST_PYTHON = ">=3.12,<3.15"

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="aimnet2", python=TESTED_PYTHON, requirements=TESTED_REQUIREMENTS
    ),
    "latest": EnvironmentSpec(
        name="aimnet2", python=LATEST_PYTHON, requirements=LATEST_REQUIREMENTS
    ),
}


class AIMNet2EnvironmentFactory(EnvironmentFactory[AIMNet2]):
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    )

    def build(self, spec: AIMNet2) -> EnvironmentSpec:
        return ENVIRONMENT_PROFILES[spec.environment_profile]
