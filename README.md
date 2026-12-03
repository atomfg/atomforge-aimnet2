# atomforge-aimnet2

atomforge model plugin for the [AIMNet2](https://github.com/isayevlab/aimnetcentral)
neural network potentials for molecules: neutral, charged and open-shell
organic and main-group molecules, Pd complexes and reactive chemistry. It
returns energy, forces and stress, and passes a structure's charge and spin
multiplicity to the models that read them.

```python
from atomforge_aimnet2 import AIMNet2

AIMNet2()                         # AIMNet2 wB97M-D3, ensemble member 0
AIMNet2(model="nse")              # open-shell model: reads the multiplicity
AIMNet2(model="b973c-2025-d3", member=2)
```

Charge and multiplicity come from the structure (`StructureData.charge`,
`StructureData.spin_multiplicity`). `None` means a neutral singlet.

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `"wb97m-d3"` (default), `"b973c-d3"`, `"b973c-2025-d3"`, `"nse"`, `"pd"`, `"rxn"`; `None` with local weights |
| `member` | Variant | `0` (default), `1`, `2`, `3`; `None` with local weights |
| `weights` | local weights | an AIMNet2 `.pt` checkpoint, e.g. a fine-tuned model |

`model` and `member` name aimnet's registry entry `aimnet2-<model>_<member>`.
Each family is an ensemble of four independently trained models; aimnet's
short aliases (`aimnet2`, `aimnet2-nse`, ...) load member 0. The plugin runs
one member per spec and does not average the ensemble.

| `model` | aimnet alias | Reference level | Elements | Charge | Spin |
|---|---|---|---|---|---|
| `wb97m-d3` | `aimnet2` | wB97M-D3/def2-TZVPP | H B C N O F Si P S Cl As Se Br I | yes | no |
| `b973c-d3` | `aimnet2-b973c` | B97-3c | as above | yes | no |
| `b973c-2025-d3` | `aimnet2-2025` | B97-3c | as above | yes | no |
| `nse` | `aimnet2-nse` | UwB97M-D3/def2-TZVPP | as above | yes | yes |
| `pd` | `aimnet2-pd` | B97-3c/CPCM(THF) | H B C N O F Si P S Cl Se Br Pd I | yes | no |
| `rxn` | `aimnet2-rxn` | wB97M-D3/def2-TZVPP | H C N O | neutral only | no |

The worker refuses a structure outside its variant's support before the
model runs: an element the model does not have, a net charge for `rxn`, or
a multiplicity other than 1 for a model that does not read spin. Such a call
is reported as an incompatibility, not a failure.

With local weights the checkpoint holds the whole model, so `model` and
`member` are `None` (values given with weights are ignored, with a warning).
What a local checkpoint supports is known only after loading it: its
elements, whether it takes a net charge, and whether it reads spin (an NSE
model) come from the checkpoint's metadata, and the executor refuses the
rest in the same way.

## Weights and the cache

The 24 checkpoints (six families, four members, about 9 MB each) are the
files listed in aimnet's model registry, on aimnet's Google Cloud Storage
bucket. Where they come from depends on the environment profile:

- `tested` (the default): the files of aimnet 0.2.6's registry. The plugin
  downloads them itself from the URLs pinned in `definitions.py` and checks
  each against its pinned sha256, the same hash aimnet 0.2.6 records. A file
  replaced on the bucket fails the check rather than changing the results.
- `latest`: the newest files. The plugin loads the model by its registry
  name (`aimnet2-<model>_<member>`) through the installed aimnet, which
  downloads the file its own registry names and checks it against the hash
  in that registry. A newer aimnet that publishes new weights under the same
  name changes the results of `latest` only, where the reference contract
  shows it.

The `tested` cache is `~/.atomforge/cache/aimnet2/<sha256>.pt`, or
`$ATOMFORGE_AIMNET2_CACHE_DIR`. A download goes to a temporary file and is
renamed into place after the hash check. `latest` uses aimnet's own cache,
`~/.cache/aimnet` (or `$AIMNET_CACHE_DIR`). Nothing is removed
automatically; delete the folders to clear them.

## Layout

```
src/atomforge_aimnet2/
    definitions.py   families, checkpoints (URLs, hashes), support, properties, resources, metadata
    spec.py          the AIMNet2 spec
    environment.py   worker environment profiles
    cache.py         checkpoint download and cache
    executor.py      loads and runs the model (the only module that imports aimnet)
    resources.py     atomforge accelerator -> torch device
    manifest.py      the entry point's ModelManifest
tests/
    test_contracts.py     atomforge-testing contracts, member 0 of each family
    test_spec.py          spec, definitions, structure support, resources (host)
    test_cache.py         checkpoint download and hash check (host)
    test_values.py        atomforge against aimnet's own numbers, all 24 checkpoints (runtime)
    test_local_weights.py local checkpoints: support after loading, charge and spin (runtime)
    aimnet2_values.py     computes aimnet2_values.json outside atomforge
```

## Run the tests

```bash
uv run pytest                                          # wiring and host tests
uv run pytest --atomforge-environment                  # + worker environments resolve
uv run pytest --atomforge-runtime                      # + runs the models
uv run pytest --atomforge-runtime --atomforge-all-variants   # contracts on all 24
```

The contracts run member 0 of each family (six checkpoints, about 53 MB).
`test_values.py` and `--atomforge-all-variants` use all 24 (about 210 MB).

## Model notes

- **Package.** [`aimnet`](https://pypi.org/project/aimnet/) 0.2.6 (MIT), the
  released package of the aimnetcentral repository, with torch 2.15.0,
  warp-lang 1.20.0 and nvalchemi-toolkit-ops 0.5.0 (aimnet's neighbour list,
  DFT-D3 and Coulomb kernels; they run on CPU too) on Python 3.12 in
  `tested`. `latest` is capped below 3.15: nvalchemi-toolkit-ops 0.5.0
  requires Python <3.15, and torch 2.15 has no cp315 wheels.
- **Weights.** Six families of four members, from aimnet's
  [model registry](https://github.com/isayevlab/aimnetcentral/blob/v0.2.6/src/aimnet/calculators/model_registry.yaml)
  and [model guide](https://isayevlab.github.io/aimnetcentral/models/guide/).
  The registry pins each file by URL and sha256, and aimnet checks the hash
  after download. In `tested` the plugin pins the same URLs and hashes
  itself (aimnet 0.2.6's); in `latest` it takes whatever the installed
  aimnet's registry names (see "Weights and the cache"). The bucket URLs
  are not versioned, so the weights are pinned by hash only. The same
  models are also on Hugging Face (`isayevlab/aimnet2-*`, MIT) as
  safetensors; the plugin does not use those. `test_values.py` checks the
  pins against the files aimnet itself downloaded.
- **Licence.** Code and weights are MIT (repository `LICENSE`; the Hugging
  Face model cards declare MIT).
- **Training data.** From the model guide and the per-family pages: the
  wB97M-D3 and B97-3c models are trained on organic and main-group
  molecules, neutral and charged
  ([AIMNet2 paper](https://doi.org/10.1039/D4SC08572H)); AIMNet2-2025 adds
  intermolecular geometries ([paper](https://doi.org/10.1088/2632-2153/aea39f));
  NSE on unrestricted wB97M-D3 data for singlets, doublets and triplets
  ([paper](https://doi.org/10.1002/anie.202516763)); Pd on B97-3c with CPCM
  implicit THF ([preprint](https://doi.org/10.26434/chemrxiv-2025-n36r6));
  rxn on about 4.7M reaction geometries of closed-shell HCNO molecules.
  All are molecular data; aimnet's documentation says the models are not
  validated for bulk materials or surfaces.
- **Energies.** Absolute energies in eV on each family's DFT scale, with
  per-element shifts. The rxn models use a shifted scale (energies near 0 eV
  for small molecules), and aimnet warns against comparing energies across
  families.
- **Elements.** Each checkpoint's `implemented_species`, which aimnet refuses
  to go beyond: 14 elements for all families but `pd` (Pd in place of As)
  and `rxn` (H, C, N, O). Declared per variant.
- **Charge and spin.** Every model takes the molecular charge as an input
  (`charge`). The rxn family is refused a net charge by aimnet
  (`supports_charged_systems: false` in its registry entry), so `rxn`
  declares that it does not read charge. Only the NSE models have the second
  charge channel that reads the multiplicity (`num_charge_channels=2`); the
  others ignore `mult`, so they declare that they do not read spin. The
  plugin passes the structure's values, which the worker sets to a neutral
  singlet when they are `None`.
- **Periodicity.** aimnet runs isolated, periodic and partly periodic
  structures (the documentation: periodic boundary conditions are supported
  computationally). No periodicity is declared, as none is a hard limit. For
  periodic structures aimnet switches its long-range Coulomb term from the
  full sum to damped shifted force (DSF) for that evaluation, its default;
  the Pd models have no Coulomb term. Each evaluation of a periodic structure
  is therefore not the same Hamiltonian as the isolated molecule.
- **Outputs.** aimnet's `AIMNet2Calculator`, called through its documented
  dictionary interface, returns energy (eV), forces (eV/Å) and, for
  periodic structures, stress as a 3×3 array in eV/Å³ with ASE's sign
  convention. `test_values.py` checks atomforge's stress of a periodic
  water box, for all 24 checkpoints, against a central finite difference of
  aimnet's energy under symmetric strain (strain step 1e-3, computed outside
  atomforge by `aimnet2_values.py`), to 5e-4 eV/Å³, the limit set by the
  float32 energy; the largest component is 0.010 to 0.066 eV/Å³, so a sign
  or component-order error would fail. The contracts check only that the
  stress is symmetric. Stress for a structure that is not periodic in all
  three directions is an error.
- **Physics.** Forces and stress are derivatives of the energy with respect
  to positions and strain (aimnet's `calculators/derivatives.py`), so forces
  are conservative. The energy is built from interatomic distances and
  direction vectors, whose vector parts are squared and summed over the
  spatial dimension into rotation-invariant features, so it is rotation and
  translation invariant by construction
  ([architecture](https://isayevlab.github.io/aimnetcentral/models/architecture/)).
  The contracts check this for member 0 of each family; `aimnet2_values.py`
  checks a rotation of a molecule for all 24 checkpoints (energy changes
  below 2e-6 eV, rotated forces agree to 8e-6 eV/Å).
- **Resources.** CPU and CUDA, f32 only: aimnet converts coordinates to
  float32 and keeps the per-element shifts in float64. CUDA is declared from
  aimnet's support for it; the plugin has not yet run on an NVIDIA GPU. ROCm
  is not declared (warp and nvalchemi-toolkit-ops are NVIDIA-only). MPS fails
  in aimnet (the float64 shifts cannot be moved to an MPS device). aimnet's
  optional CUDA graphs, inference kernels and `torch.compile` are left at
  their defaults (off).
- **Global state.** Loading does not change torch's default dtype or the
  float32 matmul precision. The executor sets the matmul precision to
  `highest` (no TF32) around each compute.
- **Files outside the environment.** The plugin's cache (`tested`) and
  aimnet's own cache, `~/.cache/aimnet` or `$AIMNET_CACHE_DIR` (`latest`, and
  the tests' `aimnet2_values.py`); see above. warp compiles its kernels on
  first use into its kernel cache (`~/.cache/warp` on Linux,
  `~/Library/Caches/warp` on macOS).
- **Warnings.** aimnet's warnings that it switches to DSF Coulomb for each
  periodic evaluation, and that models of different families are loaded in
  one process, are silenced in the executor.
