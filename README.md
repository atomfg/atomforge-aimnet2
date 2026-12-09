# atomforge-aimnet2

atomforge model plugin for the [AIMNet2](https://github.com/isayevlab/aimnetcentral)
neural network potentials for molecules: neutral, charged and open-shell
organic and main-group molecules, Pd complexes and reactive chemistry. It
passes a structure's charge and spin multiplicity to the models that read
them.

```python
from atomforge_aimnet2 import AIMNet2

AIMNet2()                         # AIMNet2 wB97M-D3, ensemble member 0
AIMNet2(model="nse")              # open-shell model: reads the multiplicity
AIMNet2(model="b973c-2025-d3", member=2)
```

Model kind: `aimnet2`.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)

Resources:

- cpu: f32
- cuda: f32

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

The [model notes](https://github.com/atomfg/atomforge-aimnet2/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
weights, training data, energies, elements, charge and spin, periodicity,
outputs, physics, resources, global state and files outside the environment.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the weights, each under its own
terms.

- Code: [aimnet](https://github.com/isayevlab/aimnetcentral) is under the
  [MIT License](https://github.com/isayevlab/aimnetcentral/blob/main/LICENSE).
- Weights: the plugin downloads the checkpoints aimnet's model registry lists,
  from aimnet's storage bucket, which carries no licence of its own. The
  aimnetcentral repository is MIT, and the Hugging Face model cards of the
  same models (`isayevlab/aimnet2-wb97m-d3`, `aimnet2-2025`, `aimnet2-nse`,
  `aimnet2-pd`, `aimnet2-rxn`) declare MIT. The B97-3c family
  (`b973c-d3`) has no model card.
