# Open questions

- **CI index (settled for now).** The CPU-only torch index that CI resolves
  with first mirrors `requests` only at 2.28.1, and aimnet needs
  `>=2.32.3`, so with uv's default `first-index` strategy neither profile
  resolved. The workflow sets `index-strategy: unsafe-best-match`, as
  atomforge-nequip does; a local `uv lock` with the CPU index and that
  strategy resolves torch to `2.15.0+cpu` on Linux x86_64.
- **CI not yet run.** The f32 tolerances of `test_values.py` (1e-5 eV/atom,
  1e-4 eV/Å, 1e-5 eV/Å³) were checked on an arm64 Mac, where atomforge and
  aimnet agree exactly. CI's x86 runners compare against values recorded on
  that Mac; if float32 rounding differs by more there, the first CI run will
  show it.
- **CUDA** is declared from aimnet's support for it but has not run. aimnet's
  CUDA-only options (CUDA graphs, Triton inference kernels, `torch.compile`)
  stay off; whether to expose any as a Setting is for a GPU measurement.
- **Ensemble averaging.** Each member is a variant; aimnet's documentation
  suggests averaging the four members for production use and uses their
  spread as an uncertainty. The plugin offers no ensemble mode. That would
  be a separate design (a Setting that loads four checkpoints, or a task
  that combines four variants).
- **Periodic Coulomb method.** For periodic structures aimnet's default is
  DSF Coulomb, chosen per evaluation; aimnet also offers Ewald and PME
  (`set_lrcoulomb_method`). Not exposed. If the plugin is used for
  molecular crystals, a `periodic_coulomb` Setting may be wanted.
- **Local checkpoints read charge and spin.** A local checkpoint is declared
  to read both, because what it supports is known only after loading; the
  executor then refuses an element, a net charge or a multiplicity the
  loaded model cannot take (`UnsupportedStructureError`). Its `None` charge
  and spin are therefore filled as a neutral singlet by the worker, as for
  any variant that reads them.
- **Electron count.** Neither aimnet nor the plugin checks that charge and
  multiplicity are consistent with the number of electrons (for example a
  singlet with an odd electron count). A closed-shell model given a radical
  at multiplicity 1 evaluates it as if it were closed-shell.
- **Cached checkpoints are not re-hashed.** `fetch_checkpoint` checks the
  sha256 after download only; a file already in the cache is used as it is.
  A cache file changed or damaged afterwards would load unchecked (aimnet's
  own cache, used by `latest`, re-hashes on every load).
- **Leftover temporary files.** A download writes `.tmp-<pid>-<sha256>.pt`
  in the cache directory and removes it in a `finally`. A worker killed with
  SIGKILL during a download leaves the file behind; nothing cleans it up
  (it is never read, since only the renamed file is).
- **Value tolerances across CPUs (settled, 2026-12-03).** CI's x86 runners
  reproduced the arm64-recorded forces of nse-2 on the periodic water box only
  to 1.95e-4 eV/Å, above the same-machine 1e-4. The values file now records
  the machine it was made on; `test_values.py` compares forces at 1e-4 eV/Å on
  that machine and at 1e-3 eV/Å elsewhere. Energies and stress keep their
  tolerances.
