# Model-based reinforcement learning

These lessons learn models from real interaction and use them in different
places: PETS plans physical actions, MBPO trains a SAC policy on short synthetic
branches, and DreamerV3 learns a recurrent latent model and imagined behavior.
Their shared components are flat modules in
[`dl_utils/model_based_rl`](../../dl_utils/model_based_rl/).

| Entry | Complete selected unit | Task and guide |
|---|---|---|
| [1.0 PETS](1.0_pets.py) | Probability ensemble, bootstrap NLL, TS-infinity particles, CEM and rolling first-action execution | Nonlinear continuous force control; [PETS/MBPO conventions and evidence](MODEL_BASED.md) |
| [2.0 MBPO](2.0_mbpo.py) | Real-only dynamics fitting, short branches, fresh synthetic replay and full automatic-temperature SAC | The same physical continuous task; no-model SAC and branch-length comparisons |
| [3.0 DreamerV3](3.0_dreamerv3.py) | Fixed-version categorical RSSM, real inference, imagined REINFORCE actor/value learning and complete recovery | A low-dimensional cue-memory POMDP; [version mapping and evidence](DREAMERV3.md) |

Run from the repository root using the existing locked CPU environment:

```bash
uv run --locked --no-sync python reinforcement_learning/5.0_model_based_rl/1.0_pets.py
uv run --locked --no-sync python reinforcement_learning/5.0_model_based_rl/2.0_mbpo.py
uv run --locked --no-sync python reinforcement_learning/5.0_model_based_rl/3.0_dreamerv3.py
```

Each entry collects its own real data; no external dataset, reference repository,
new dependency or GPU is required. Configuration stays at the top. Imports do
not run experiments. Algorithm loops remain visible in the numbered entries;
ordinary modules provide networks, distributions, replay and numerical primitives.

Every run preserves a unique directory under `output/reinforcement_learning/`
with configuration, source snapshots, raw records, training state, costs and
independent loaded-policy evaluation. Each guide separates complete implemented
mechanisms, correctness checks, actual short runs and remaining paper-scale
experiments. Companion theory 7.4c covers PETS/MBPO, 7.4e covers DreamerV3,
and 7.5 defines the evidence and cost conventions; theory stays read-only and
is never imported at runtime.
