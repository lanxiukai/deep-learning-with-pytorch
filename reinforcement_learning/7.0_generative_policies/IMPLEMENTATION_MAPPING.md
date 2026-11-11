# Generative policy implementation mapping

This implementation follows companion reading-guide 7.4f sections 1–6.
The fixed author sources were read directly; their training frameworks are
not runtime dependencies. The numbered entries use the repository's locked
Torch/NumPy CPU environment with one Torch thread.

| Formal responsibility | Code and convention | Direct validation |
|---|---|---|
| Whole-trajectory fixed data, true successor and two ending flags | [`datasets.py`](../../dl_utils/offline_rl/datasets.py), [`offline preparation`](../4.0_offline_rl/0.0_prepare_dataset.py) | Real dynamics reproduce saved successors; split disjointness, read-only arrays, training-only moments, asymmetric action round trip |
| Multimodal real continuous demonstrations | [`data.py`](../../dl_utils/generative_policies/data.py), [`0.0`](0.0_prepare_demonstrations.py) | Both expert modes occur; all collected demonstrations reach the goal; direct mean-path motion collides |
| History/action alignment and execution slice | `demonstration_windows`, `execution_window`, [`evaluation.py`](../../dl_utils/generative_policies/evaluation.py) | Exact first/last padding and no reset crossing; `To-1` slice; actual closed-loop episode trajectories |
| Temporal conditional U-Net | [`networks.py`](../../dl_utils/generative_policies/networks.py), [`1.0`](1.0_diffusion_policy.py) | Full block shape, condition/action gradients, actual down/up modules; all residual blocks apply FiLM |
| Genuine forward/reverse diffusion | [`sampling.py`](../../dl_utils/generative_policies/sampling.py) | Exact forward coefficients, posterior variance, noise-free last reverse step, every level visited, condition encoded once |
| Gaussian block BC direct comparison | `GaussianBC`, `1.0` | Same history, targets, execution window and data; near-equal parameter count; actual training/load/resume/closed-loop actions |
| Flow BC teacher | `FlowTeacher`, `integrate_flow`, [`2.0`](2.0_fql.py) | Exact multi-step Euler recurrence and detached endpoint; real offline training and deployment |
| One-step FQL student and same latent | `OneStepActor`, `2.0` | Production-update student gradient equals the isolated same-snapshot actor objective |
| Current student TD action, target twin Q, terminal mask and aggregation | `2.0` | Production critic gradients match mean/min reference TD targets; targets stay gradient-free and EMA matches exact formula |
| Teacher/critic/student gradient partition | `2.0`, shared `frozen_parameters` | Captured production-update teacher gradients equal FM-only gradients; critic gradients equal critic-only gradients; student gradients equal Q-plus-distillation gradients |
| Default Q/regularization choices | Target mean, actor mean, alpha10, ten teacher steps, mean-coordinate squared losses, no Q normalization/entropy | All choices retained in checkpoint recipe; no-Q and independent-latent cases run the same gradient checks |
| Joint one-snapshot update | All losses precede the single Adam step; target Q EMA follows it | Exact independent gradient reconstruction before the production update |
| Save/load and optimizer-update resume | [`checkpointing.py`](../../dl_utils/generative_policies/checkpointing.py), shared deep-RL/training checkpoint I/O | Gaussian BC, DP, flow BC and FQL resumed updates exactly equal uninterrupted updates, including FQL targets |
| Separate policy evaluation and decision cost | [`3.0`](3.0_evaluate_diffusion_policy.py), [`4.0`](4.0_evaluate_fql.py) | Loaded weights act in real independent environments; DDPM calls, action blocks, full teacher calls, student calls, reset seeds and end flags are saved |

## Fixed primary references

- Diffusion Policy [2024-03-14 v5](https://arxiv.org/html/2303.04137v5),
  conditional actions and rolling execution; official
  [`diffusion_unet_lowdim_policy.py` at `5ba07ac6661db573af695b419a7947ecb704690f`](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/policy/diffusion_unet_lowdim_policy.py)
  supplies the noise/condition/action-slice comparison. The same commit's
  [`conditional_unet1d.py`](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/model/diffusion/conditional_unet1d.py)
  supplies the temporal residual/FiLM/down-up comparison.
- FQL [2025-05-25 v2](https://arxiv.org/html/2502.02538v2), sections 2–3,
  Algorithm 1 and Appendix B; official
  [`agents/fql.py` at `e8cd16eb490332924dfa2492097219f181765933`](https://github.com/seohongpark/fql/blob/e8cd16eb490332924dfa2492097219f181765933/agents/fql.py)
  supplies the teacher/student split, complete Euler generator, default target
  mean, actor mean, raw-student distillation and one-snapshot joint update.

## Explicit teaching choices

The DP U-Net uses one down/up level, 16 channels, 24 cosine DDPM levels,
global observation conditioning and current weights. Its FiLM scale is
parameterized as `1+scale`; the author implementation's directly predicted
scale has the same affine family. No visual encoder, joint future-observation
generation, local conditioning, EMA, DDIM or pretrained weights are used.
The physical observation-before-action convention selects the author's
`oa_step_convention` alignment. All predicted action positions remain training
targets, including repeated edge padding.

FQL uses two 64-wide Tanh hidden layers through shared control MLPs, instead
of the reference's large benchmark networks. There is no visual encoder,
critic LayerNorm or Q-loss normalization in this declared low-dimensional
configuration. The formal teacher/critic/student losses, aggregation, noise
correspondence, target copying/freezing, clipping locations, Euler integration
and gradient boundaries remain intact. Alpha is a behavior regularizer, not
an entropy temperature. No online fine-tuning or evaluation feedback is used.

These completed mechanisms and short real-task runs are distinct from claims
of paper-scale replication or broad superiority. All prior attempts are kept
in their unique output directories; the smaller initial Gaussian-width run
is retained separately from the final parameter-matched comparison.
