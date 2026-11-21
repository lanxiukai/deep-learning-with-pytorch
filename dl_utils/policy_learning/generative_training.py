"""Diffusion-policy and flow-policy optimizer updates."""

import torch
import torch.nn.functional as F

from dl_utils.deep_rl.targets import frozen_parameters, soft_update
from dl_utils.policy_learning.sampling import integrate_flow


def train_diffusion_update(
    method,
    observations,
    actions,
    policy,
    optimizer,
    sampler,
    batch_rng,
    generator,
    history,
    *,
    batch_size,
    denoising_steps,
    gaussian_std,
):
    """Fit the diffusion or fixed-variance Gaussian policy on one action batch."""
    indices = batch_rng.integers(len(observations), size=batch_size)
    condition = torch.as_tensor(observations[indices])
    clean = torch.as_tensor(actions[indices])
    if method == "diffusion_policy":
        time = torch.randint(denoising_steps, (batch_size,), generator=generator)
        noise = torch.randn(clean.shape, generator=generator)
        noisy = sampler.add_noise(clean, noise, time)
        prediction = policy(noisy, time, condition)
        loss = F.mse_loss(prediction, noise)
    else:
        mean = policy(condition)
        # Fixed diagonal Gaussian NLL, with the constant omitted.
        loss = ((mean - clean).square() / (2 * gaussian_std**2)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    history.append(float(loss.detach()))


def train_fql_update(
    method,
    dataset,
    models,
    optimizer,
    batch_rng,
    generator,
    update,
    history,
    components,
    *,
    batch_size,
    distillation_alpha,
    flow_steps,
    gamma,
    gaussian_std,
    target_q_aggregation,
    tau,
):
    """Apply one offline flow, distillation, critic and target update."""
    batch = dataset.sample(batch_size, batch_rng)
    observations = torch.as_tensor(
        dataset.normalize_observations(batch["observations"]),
        dtype=torch.float32,
    )
    actions = torch.as_tensor(
        dataset.normalize_actions(batch["actions"]), dtype=torch.float32
    )
    zero = torch.zeros(())
    critic_loss, flow_loss, distillation_loss, q_loss = (
        zero,
        zero,
        zero,
        zero,
    )
    if method == "gaussian_bc":
        mean = models["policy"](observations)
        loss = ((mean - actions).square() / (2 * gaussian_std**2)).mean()
    else:
        # Independent teacher: reward never enters the flow matching target.
        noise = torch.randn(actions.shape, generator=generator)
        time = torch.rand((batch_size, 1), generator=generator)
        interpolation = (1 - time) * noise + time * actions
        velocity_target = actions - noise
        predicted_velocity = models["teacher"](observations, interpolation, time)
        flow_loss = F.mse_loss(predicted_velocity, velocity_target)
        loss = flow_loss
        if method != "flow_bc":
            next_observations = torch.as_tensor(
                dataset.normalize_observations(batch["next_observations"]),
                dtype=torch.float32,
            )
            rewards = torch.as_tensor(batch["rewards"])[:, None]
            mask = (
                1 - torch.as_tensor(batch["terminated"], dtype=torch.float32)[:, None]
            )
            # Current student generates next actions; the entire TD target is frozen.
            with torch.no_grad():
                next_noise = torch.randn(actions.shape, generator=generator)
                next_actions = models["student"](next_observations, next_noise).clamp(
                    -1, 1
                )
                target_qs = models["target_critic"](next_observations, next_actions)
                next_q = (
                    target_qs.mean(dim=-1, keepdim=True)
                    if target_q_aggregation == "mean"
                    else target_qs.min(dim=-1, keepdim=True).values
                )
                target = rewards + gamma * mask * next_q
            qs = models["critic"](observations, actions)
            critic_loss = (qs - target).square().mean()
            # Full integration uses the SAME latent as the student, except the named ablation.
            student_noise = torch.randn(actions.shape, generator=generator)
            teacher_noise = (
                torch.randn(actions.shape, generator=generator)
                if method == "fql_independent_noise"
                else student_noise
            )
            teacher_actions, _ = integrate_flow(
                models["teacher"],
                observations,
                teacher_noise,
                steps=flow_steps,
            )
            raw_student = models["student"](observations, student_noise)
            distillation_loss = F.mse_loss(raw_student, teacher_actions.detach())
            # Freeze critic weights while retaining dQ/da; raw student is unclipped in distillation.
            with frozen_parameters(models["critic"]):
                actor_q = models["critic"](observations, raw_student.clamp(-1, 1)).mean(
                    dim=-1
                )
                q_loss = -actor_q.mean()
            actor_loss = (
                distillation_alpha * distillation_loss
                + (0 if method == "fql_no_q" else 1) * q_loss
            )
            loss = critic_loss + flow_loss + actor_loss
    # Joint one-snapshot update; all teacher labels and TD targets above are detached.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if method.startswith("fql"):
        soft_update(models["target_critic"], models["critic"], tau)
    history.append(float(loss.detach()))
    components.append(
        {
            "update": update + 1,
            "critic": float(critic_loss.detach()),
            "flow": float(flow_loss.detach()),
            "distillation": float(distillation_loss.detach()),
            "student_q": float(q_loss.detach()),
        }
    )


def record_diffusion_validation(
    method,
    validation_observations,
    validation_actions,
    policy,
    sampler,
    seed,
    update,
    validation,
    *,
    batch_size,
    denoising_steps,
):
    """Append held-out loss using the checkpoint-specific validation stream."""
    validation_generator = torch.Generator().manual_seed(seed + 50000 + update)
    with torch.no_grad():
        val_condition = torch.as_tensor(validation_observations[:batch_size])
        val_clean = torch.as_tensor(validation_actions[:batch_size])
        if method == "diffusion_policy":
            val_time = torch.randint(
                denoising_steps,
                (len(val_clean),),
                generator=validation_generator,
            )
            val_noise = torch.randn(val_clean.shape, generator=validation_generator)
            val_loss = F.mse_loss(
                policy(
                    sampler.add_noise(val_clean, val_noise, val_time),
                    val_time,
                    val_condition,
                ),
                val_noise,
            )
        else:
            val_loss = F.mse_loss(policy(val_condition), val_clean)
    validation.append({"update": update + 1, "held_out_loss": float(val_loss)})
