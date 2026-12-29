
import random
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
import torch.optim as optim

from torch.distributions import Normal


# ============================================================
# 1. GPU CONFIGURATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA unavailable. Check NVIDIA driver and PyTorch."
    )

device = torch.device("cuda:0")

print("=" * 65)
print("LUNAR LANDER - CONTINUOUS PPO GPU")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

print(
    "GPU Memory:",
    round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3,
        2
    ),
    "GB"
)

print("=" * 65)


# ============================================================
# 2. RANDOM SEEDS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ============================================================
# 3. ENVIRONMENT CONFIGURATION
# ============================================================

ENV_ID = "LunarLanderContinuous-v3"

env = gym.make(ENV_ID)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

action_low = torch.as_tensor(
    env.action_space.low,
    dtype=torch.float32,
    device=device
)

action_high = torch.as_tensor(
    env.action_space.high,
    dtype=torch.float32,
    device=device
)

action_scale = (action_high - action_low) / 2.0
action_bias = (action_high + action_low) / 2.0

print("\nEnvironment:", ENV_ID)
print("State dimensions:", state_dim)
print("Action dimensions:", action_dim)
print("Action lower bounds:", env.action_space.low)
print("Action upper bounds:", env.action_space.high)


# ============================================================
# 4. CONTINUOUS ACTOR-CRITIC NETWORK
# ============================================================

class ContinuousActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        # Shared feature extractor

        self.shared = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh()

        )

        # Actor mean

        self.actor_mean = nn.Linear(
            128,
            action_dim
        )

        # FIXED: One-dimensional learnable log standard deviation

        self.actor_logstd = nn.Parameter(
            torch.full(
                (action_dim,),
                -0.5
            )
        )

        # Critic

        self.critic = nn.Linear(
            128,
            1
        )

    def get_distribution(self, x):

        # FIX: Support individual states and batches

        if x.dim() == 1:
            x = x.unsqueeze(0)

        features = self.shared(x)

        mean = torch.tanh(
            self.actor_mean(features)
        )

        # FIX: Correct broadcasting

        logstd = self.actor_logstd.unsqueeze(0).expand_as(mean)

        std = torch.exp(logstd)

        distribution = Normal(
            mean,
            std
        )

        return distribution, features

    def get_action_and_value(
        self,
        x,
        pre_tanh_action=None
    ):

        distribution, features = self.get_distribution(x)

        if pre_tanh_action is None:

            pre_tanh_action = distribution.rsample()

        elif pre_tanh_action.dim() == 1:

            pre_tanh_action = pre_tanh_action.unsqueeze(0)

        # Squash Gaussian sample

        squashed_action = torch.tanh(
            pre_tanh_action
        )

        # Scale action to environment bounds

        action = (
            squashed_action * action_scale
            + action_bias
        )

        # Gaussian log probability

        gaussian_log_prob = distribution.log_prob(
            pre_tanh_action
        )

        # Tanh Jacobian correction

        log_tanh_correction = torch.log(
            1.0 - squashed_action.pow(2) + 1e-6
        )

        # Action scaling correction

        log_scale_correction = torch.log(
            action_scale
        )

        log_prob = (
            gaussian_log_prob
            - log_tanh_correction
            - log_scale_correction
        ).sum(dim=-1)

        entropy = distribution.entropy().sum(dim=-1)

        value = self.critic(features)

        return (
            action,
            pre_tanh_action,
            log_prob,
            entropy,
            value
        )

    def get_value(self, x):

        if x.dim() == 1:
            x = x.unsqueeze(0)

        features = self.shared(x)

        return self.critic(features)

    def get_deterministic_action(self, x):

        if x.dim() == 1:
            x = x.unsqueeze(0)

        distribution, _ = self.get_distribution(x)

        squashed_action = torch.tanh(
            distribution.mean
        )

        return (
            squashed_action * action_scale
            + action_bias
        )


# ============================================================
# 5. INITIALIZE MODEL
# ============================================================

model = ContinuousActorCritic(
    state_dim,
    action_dim
).to(device)

optimizer = optim.Adam(
    model.parameters(),
    lr=3e-4
)


# ============================================================
# 6. VERIFY TENSOR DIMENSIONS
# ============================================================

print("\nTesting Actor-Critic tensor dimensions...")

test_state = torch.zeros(
    state_dim,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():

    result = model.get_action_and_value(
        test_state
    )

    print("Action:", result[0].shape)
    print("Pre-tanh action:", result[1].shape)
    print("Log probability:", result[2].shape)
    print("Entropy:", result[3].shape)
    print("Value:", result[4].shape)

print("Tensor dimension test passed.")


# ============================================================
# 7. PPO HYPERPARAMETERS
# ============================================================

TOTAL_TIMESTEPS = 400_000

ROLLOUT_STEPS = 2048

BATCH_SIZE = 64

UPDATE_EPOCHS = 10

GAMMA = 0.99

GAE_LAMBDA = 0.95

CLIP_EPS = 0.2

VALUE_COEF = 0.5

ENTROPY_COEF = 0.001

MAX_GRAD_NORM = 0.5

NUM_UPDATES = TOTAL_TIMESTEPS // ROLLOUT_STEPS


# ============================================================
# 8. GPU ROLLOUT STORAGE
# ============================================================

states_buffer = torch.zeros(
    (ROLLOUT_STEPS, state_dim),
    dtype=torch.float32,
    device=device
)

pre_tanh_buffer = torch.zeros(
    (ROLLOUT_STEPS, action_dim),
    dtype=torch.float32,
    device=device
)

log_probs_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)

rewards_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)

values_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)

next_values_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)

dones_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)

terminated_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.float32,
    device=device
)


# ============================================================
# 9. TRAINING INITIALIZATION
# ============================================================

state, _ = env.reset(seed=SEED)

episode_reward = 0

recent_scores = []

all_episode_scores = []

global_step = 0

best_average_reward = -float("inf")

print("\nStarting Continuous PPO training...")

print("Device:", device)

print("Total timesteps:", TOTAL_TIMESTEPS)

print("Rollout steps:", ROLLOUT_STEPS)

print("PPO updates:", NUM_UPDATES)

print("=" * 65)


# ============================================================
# 10. PPO TRAINING LOOP
# ============================================================

for update in range(1, NUM_UPDATES + 1):

    # ========================================================
    # PHASE A: COLLECT ROLLOUT
    # ========================================================

    model.eval()

    for step in range(ROLLOUT_STEPS):

        global_step += 1

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            (
                action,
                pre_tanh_action,
                log_prob,
                entropy,
                value
            ) = model.get_action_and_value(
                state_tensor
            )

        # Send environment action to CPU

        env_action = action.squeeze(0).cpu().numpy()

        next_state, reward, terminated, truncated, _ = (
            env.step(env_action)
        )

        done = terminated or truncated

        # Store rollout on GPU

        states_buffer[step] = state_tensor

        pre_tanh_buffer[step] = pre_tanh_action.squeeze(0)

        log_probs_buffer[step] = log_prob.squeeze(0)

        rewards_buffer[step] = reward

        values_buffer[step] = value.squeeze()

        dones_buffer[step] = float(done)

        terminated_buffer[step] = float(terminated)

        # Bootstrap next state value

        with torch.no_grad():

            next_state_tensor = torch.as_tensor(
                next_state,
                dtype=torch.float32,
                device=device
            )

            next_value = model.get_value(
                next_state_tensor
            ).squeeze()

            next_values_buffer[step] = next_value

        episode_reward += reward

        if done:

            recent_scores.append(
                episode_reward
            )

            all_episode_scores.append(
                episode_reward
            )

            episode_reward = 0

            state, _ = env.reset()

        else:

            state = next_state

    # ========================================================
    # PHASE B: GENERALIZED ADVANTAGE ESTIMATION
    # ========================================================

    with torch.no_grad():

        advantages = torch.zeros(
            ROLLOUT_STEPS,
            dtype=torch.float32,
            device=device
        )

        last_gae = torch.tensor(
            0.0,
            device=device
        )

        for t in reversed(range(ROLLOUT_STEPS)):

            bootstrap_mask = (
                1.0 - terminated_buffer[t]
            )

            continuation_mask = (
                1.0 - dones_buffer[t]
            )

            delta = (
                rewards_buffer[t]
                + GAMMA
                * next_values_buffer[t]
                * bootstrap_mask
                - values_buffer[t]
            )

            last_gae = (
                delta
                + GAMMA
                * GAE_LAMBDA
                * continuation_mask
                * last_gae
            )

            advantages[t] = last_gae

        returns = (
            advantages + values_buffer
        )

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

    # ========================================================
    # PHASE C: PPO OPTIMIZATION
    # ========================================================

    model.train()

    total_actor_loss = 0.0

    total_critic_loss = 0.0

    total_entropy = 0.0

    minibatch_count = 0

    for epoch in range(UPDATE_EPOCHS):

        indices = torch.randperm(
            ROLLOUT_STEPS,
            device=device
        )

        for start in range(
            0,
            ROLLOUT_STEPS,
            BATCH_SIZE
        ):

            mb_indices = indices[
                start:start + BATCH_SIZE
            ]

            mb_states = states_buffer[mb_indices]

            mb_pre_tanh = pre_tanh_buffer[mb_indices]

            mb_old_log_probs = (
                log_probs_buffer[mb_indices]
            )

            mb_advantages = advantages[mb_indices]

            mb_returns = returns[mb_indices]

            # Recalculate log probabilities

            (
                _,
                _,
                new_log_probs,
                entropy,
                new_values
            ) = model.get_action_and_value(
                mb_states,
                mb_pre_tanh
            )

            new_values = new_values.squeeze(-1)

            # PPO ratio

            ratio = (
                new_log_probs - mb_old_log_probs
            ).exp()

            # Clipped policy objective

            surrogate_1 = (
                ratio * mb_advantages
            )

            surrogate_2 = (
                torch.clamp(
                    ratio,
                    1.0 - CLIP_EPS,
                    1.0 + CLIP_EPS
                ) * mb_advantages
            )

            actor_loss = -torch.min(
                surrogate_1,
                surrogate_2
            ).mean()

            # Critic loss

            critic_loss = 0.5 * (
                (new_values - mb_returns) ** 2
            ).mean()

            # Entropy regularization

            entropy_loss = entropy.mean()

            # Combined objective

            loss = (
                actor_loss
                + VALUE_COEF * critic_loss
                - ENTROPY_COEF * entropy_loss
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            optimizer.step()

            total_actor_loss += actor_loss.item()

            total_critic_loss += critic_loss.item()

            total_entropy += entropy_loss.item()

            minibatch_count += 1

    # ========================================================
    # PHASE D: TRAINING MONITORING
    # ========================================================

    avg_actor_loss = (
        total_actor_loss / max(minibatch_count, 1)
    )

    avg_critic_loss = (
        total_critic_loss / max(minibatch_count, 1)
    )

    avg_entropy = (
        total_entropy / max(minibatch_count, 1)
    )

    avg_score = (
        np.mean(recent_scores[-20:])
        if recent_scores
        else float("nan")
    )

    gpu_memory = (
        torch.cuda.memory_allocated() / 1024**2
    )

    if update % 5 == 0:

        print(
            f"Update {update}/{NUM_UPDATES} | "
            f"Steps: {global_step} | "
            f"Average Reward: {avg_score:.2f} | "
            f"Actor Loss: {avg_actor_loss:.5f} | "
            f"Critic Loss: {avg_critic_loss:.5f} | "
            f"Entropy: {avg_entropy:.4f} | "
            f"GPU Memory: {gpu_memory:.1f} MB"
        )

    # ========================================================
    # PHASE E: SAVE CHECKPOINTS
    # ========================================================

    if update % 10 == 0:

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "update": update,
                "global_step": global_step,
                "average_reward": avg_score
            },
            "lunar_lander_continuous_ppo_checkpoint.pth"
        )

        print("Checkpoint saved.")

    # Save best rolling reward

    if (
        len(recent_scores) >= 20
        and avg_score > best_average_reward
    ):

        best_average_reward = avg_score

        torch.save(
            model.state_dict(),
            "lunar_lander_continuous_ppo_best.pth"
        )


# ============================================================
# 11. SAVE FINAL MODEL
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "total_timesteps": global_step
    },
    "lunar_lander_continuous_ppo_final.pth"
)

print("\nTraining completed.")

print(
    "Final 20-episode average:",
    round(
        np.mean(all_episode_scores[-20:]), 2
    ) if all_episode_scores else "No completed episodes"
)

print(
    "Best rolling average:",
    round(best_average_reward, 2)
)

env.close()


# ============================================================
# 12. GRAPHICAL EVALUATION
# ============================================================

print("\nLaunching continuous LunarLander simulation...")

visual_env = gym.make(
    ENV_ID,
    render_mode="human"
)

model.eval()

evaluation_scores = []

for demo in range(5):

    state, _ = visual_env.reset()

    done = False

    score = 0

    while not done:

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            action = model.get_deterministic_action(
                state_tensor
            )

        env_action = action.squeeze(0).cpu().numpy()

        state, reward, terminated, truncated, _ = (
            visual_env.step(env_action)
        )

        done = terminated or truncated

        score += reward

    evaluation_scores.append(score)

    print(
        f"Landing {demo + 1}: "
        f"Score = {score:.2f}"
    )


# ============================================================
# 13. FINAL EVALUATION
# ============================================================

print("\n" + "=" * 65)

print("CONTINUOUS PPO EVALUATION RESULTS")

print("=" * 65)

print(
    "Average evaluation score:",
    round(np.mean(evaluation_scores), 2)
)

print(
    "Best evaluation score:",
    round(max(evaluation_scores), 2)
)

print(
    "Episodes scoring 200 or more:",
    sum(
        score >= 200
        for score in evaluation_scores
    ),
    "/ 5"
)

print("=" * 65)

visual_env.close()

print("\nCONTINUOUS PPO GPU TRAINING FINISHED!")
