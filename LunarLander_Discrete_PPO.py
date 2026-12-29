import random
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
import torch.optim as optim

from torch.distributions import Categorical


# ============================================================
# 1. GPU CONFIGURATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Check your NVIDIA driver and PyTorch."
    )

device = torch.device("cuda:0")

print("=" * 65)
print("LUNAR LANDER - PPO GPU TRAINING")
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
# 3. ACTOR-CRITIC NETWORK
# ============================================================

class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        # Shared feature extractor

        self.shared = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh()

        )

        # Actor: action probabilities

        self.actor = nn.Linear(
            128,
            action_dim
        )

        # Critic: state value

        self.critic = nn.Linear(
            128,
            1
        )

    def get_action_and_value(self, x, action=None):

        features = self.shared(x)

        logits = self.actor(features)

        distribution = Categorical(
            logits=logits
        )

        if action is None:

            action = distribution.sample()

        log_prob = distribution.log_prob(action)

        entropy = distribution.entropy()

        value = self.critic(features)

        return (
            action,
            log_prob,
            entropy,
            value
        )

    def get_value(self, x):

        features = self.shared(x)

        return self.critic(features)


# ============================================================
# 4. ENVIRONMENT
# ============================================================

env = gym.make(
    "LunarLander-v3"
)

state_dim = env.observation_space.shape[0]

action_dim = env.action_space.n

print("\nEnvironment: LunarLander-v3")
print("State dimensions:", state_dim)
print("Action dimensions:", action_dim)


# ============================================================
# 5. MODEL AND OPTIMIZER
# ============================================================

model = ActorCritic(
    state_dim,
    action_dim
).to(device)

optimizer = optim.Adam(
    model.parameters(),
    lr=3e-4
)


# ============================================================
# 6. PPO HYPERPARAMETERS
# ============================================================

TOTAL_TIMESTEPS = 300_000

ROLLOUT_STEPS = 2048

BATCH_SIZE = 64

UPDATE_EPOCHS = 10

GAMMA = 0.99

GAE_LAMBDA = 0.95

CLIP_EPS = 0.2

VALUE_COEF = 0.5

ENTROPY_COEF = 0.01

MAX_GRAD_NORM = 0.5

NUM_UPDATES = TOTAL_TIMESTEPS // ROLLOUT_STEPS


# ============================================================
# 7. TRAINING STORAGE ON GPU
# ============================================================

states_buffer = torch.zeros(
    (ROLLOUT_STEPS, state_dim),
    dtype=torch.float32,
    device=device
)

actions_buffer = torch.zeros(
    ROLLOUT_STEPS,
    dtype=torch.long,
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
# 8. TRAINING INITIALIZATION
# ============================================================

state, _ = env.reset(seed=SEED)

episode_reward = 0

recent_scores = []

all_episode_scores = []

global_step = 0

best_average_reward = -float("inf")

print("\nStarting PPO training on:", device)

print("Total timesteps:", TOTAL_TIMESTEPS)

print("Total PPO updates:", NUM_UPDATES)

print("=" * 65)


# ============================================================
# 9. PPO TRAINING LOOP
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

            action, log_prob, _, value = (
                model.get_action_and_value(
                    state_tensor
                )
            )

        next_state, reward, terminated, truncated, _ = (
            env.step(action.item())
        )

        done = terminated or truncated

        # Store rollout directly on GPU

        states_buffer[step] = state_tensor

        actions_buffer[step] = action

        log_probs_buffer[step] = log_prob

        rewards_buffer[step] = reward

        values_buffer[step] = value.squeeze()

        dones_buffer[step] = float(done)

        terminated_buffer[step] = float(terminated)

        # Bootstrap value for next state.
        # A time-limit truncation can still bootstrap.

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

            # Do not bootstrap after true termination.

            bootstrap_mask = (
                1.0 - terminated_buffer[t]
            )

            # Do not carry GAE across episode boundaries.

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

        returns = advantages + values_buffer

        # Normalize advantages

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

    # ========================================================
    # PHASE C: PPO POLICY OPTIMIZATION
    # ========================================================

    model.train()

    total_policy_loss = 0.0

    total_value_loss = 0.0

    total_entropy = 0.0

    minibatch_count = 0

    for epoch in range(UPDATE_EPOCHS):

        # Shuffle minibatches on GPU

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

            mb_actions = actions_buffer[mb_indices]

            mb_old_log_probs = (
                log_probs_buffer[mb_indices]
            )

            mb_advantages = advantages[mb_indices]

            mb_returns = returns[mb_indices]

            # Evaluate new policy

            _, new_log_probs, entropy, new_values = (
                model.get_action_and_value(
                    mb_states,
                    mb_actions
                )
            )

            new_values = new_values.squeeze(-1)

            # Probability ratio

            ratio = (
                new_log_probs - mb_old_log_probs
            ).exp()

            # PPO clipped objective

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

            policy_loss = -torch.min(
                surrogate_1,
                surrogate_2
            ).mean()

            # Critic loss

            value_loss = (
                (new_values - mb_returns) ** 2
            ).mean()

            value_loss = 0.5 * value_loss

            # Entropy bonus

            entropy_loss = entropy.mean()

            # Combined PPO loss

            loss = (
                policy_loss
                + VALUE_COEF * value_loss
                - ENTROPY_COEF * entropy_loss
            )

            # Backpropagation

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            optimizer.step()

            total_policy_loss += policy_loss.item()

            total_value_loss += value_loss.item()

            total_entropy += entropy_loss.item()

            minibatch_count += 1

    # ========================================================
    # PHASE D: TRAINING MONITORING
    # ========================================================

    avg_policy_loss = (
        total_policy_loss / max(minibatch_count, 1)
    )

    avg_value_loss = (
        total_value_loss / max(minibatch_count, 1)
    )

    avg_entropy = (
        total_entropy / max(minibatch_count, 1)
    )

    avg_score = (
        np.mean(recent_scores[-20:])
        if recent_scores else float("nan")
    )

    gpu_memory = (
        torch.cuda.memory_allocated() / 1024**2
    )

    if update % 5 == 0:

        print(
            f"Update {update}/{NUM_UPDATES} | "
            f"Steps: {global_step} | "
            f"Average Reward: {avg_score:.2f} | "
            f"Policy Loss: {avg_policy_loss:.5f} | "
            f"Value Loss: {avg_value_loss:.5f} | "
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
            "lunar_lander_ppo_checkpoint.pth"
        )

        print("PPO checkpoint saved.")

    # Save best observed rolling average

    if (
        len(recent_scores) >= 20
        and avg_score > best_average_reward
    ):

        best_average_reward = avg_score

        torch.save(
            model.state_dict(),
            "lunar_lander_ppo_best.pth"
        )


# ============================================================
# 10. SAVE FINAL PPO MODEL
# ============================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "total_timesteps": global_step
    },
    "lunar_lander_ppo_final.pth"
)

print("\nPPO training completed.")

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
# 11. VISUAL EVALUATION
# ============================================================

print("\nLaunching LunarLander graphical simulation...")

visual_env = gym.make(
    "LunarLander-v3",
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

            # Deterministic evaluation:
            # choose action with highest actor logit.

            features = model.shared(
                state_tensor
            )

            logits = model.actor(
                features
            )

            action = logits.argmax().item()

        state, reward, terminated, truncated, _ = (
            visual_env.step(action)
        )

        done = terminated or truncated

        score += reward

    evaluation_scores.append(score)

    print(
        f"Landing {demo + 1}: "
        f"Score = {score:.2f}"
    )


# ============================================================
# 12. FINAL EVALUATION SUMMARY
# ============================================================

print("\n" + "=" * 65)

print("PPO EVALUATION RESULTS")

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
    "Successful attempts (score >= 200):",
    sum(
        score >= 200
        for score in evaluation_scores
    ),
    "/ 5"
)

print("=" * 65)

visual_env.close()

print("\nPPO GPU EXECUTION FINISHED!")
