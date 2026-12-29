# LunarLander Reinforcement Learning Benchmark

## Double DQN vs. Discrete PPO vs. Continuous PPO (PyTorch + Gymnasium)

This project documents three reinforcement-learning implementations for
the Gymnasium LunarLander environment:

1.  **Double DQN** --- value-based reinforcement learning for discrete
    actions.
2.  **PPO (Discrete)** --- policy-gradient reinforcement learning for
    `LunarLander-v3`.
3.  **PPO (Continuous)** --- policy-gradient reinforcement learning for
    `LunarLanderContinuous-v3`.

The implementations use PyTorch and automatically select CUDA when
available. The discrete benchmark script also plots the learning curves
of Double DQN and discrete PPO.

> **Important:** The benchmark code and the continuous PPO code are
> separate experiments. The discrete benchmark compares Double DQN and
> discrete PPO on `LunarLander-v3`. Continuous PPO uses the different
> `LunarLanderContinuous-v3` environment and should be evaluated
> separately.

------------------------------------------------------------------------

## 1. Project structure

A suggested project layout:

``` text
pytorch/
├── rl_gpu/
├── LunarLander_DQN_PPO_Benchmark.py
├── LunarLander_Continuous_PPO_GPU.py
├── dqn_vs_ppo_benchmark.png
├── lunar_lander_continuous_ppo_checkpoint.pth
├── lunar_lander_continuous_ppo_best.pth
└── lunar_lander_continuous_ppo_final.pth
```

Use the filenames that match your actual script files. The checkpoint
names above are those used by the continuous PPO implementation
described in the project notes.

------------------------------------------------------------------------

## 2. Environment and dependencies

### Hardware

-   NVIDIA GPU with a CUDA-compatible driver is recommended.
-   CPU execution is possible because the scripts select CUDA when
    available and otherwise use CPU.
-   LunarLander simulation and rendering are performed by Gymnasium on
    the CPU. PyTorch neural-network operations and GPU-resident tensors
    use CUDA when available.

### Ubuntu setup

Install system packages:

``` bash
sudo apt update
sudo apt install -y python3-full python3-venv python3-dev build-essential swig libsdl2-dev
```

Create and activate a virtual environment:

``` bash
mkdir -p ~/Desktop/pytorch
cd ~/Desktop/pytorch

python3 -m venv rl_gpu
source rl_gpu/bin/activate
python -m pip install --upgrade pip
```

Install CUDA-enabled PyTorch (CUDA 12.8 wheel index):

``` bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Install Gymnasium, Box2D support, NumPy, Matplotlib and Pygame:

``` bash
python -m pip install "gymnasium[box2d]" numpy matplotlib pygame
```

Check PyTorch and CUDA:

``` bash
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)
PY
```

Do not install packages into Ubuntu's system Python. Activate the
virtual environment before installing packages or running the scripts.

------------------------------------------------------------------------

## 3. Implementation 1 --- Double DQN

### Environment

``` python
ENV_ID = "LunarLander-v3"
```

This is the discrete-action LunarLander environment. The agent chooses
among the environment's available discrete actions.

### Network

The Q-network is a multilayer perceptron:

-   Input: environment observation vector (8 values in LunarLander).
-   Hidden layer 1: 128 neurons, ReLU.
-   Hidden layer 2: 128 neurons, ReLU.
-   Output: one Q-value per discrete action.

Two networks are maintained:

-   **Policy network:** selects actions and is optimized during
    training.
-   **Target network:** supplies target Q-values and is updated using
    soft target updates.

### Main training configuration

  Parameter                                  Value
  ---------------------------- -------------------
  Total environment steps                  250,000
  Random seed                                   42
  Replay buffer capacity                    50,000
  Batch size                                    64
  Learning rate                             0.0005
  Discount factor (`gamma`)                   0.99
  Soft target update (`tau`)                 0.005
  Initial epsilon                             1.00
  Minimum epsilon                             0.01
  Epsilon decay steps                      100,000
  Loss                           Smooth L1 / Huber

### How Double DQN works

1.  The agent observes the current state.
2.  It chooses a random action according to epsilon, or selects the
    action with the highest policy-network Q-value.
3.  The transition is stored in the replay buffer.
4.  A random minibatch is sampled from replay memory.
5.  The policy network selects the best next action.
6.  The target network evaluates that selected action.
7.  The Huber loss is minimized and the target network is softly
    updated.

The key Double DQN distinction is that action selection and action
evaluation use separate networks. This helps reduce the overestimation
bias associated with standard DQN.

### Run

``` bash
cd ~/Desktop/pytorch
source rl_gpu/bin/activate
python LunarLander_DQN_PPO_Benchmark.py
```

The benchmark script runs Double DQN first, then discrete PPO, and
generates the comparison plot after both training runs finish.

------------------------------------------------------------------------

## 4. Implementation 2 --- PPO for discrete actions

### Environment

``` python
ENV_ID = "LunarLander-v3"
```

This PPO agent uses the same discrete-action environment as Double DQN,
allowing a comparison between a value-based algorithm and a
policy-gradient algorithm.

### Actor-Critic network

The network has a shared feature extractor followed by two output heads:

-   Shared layer 1: 128 neurons, Tanh.
-   Shared layer 2: 128 neurons, Tanh.
-   Actor head: outputs action logits for a categorical action
    distribution.
-   Critic head: estimates the value of the current state.

The actor samples actions from a `Categorical` distribution. The critic
estimates state value for advantage calculation.

### Main training configuration

  Parameter                       Value
  --------------------------- ---------
  Total environment steps       250,000
  Random seed                        42
  Rollout length                  2,048
  Minibatch size                     64
  Update epochs                      10
  Learning rate                  0.0003
  Discount factor (`gamma`)        0.99
  GAE lambda                       0.95
  PPO clip epsilon                 0.20
  Entropy coefficient              0.01
  Gradient norm limit               0.5

### PPO training flow

1.  Collect a rollout using the current policy.
2.  Store states, actions, log probabilities, rewards, done flags and
    value estimates.
3.  Estimate advantages using Generalized Advantage Estimation (GAE).
4.  Calculate returns from advantages and value estimates.
5.  Shuffle the rollout and split it into minibatches.
6.  Recalculate action log probabilities under the updated policy.
7.  Apply the clipped PPO objective, critic loss and entropy bonus.
8.  Repeat optimization for the configured number of epochs.

PPO limits policy updates using a clipped probability ratio. This helps
prevent a single update from changing the policy too aggressively.

### Run

The discrete PPO implementation is included in the benchmark script:

``` bash
cd ~/Desktop/pytorch
source rl_gpu/bin/activate
python LunarLander_DQN_PPO_Benchmark.py
```

------------------------------------------------------------------------

## 5. Implementation 3 --- PPO for continuous actions

### Environment

``` python
ENV_ID = "LunarLanderContinuous-v3"
```

Unlike `LunarLander-v3`, this environment uses continuous-valued
actions. The policy produces a Gaussian action distribution rather than
a categorical distribution.

### Actor-Critic network

The continuous PPO implementation uses:

-   Shared feature layers with 128 units and Tanh activations.
-   Actor mean output for the continuous action dimensions.
-   Learnable Gaussian log standard deviation.
-   Critic output for the state-value estimate.
-   A tanh transformation to constrain sampled actions, followed by
    scaling to the environment's action bounds.

The implementation stores the pre-tanh Gaussian samples in the rollout.
During PPO optimization, it recomputes their log probabilities and
applies the tanh transformation correction so the probability ratio is
consistent with the transformed action distribution.

### Main training configuration

The continuous PPO script described in this project uses:

  Parameter                       Value
  --------------------------- ---------
  Total environment steps       400,000
  Random seed                        42
  Rollout length                  2,048
  Minibatch size                     64
  Update epochs                      10
  Learning rate                  0.0003
  Discount factor (`gamma`)        0.99
  GAE lambda                       0.95
  PPO clip epsilon                 0.20
  Entropy coefficient             0.001
  Gradient norm limit               0.5

The implementation uses GPU-resident rollout tensors and periodically
saves checkpoints. It also performs deterministic graphical evaluation
after training.

### Expected output files

``` text
lunar_lander_continuous_ppo_checkpoint.pth
lunar_lander_continuous_ppo_best.pth
lunar_lander_continuous_ppo_final.pth
```

### Run

``` bash
cd ~/Desktop/pytorch
source rl_gpu/bin/activate
python LunarLander_Continuous_PPO_GPU.py
```

The script name above is the suggested filename. If you saved the
corrected continuous PPO code under a different name, substitute that
filename.

------------------------------------------------------------------------

## 6. Double DQN vs. PPO

  ------------------------------------------------------------------------------------
  Feature           Double DQN         Discrete PPO       Continuous PPO
  ----------------- ------------------ ------------------ ----------------------------
  Environment       `LunarLander-v3`   `LunarLander-v3`   `LunarLanderContinuous-v3`

  Action space      Discrete           Discrete           Continuous

  Learning approach Value-based,       Policy gradient,   Policy gradient, on-policy
                    off-policy         on-policy          

  Main network      Q-network          Actor-Critic       Gaussian Actor-Critic

  Experience        Replay buffer      Rollout batches    Rollout batches
  handling                                                

  Exploration       Epsilon-greedy     Categorical policy Gaussian policy sampling
                                       sampling           

  Policy update     TD / Double DQN    Clipped PPO        Clipped PPO objective
                    target             objective          

  Advantage         Not used           GAE                GAE
  estimation                                              
  ------------------------------------------------------------------------------------

### Which should be used?

-   **Double DQN:** useful for discrete action spaces and demonstrates
    replay buffers, Q-learning and target networks.
-   **Discrete PPO:** useful for stable policy optimization in discrete
    action spaces.
-   **Continuous PPO:** appropriate when the control problem requires
    continuous-valued actions.

The continuous and discrete LunarLander environments have different
action spaces, so their scores should not be treated as a direct
apples-to-apples algorithm comparison.

------------------------------------------------------------------------

## 7. Benchmark chart

After Double DQN and discrete PPO have both completed, the benchmark
script:

-   Extracts episode rewards and corresponding environment timesteps.
-   Computes a 20-episode moving average.
-   Plots raw episode rewards with lower opacity.
-   Plots the smoothed reward curves.
-   Adds a reference line at reward 200.
-   Saves the chart as:

``` text
dqn_vs_ppo_benchmark.png
```

The chart compares the two algorithms on the same discrete-action
environment. It does not include continuous PPO unless a separate
continuous-PPO evaluation and plotting routine is added.

------------------------------------------------------------------------

## 8. Monitoring GPU usage

In another terminal:

``` bash
watch -n 1 nvidia-smi
```

Check CUDA from Python:

``` bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Low GPU utilization does not necessarily mean CUDA is not working.
LunarLander physics and rendering are CPU-based, and these relatively
small neural networks may not keep a GPU fully occupied.

------------------------------------------------------------------------

## 9. Important implementation notes

### Termination and truncation

Gymnasium returns both `terminated` and `truncated`. They have different
meanings:

-   `terminated`: the episode ended because a terminal condition was
    reached.
-   `truncated`: the episode ended because of an external limit, such as
    the time limit.

The supplied discrete benchmark code combines them into one `done` flag.
In its DQN target, this suppresses bootstrapping for both cases. In its
PPO GAE calculation, it also treats both as terminal. This is a
simplification; a more rigorous implementation should preserve the two
flags and bootstrap the value at time-limit truncations while stopping
advantage propagation across the episode boundary.

### PPO rollout length

The benchmark uses a rollout length of 2,048. The final rollout can take
the total step count slightly beyond the configured limit if the limit
is not divisible by the rollout length. If an exact timestep budget is
required, limit the final rollout to the remaining number of steps.

### Continuous action distribution

The continuous PPO implementation uses a squashed Gaussian policy. The
tanh correction is required when recomputing log probabilities for PPO's
probability ratio. The Gaussian entropy term is an approximation/proxy
for exploration; it is not the exact entropy of the transformed squashed
distribution.

### Script formatting

When saving Python scripts, copy only the Python code. Do not include
Markdown fence lines such as:

``` text
```python
```

Those lines are Markdown formatting, not Python syntax, and will cause a
`SyntaxError` if pasted into a `.py` file.

------------------------------------------------------------------------

## 10. Troubleshooting

### `ModuleNotFoundError: No module named 'gymnasium'`

Activate the project virtual environment and install the dependencies
inside it:

``` bash
cd ~/Desktop/pytorch
source rl_gpu/bin/activate
python -m pip install "gymnasium[box2d]" numpy matplotlib pygame
```

Run with `python`, not `/usr/bin/python`.

### Box2D installation errors

Install the system prerequisites and retry inside the virtual
environment:

``` bash
sudo apt install -y swig build-essential python3-dev
source ~/Desktop/pytorch/rl_gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install "gymnasium[box2d]"
```

### CUDA is unavailable

Check the NVIDIA driver:

``` bash
nvidia-smi
```

Then check PyTorch:

``` bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

If the installed PyTorch build is CPU-only, reinstall the CUDA-enabled
build in the virtual environment using the PyTorch installation command
in Section 2.

### Matplotlib cannot open a display

For a headless run, use a non-interactive Matplotlib backend before
importing `pyplot`:

``` python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

The benchmark will still save the PNG chart. Remove or avoid
`plt.show()` for a headless session.

------------------------------------------------------------------------

## 11. Reproducibility

The scripts set Python, NumPy and PyTorch seeds to 42. Exact
reproducibility is not guaranteed across hardware, CUDA versions, driver
versions or Gymnasium/Box2D releases.

For a fair benchmark:

-   Use the same environment version and training budget for Double DQN
    and discrete PPO.
-   Keep the random seed and evaluation procedure consistent.
-   Run multiple independent seeds and report mean and standard
    deviation.
-   Evaluate trained agents over multiple episodes rather than relying
    on a single episode.
-   Keep discrete and continuous environment results separate.

------------------------------------------------------------------------

## 12. Summary

This project demonstrates three important reinforcement-learning
approaches:

-   **Double DQN** learns action values using replay memory and separate
    policy/target networks.
-   **Discrete PPO** learns a categorical policy using clipped policy
    updates and GAE.
-   **Continuous PPO** learns a squashed Gaussian policy for continuous
    control.

Together, the implementations provide a practical PyTorch-based
comparison of value-based and policy-gradient reinforcement learning,
including both discrete and continuous control tasks.
