# Learning to Walk Again with PPO

This project implements a Proximal Policy Optimization (PPO) agent for the continuous control task **BipedalWalker-v3**. The solution is based on a carefully tuned actor-critic architecture with custom reward shaping and a burst-style training regime.

## Objective

* Train an agent to master locomotion in BipedalWalker-v3.
* Stabilize training using PPO’s clipped loss formulation.
* Optimize hyperparameters and reward shaping to achieve leaderboard-level performance.

## Methodology

* **Architecture**:

  * Actor and critic as separate two-layer MLPs with ReLU activations.
  * Orthogonal initialization for improved gradient flow.
  * Actor outputs mean (μ) and log standard deviation for Normal distribution; actions sampled via reparameterization.
  * Critic outputs scalar state values.

* **Loss functions**:

  * Clipped policy loss with ε = 0.2.
  * Value loss (MSE vs. GAE-derived targets).
  * Entropy bonus to encourage exploration.
  * Loss scales: policy 1.0, value 0.5, entropy 0.001.

* **Optimization**:

  * Actor: Adam, lr = 1e-4.
  * Critic: Adam, lr = 5e-4.
  * Gradient clipping at 0.5.

* **Rollout and training**:

  * Rollout buffer with horizon = 2048, batch size = 1024, n\_epochs = 10.
  * Generalized Advantage Estimation (GAE) with bootstrapping and advantage normalization.
  * Multi-burst regime: bursts of 200 episodes, stopping after 3 stalled bursts (improvement < 3.0).

* **Reward shaping**:

  * Negative rewards smoothed: `5 * tanh(r / 50)`.
  * Positive rewards scaled via square root.
  * Balanced gradients and stabilized training.

* **Logging & checkpoints**:

  * Logger tracked rewards, losses, entropy, episode lengths.
  * Best models checkpointed in Torch and ONNX formats.

## Results

* Reached an average reward of **169.966** on the leaderboard.
* Stable convergence across bursts with controlled variance.
* Reward shaping significantly improved robustness by preventing collapse from harsh penalties.

**Takeaway**
A structured PPO pipeline with tuned hyperparameters, advantage normalization, and reward shaping yields a strong, stable policy for continuous control.
