**Challenge 3: Learning to Walk Again with PPO**

Daniel Netzl, k11705867

---

**Overview of Implementation**

This project implements a complete PPO (Proximal Policy Optimization) agent for the continuous control task `BipedalWalker-v3` using PyTorch. An actor-critic architecture, loss functions, optimization strategy, data processing pipeline, and a burst-style training regime were developed and lead to a final model that reached a reward of 169.966 on the leaderboard.


**Neural Architectures**

The agent is based on an actor-critic architecture, where actor and critic networks are modeled as separate two-layer MLPs with ReLU activations. Both networks are initialized with orthogonal weights to improve gradient flow during early training.

The actor outputs both mean (`mu`) and log standard deviation (`sigma_logits`) parameters for a Normal distribution. These are used to sample continuous actions using the reparameterization trick (`Normal.rsample()`), allowing gradients to flow through stochastic action sampling. `mu` is squashed via `tanh` to enforce action bounds, and `sigma_logits` is passed through `softplus` with a small epsilon for numerical stability.

The critic outputs scalar value estimates for each state.


**Action Distribution and Evaluation**

The `act()` method samples actions and log-probabilities using the current actor parameters. The `evaluate()` method returns the log probability, entropy, and state value estimate for given (state, action) pairs. Entropy is summed over dimensions and used in the PPO loss for exploration.


**Training Logic and Loss Functions**

The PPO loss was implemented with three components:

1. **Clipped Policy Loss**: Uses the surrogate objective with clipping range $\epsilon = 0.2$ to prevent policy divergence.
2. **Value Loss**: Mean squared error between predicted values and value targets derived via GAE.
3. **Entropy Bonus**: Penalizes low-entropy policies to encourage exploration.

Each term is scaled using the `loss_scales` dictionary:

* Policy loss: 1.0
* Value loss: 0.5
* Entropy loss: 0.001

These were empirically tuned for stability.


**Optimizers and Hyperparameters**

You used two separate optimizers:

* The actor optimizer uses Adam with `lr = 1e-4`, `betas = (0.9, 0.999)`, `weight_decay = 0`.
* The critic optimizer uses Adam with `lr = 5e-4` (a higher rate due to faster convergence needs), `betas = (0.9, 0.999)`, `weight_decay = 0`.

Gradient clipping with `max_grad_norm = 0.5` was applied to both actor and critic updates to prevent exploding gradients.


**Rollout Buffer and GAE**

The `RolloutBuffer` collects transitions during episodes and supports mini-batch sampling for burst updates. For each burst, Generalized Advantage Estimation (GAE) is used to compute advantage values and value targets. Bootstrapping with the value of the last state (if not terminal) is used.

Advantages are normalized before training, which is crucial for stabilizing the PPO update.

**Training Strategy: Multi-Burst Learning**

Training is organized in bursts of 200 episodes, repeated for up to 30 bursts. After each burst:

* Performance is evaluated based on average episode reward.
* If the improvement over the previous burst is less than a threshold (`improvement_threshold = 3.0`), a stalled counter is increased.
* If no improvement is seen for 3 consecutive bursts, training stops early.

This approach allowed efficient hyperparameter tuning while preventing overtraining or wasted compute time.

Within each burst, PPO training is done in epochs over collected trajectory segments (`n_epochs = 10`, `batch_size = 1024`, `horizon (capacity) = 2048`), following best practices for on-policy PPO optimization.

**Reward Shaping**

A custom reward transformation is applied. Negative rewards are smoothed with `5 * tanh(r / 50)`, reducing the harsh impact of penalties like falling. Positive rewards are scaled using a square root transformation. This shaping made learning more stable by keeping reward magnitudes balanced and gradients meaningful across steps.

**Logging and Checkpointing**

The `Logger` class tracks reward, policy/critic loss, entropy, and episode length and it saves best and regular checkpoints (Torch and ONNX formats). Gradient statistics can optionally be logged for variance analysis.

Each training burst saves model checkpoints if new maximum reward is achieved. A final ONNX export of the best actor network is provided for evaluation.

**Result**

The final trained PPO agent reached an average reward of **169.966**, demonstrating a successful and stable implementation.