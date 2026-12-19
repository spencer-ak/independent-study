# CartPole PPO results — 2026-11-05
PPO completed exactly **25,000 training environment steps** on CPU. The initial and final actor-critic networks were evaluated with deterministic actions on the same 50 fixed starting seeds. One training seed (42) was used.

| Measurement | Before RL | After RL |
| --- | ---: | ---: |
| Mean episode return | 100.96 | 500.00 |
| Standard deviation across evaluation episodes | 21.96 | 0.00 |
| Minimum episode return | 72 | 500 |
| Maximum episode return | 152 | 500 |
| Survived the 500-step limit | 0/50 | 50/50 |

The final checkpoint is [ppo-cartpole-25000.zip](ppo-cartpole-25000.zip). It was reloaded before evaluation. Policy weights changed, and the saved optimizer records 2,500 minibatch steps per parameter. The actor and critic each use two 64-unit tanh hidden layers; together they have 9155 parameters.

The learning call took 2.935 seconds, including 0.867 seconds for intermediate evaluation. This excludes dependency setup and the initial/final evaluations. Four environments each collected 250 steps per rollout, for 25 complete rollouts; evaluation interactions are excluded from the training budget.

CartPole supplies +1 per step, so an episode lasting 500 steps earns exactly 500 reward. All final evaluation episodes reached the environment time limit. This is a successful bounded evaluation on one trained agent; it does not establish performance across multiple training seeds or altered physics.

**RL ran and changed the network weights.** This run used random initialization. LLM-written initialization and quantization were not performed. The maritime Qwen experiment remains separate.

## Three paired examples

These were the first three evaluation seeds specified before training, without selecting for performance.

- **Seed 10000:** before RL, 145 steps / 145 reward (pole exceeded 12 degrees); after RL, 500 steps / 500 reward, ending at the time limit. [Before trace](examples/before-seed-10000.json), [after trace](examples/after-seed-10000.json).

- **Seed 10001:** before RL, 135 steps / 135 reward (pole exceeded 12 degrees); after RL, 500 steps / 500 reward, ending at the time limit. [Before trace](examples/before-seed-10001.json), [after trace](examples/after-seed-10001.json).

- **Seed 10002:** before RL, 152 steps / 152 reward (pole exceeded 12 degrees); after RL, 500 steps / 500 reward, ending at the time limit. [Before trace](examples/before-seed-10002.json), [after trace](examples/after-seed-10002.json).

## Learning figure

![PPO development learning curve and paired evaluation returns](learning-results.png)

CartPole-v1 PPO training, one seed (42), exactly 25,000 training steps. Left: blue mean return on ten fixed development starts; gray lines show each start, without smoothing. Right: paired returns for the same 50 evaluation starts before and after training; horizontal jitter separates overlaps. The dashed line marks the 500-step cap. No confidence interval or training-seed generalization is claimed. Observed evaluation mean: 100.96 before, 500.00 after.

Raw evidence: [protocol](protocol.json), [summary](summary.json), [evaluation episodes CSV](evaluation-episodes.csv), [verification](verification.json), [PPO training log](training-log/progress.csv). Rerun instructions, exact dependency lock and visualization software reference are in the project [README](../../README.md).
