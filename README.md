# G1 humanoid: learned release timing for walking throws (MuJoCo, TD3)

A simulated Unitree G1 walks forward and throws a ball at a target whose distance changes every episode (3.3-5.0 m). A TD3 agent learns **when to release** the ball; a pretrained walking policy drives the legs.

**Result** (`bandit_bigball`, deterministic sweep over 20 target distances, `train/runs/bandit_bigball/best_metrics.json`): mean landing miss 0.177 m, every target hit within 0.5 m, no falls.

## The idea

Trained as an ordinary multi-step task (release timing as one of 24 action channels at 50 Hz, ~250 steps per episode), TD3 did not learn to aim. We reformulated it as a **one-step contextual bandit** (`train/release_bandit_env.py`): one env step = one full walk-and-throw rollout, so each transition is `target distance -> release time -> landing reward` (`-miss - 5*fell`). The body motion is fixed during the rollout, so exploration cannot destabilise the gait.

**Limit:** release happens on discrete physics steps, so the policy lands in four distance bands (about 3.42, 3.99, 4.38, 4.88 m; see `per_distance_throw` in the metrics file). It is coarse aiming that meets the 0.5 m tolerance, not continuous control.

A second controller, `td3_throw_human`, learns a standing throw from scratch (no scripted swing, landing-error reward only, elbow limited to a human range).

## Run it

```bash
pip install -r requirements.txt        # Python 3.13
cd train
python view_bandit.py --run bandit_bigball --mode compare   # no-RL baseline, then the learned policy
python train_release_bandit.py --target-r 3.3 5.0 --steps 6000 --name bandit_v1   # retrain (GPU)
python eval_td3.py --run td3_throw_human --view                    # standing throw learned from scratch
```

## Team and credit

Built by a six-person team at the Audi Development Camp 2026 (Győr, July 2026).

Code contributions below are taken from the git history.

- **Ali Emre Özcan** (project manager, integration lead): pinned-base throw environment and PPO baseline (`env.py`, `gym_env.py`, first commit), the bandit trainer and evaluation sweep (`train_release_bandit.py`), the from-scratch throw (`td3_throw_human`), plotting and video scripts, both final training runs.
- **Ran Bi** (RL lead, simulation graphics): TD3 training/eval scripts, walk-and-throw environment and walking-policy integration (`walking_throw_env.py`, `walk_policy.py`), branches `TD3_*`.
- **Erick Sérgio de Ascensão Francisco Sumane:** technical writing, RL research.
- **Yi Dongyan:** baseline and benchmark survey.
- **Lea Eickmeyer:** literature and related work.
- **Sofija Matović:** literature and narrative.

## Third-party

- Robot model: MuJoCo Menagerie `unitree_g1` (Google DeepMind).
- `pretrained/g1_walk_policy_lstm.pt`: from [HusseinLezzaik/unitree-g1-bipedal-rl-walk](https://github.com/HusseinLezzaik/unitree-g1-bipedal-rl-walk), based on Unitree `unitree_rl_gym` (BSD-3-Clause). Not trained by us.

Longer write-up (motivation, architecture, training details): `docs/details.md`.
