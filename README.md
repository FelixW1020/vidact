# vidact: does action-free video help a video-action policy when labelled demos are scarce?

**Status: in progress.** Numbers below are filled in as runs finish. Last update 13 Dec 2026.

## Question

A video-action policy splits control into two models:

1. A **video model** predicts the next 16 camera frames from the last 9 frames and the task instruction.
2. An **inverse dynamics model (IDM)** reads the actions off the current frame and the predicted frames.

Only the IDM needs action labels, so the video model can also learn from video that has no actions. This study asks:

- With only 3 or 10 labelled demos per task, does adding action-free video of *other* tasks make the policy better?
- How does the gain scale with the amount of that video?
- How does the policy compare with behaviour cloning and SmolVLA trained on the same labelled demos?

## Setup

| | |
|---|---|
| Benchmark | LIBERO-Goal, 10 tasks, all in the same scene (`HuggingFaceVLA/libero`, task_index 10–19) |
| Labelled demos | first 3 or 10 demos per task; the last 5 per task are held out for checkpoint selection and diagnostics |
| Action-free pool | LIBERO-90 videos (`jesbu1/libero_90_lerobot`), 30 episodes per task, actions discarded. Nested subsets of 0 / 9 / 18 / 36 / 72 tasks |
| Video model | LTX-Video 0.9.5 (2B), LoRA rank 128, 512×512, 9 context frames → 16 future frames at 20 Hz. Context latents are kept clean (timestep 0); flow-matching loss only on future latents. Half of each batch comes from the target demos and half from the pool, so every condition sees the target demos equally often. 6,000 steps, batch 16 |
| IDM | ResNet-18 over the current front and wrist frames, predicted front frames at +4/+8/+12/+16, and proprioception → 16 actions. Trained with synthetic damage on the future frames (blur, low resolution, JPEG, noise) |
| BC control | the same network without future frames and with a task embedding |
| SmolVLA | `lerobot-train --policy.type=smolvla --policy.load_vlm_weights=true` on the same labelled episodes: 20k steps for 10 demos/task, 10k for 3 |
| Evaluation | the same 200 episodes for every method: LIBERO's fixed initial states 0–19 for each of the 10 tasks. Max 300 steps; replan every 8 steps. All methods, including SmolVLA, run in one harness (`sim.py`, `eval.py`) so the episodes, image flips and action handling match exactly |

## Results so far

### Closed loop, LIBERO-Goal (200 episodes per row)

| Policy | Labelled demos / task | Action-free pool | Success |
|---|---|---|---|
| BC | 10 | – | **84.5%** (169/200) |
| BC | 3 | – | **64.5%** (129/200) |
| SmolVLA | 10 | – | **87.5%** (175/200) |
| SmolVLA | 3 | – | training |
| Video model → IDM | 3 | 72 tasks | stopped after the first 16 episodes (task 0): 0/16. BC scores 4/20 on task 0 |

With 10 demos, BC already reaches 84.5%, which leaves little room for a gain. The main comparison is therefore at 3 demos per task.

### Offline diagnostic: where does the chain lose accuracy?

One closed-loop run of the video policy takes about 4 hours on one GPU. `diag.py` is a 5-minute proxy, run on 151 moments from the held-out demos. At each moment it feeds the IDM four kinds of future frames and measures how far the predicted 16-step action chunk is from the demonstrated one. The error is L1 on normalised arm actions; the gripper is scored separately.

3 demos/task, video model trained with all 72 pool tasks (`results/diag/d3_p72/diag.json`):

| Future frames given to the IDM | Action error ↓ | Gripper accuracy |
|---|---|---|
| **true** future frames (ceiling) | **0.381** | 96.5% |
| none, BC (3 demos) | 0.412 | 96.6% |
| **predicted** by the video model (the policy) | 0.431 | 96.2% |
| current frame repeated (no motion) | 0.500 | 94.5% |

- **The IDM needs good future frames.** With true future frames it beats BC, so future frames do carry the information the approach relies on.
- **The video model is the bottleneck at 3 demos.** Its predictions (PSNR 25 dB against the true frames) recover about 60% of the gap between "no motion" and "true future". That is not enough to beat BC.
- **The failure is motion, not image quality.** In the frame grids (`results/diag/d3_p72/grid_*.png`, true frames on top, predicted below), the predicted arm moves in the right direction but lags behind, and it blurs at +12 and +16 frames.
- **More sampling does not help.** Doubling the denoising steps from 12 to 24 left the error unchanged.

### In flight

- The pool-size sweep at 3 demos (0 / 9 / 18 / 36 / 72 tasks) and at 10 demos (0 / 72). Each gets the offline diagnostic; closed-loop runs only for the 0-vs-72 pairs.
- An IDM trained on the video model's own predictions for the labelled demos, so it learns to read lagged, blurred futures (`gen_preds.py`, `idm.py --preds`).
- SmolVLA at 3 demos per task (10k steps).

## Files

| File | Purpose |
|---|---|
| `prep_data.py` | download the LeRobot datasets; write per-episode `.npz` (256 px front, 128 px wrist, state, actions) |
| `cache_latents.py` | encode 25-frame clips with the LTX VAE; encode task prompts with T5 |
| `ltx.py` | LTX-Video pieces: VAE encode/decode, context-conditioned flow loss, Euler sampler |
| `train_video.py` | LoRA fine-tuning with an optional action-free pool |
| `idm.py` | IDM and BC training (`--preds` mixes in predicted futures) |
| `policy.py` | video→IDM policy, BC policy, and the SmolVLA wrapper |
| `sim.py`, `eval.py` | parallel LIBERO rollouts on fixed initial states |
| `diag.py` | offline diagnostic above |
| `gen_preds.py` | video-model predictions on the labelled demos, used to train the IDM |
| `check_*.py`, `test_sim.py` | checks: dataset orientation matches the simulator, VAE reconstruction (34 dB at 512 px), simulator speed |
| `results/` | evaluation rows, diagnostics, training curves (`sync_results.sh` pulls them from the GPU machines) |

Checks done before the runs:

- Replaying the dataset's actions open-loop in the simulator succeeds in 7 of 10 tasks, so the action convention matches.
- The VAE is causal: context latents do not change when the future frames change (maximum difference 0.03 against latent std 0.89).
