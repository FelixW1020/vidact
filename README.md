# vidact: does action-free video help a video-action policy when labelled demos are scarce?

> **Project site: https://felixw1020.github.io/vidact-site/** (the full write-up with interactive charts).
>
> **Status: complete. Last update 14 Dec 2026.** The episode-start fix with 72 pool tasks did not finish: the provider shut down the H100 running it (section 5).
> Every number here comes from a file in [`results/`](results/), and [`make_figures.py`](make_figures.py) rebuilds every figure from those files.

![BC vs the video policy vs the video policy with the episode-start fix, same episode](figures/rollout_main.gif)

*"Put the wine bottle on top of the cabinet", initial state 5, 10 labelled demos per task.*
- *Left: BC, success in 95 steps.*
- *Middle: the video model → IDM policy, which times out at 300 steps.*
- *Right: the same policy after the episode-start fix (section 5), success in 126 steps.*

*The fix helps on this task (2 → 13 of 20). On most other tasks the video policy still fails (section 4).*

## TL;DR

The setup: a video model (LTX-Video 2B + LoRA) predicts the next 16 camera frames, and an inverse dynamics model (IDM) turns them into actions. It is tested on LIBERO-Goal with only 3 or 10 labelled demos per task, plus 0 to 72 tasks of action-free robot video.

![Closed-loop success](figures/success.png)

1. **In closed loop the video-action policy loses badly to plain behaviour cloning.**
   - Video model → IDM: 4% (3 demos), 8.5% (10 demos).
   - BC: 64.5% and 84.5%. SmolVLA: 72.5% and 87.5%.
2. **Offline it looked close, and the offline check was misleading.** On held-out demo moments, the IDM's action error with predicted futures was only about 5% worse than BC's. With the *true* future frames it was about 8% better than BC.
3. **The failure is at the first move.**
   - At the start of a LIBERO-Goal episode all ten tasks look identical, so only the instruction says where to go.
   - The video model barely uses the instruction there: swapping in a wrong one hardly changes its first prediction.
   - The arm makes a generic move toward the middle of the table, and the model then reads the task from that motion and follows its own mistake.
   - Letting BC make the first 16 steps lifts the video policy from 8% to 48% on the same 50 episodes.
4. **A training-side fix more than doubles success: 8.5% → 19.5%.** The fix oversamples episode-start clips and drops the instruction 10% of the time, which enables classifier-free guidance. Afterwards a wrong instruction clearly hurts at t = 0: action error 0.40 vs 0.67. The policy is still far behind BC.
5. **Action-free video did not help the actions.**
   - The pool lowers the video model's held-out loss and stops it overfitting.
   - Action error with predicted futures stays flat from 0 to 72 pool tasks: 0.435 → 0.431.
   - Closed loop shows no gain: 2.5% → 4.0% with 3 demos, 8.5% → 4.5% with 10.

**What I take from it.** With a small video model fine-tuned on a few demos, the bottleneck is not the amount of video. It is whether the model commits to the *instructed* goal before any motion makes the goal visible. Generic action-free video from other tasks cannot teach that. Language-grounded pretraining at much larger scale, or task-specific starts, would have to.

## Why this question

Video-action policies ("predict the future video, then read the actions off it") split control into two models:

1. A **video model** that imagines the next half-second of camera frames, given the recent frames and the instruction.
2. An **inverse dynamics model (IDM)** that turns "now" plus "imagined future" into motor commands.

Only the IDM needs action labels. The video model can learn from *any* video of the robot, including footage with no actions recorded. If that transfer is real, a new task needs far fewer teleoperated demos.

This repo tests that claim in a controlled setting. The labelled data is held fixed and tiny (3 or 10 demos per task). Only the amount of action-free video of *other* tasks in the same robot domain changes.

```mermaid
flowchart LR
    subgraph inputs[" "]
        C["last 9 front-camera frames"]
        T["task instruction"]
    end
    C --> V["Video model<br/>LTX-Video 2B + LoRA"]
    T --> V
    V -->|"16 predicted frames<br/>(uses +4, +8, +12, +16)"| I["IDM<br/>ResNet-18"]
    N["current front + wrist frames,<br/>proprioception"] --> I
    I -->|"16 actions, execute 8,<br/>then re-plan"| R["robot"]
    P[("action-free video<br/>LIBERO-90, 0–72 tasks")] -.->|trains| V
    L[("labelled demos<br/>3 or 10 per task")] -.->|trains| V
    L -.->|trains| I
```

## Setup

| | |
|---|---|
| **Benchmark** | LIBERO-Goal: 10 tasks in one kitchen scene, so the policy must follow the instruction ([`HuggingFaceVLA/libero`](https://huggingface.co/datasets/HuggingFaceVLA/libero), task_index 10–19, 428 demos). |
| **Labelled demos** | The first 3 or 10 demos of each task. The last 5 per task are held out for checkpoint selection and the offline diagnostic. |
| **Action-free pool** | LIBERO-90 ([`jesbu1/libero_90_lerobot`](https://huggingface.co/datasets/jesbu1/libero_90_lerobot)): 30 videos per task, actions discarded. Same robot, other scenes and tasks. "Turn on the stove" is excluded because it duplicates a LIBERO-Goal task. Nested subsets: 0, 9, 18, 36 and 72 tasks, from a fixed random order, so each subset contains the smaller ones. |
| **Video model** | [LTX-Video 0.9.5](https://huggingface.co/Lightricks/LTX-Video-0.9.5) (2B), LoRA rank 128 on attention and MLP projections. 512×512, 25-frame clips at 20 Hz: 9 context frames, then 16 future frames. The causal VAE turns the 9 context frames into exactly 2 latent frames, which stay clean (per-token timestep 0). The flow-matching loss covers only the 2 future latent frames. 6,000 steps, batch 16, lr 1e-4 with cosine decay. Sampling: 12 Euler steps. |
| **Batch mix** | With a pool, each batch is half target demos and half pool clips, so every condition sees the target demos equally often. Only the extra video differs. |
| **IDM** | ImageNet ResNet-18 shared across 6 images: current front, current wrist, and predicted front at +4/+8/+12/+16. A learned slot embedding marks each image. Proprioception (8-d) is added, then an MLP outputs a 16×7 action chunk. L1 loss on normalised actions. During training, half the samples have their future frames damaged (blur, low resolution, JPEG, noise) so the IDM tolerates imperfect predictions. 20k steps, batch 64. |
| **BC control** | The same network and recipe, without future frames and with a task embedding. The only difference from the video policy is the imagined future. |
| **SmolVLA** | `lerobot-train --policy.type=smolvla --policy.load_vlm_weights=true` on the same labelled episodes: 20k steps for 10 demos per task, 10k for 3. |
| **Closed-loop evaluation** | Every method runs the **same 200 episodes**: LIBERO's fixed initial states 0–19 for each of the 10 tasks. Maximum 300 steps, the first 10 steps are no-ops while objects settle, and each policy re-plans every 8 steps. SmolVLA runs inside the same harness ([`policy.py`](policy.py) `SmolVLAPolicy`), so the episodes, image orientation and gripper handling are identical across methods. |

### Design choices and why

- **3 demos per task is the main regime.** BC with 10 demos already reaches 84.5%, which leaves little room for a gain. At 3 demos BC drops to 64.5%, and the weak tasks (drawer opening, cream cheese) are where better prediction should matter.
- **Pool from the same robot, other tasks.** This is the realistic version of action-free video: footage of the robot doing other things. It also avoids leaking the target tasks into the pool.
- **Equal exposure to the target data.** Without the half-and-half batch mix, adding a pool would also mean fewer gradient steps on the target demos. That would mix two effects together.
- **Choose the checkpoint on held-out loss, not on simulator success.** Choosing on simulator success would tune on the test set.
- **IDM trained with damaged futures.** An IDM trained only on perfect frames is brittle to blurry predictions. This damage recipe comes from an earlier IDM-robustness study on SO-101 arm data.
- **An offline diagnostic as well as closed-loop success.** One closed-loop run of the video policy takes about 4 hours on a shared A100, and success rate alone doesn't say *which* model failed. [`diag.py`](diag.py) takes about 5 minutes and splits the error between the video model and the IDM.

## Results

### 1. Closed-loop success on LIBERO-Goal

(Chart in the TL;DR.) Per task, from [`figures/per_task.md`](figures/per_task.md):

| Task | BC, 3 demos | SmolVLA, 3 demos | BC, 10 demos | SmolVLA, 10 demos |
|---|---|---|---|---|
| 0: open the middle drawer of the cabinet | 4/20 | 2/20 | 10/20 | 14/20 |
| 1: put the bowl on the stove | 16/20 | 19/20 | 20/20 | 20/20 |
| 2: put the wine bottle on top of the cabinet | 18/20 | 18/20 | 20/20 | 16/20 |
| 3: open the top drawer and put the bowl inside | 8/20 | 16/20 | 14/20 | 16/20 |
| 4: put the bowl on top of the cabinet | 13/20 | 16/20 | 18/20 | 19/20 |
| 5: push the plate to the front of the stove | 16/20 | 16/20 | 16/20 | 20/20 |
| 6: put the cream cheese in the bowl | 3/20 | 14/20 | 13/20 | 14/20 |
| 7: turn on the stove | 20/20 | 19/20 | 20/20 | 20/20 |
| 8: put the bowl on the plate | 13/20 | 13/20 | 20/20 | 18/20 |
| 9: put the wine bottle on the rack | 18/20 | 12/20 | 18/20 | 18/20 |
| **overall** | **64.5%** | **72.5%** | **84.5%** | **87.5%** |

SmolVLA's VLM pretraining buys about 8 points over BC at 3 demos (cream cheese: 14/20 vs 3/20), and the gap shrinks to 3 points at 10 demos.

**The video-action policy, all closed-loop runs** (200 episodes each; per task in [`figures/per_task.md`](figures/per_task.md)):

| Video model → IDM | 3 demos / task | 10 demos / task |
|---|---|---|
| no pool | 2.5% | 8.5% |
| 72 pool tasks | 4.0% | 4.5% |
| no pool, **with episode-start fix** (section 5) | — | **19.5%** |
| *BC, same demos* | *64.5%* | *84.5%* |

The video policy solves some episodes of "put the wine bottle on the rack" and "put the wine bottle on top of the cabinet", and almost nothing else. Offline it was only a little behind BC (section 2), so section 4 traces where the gap opens.

### 2. Where the video-action chain loses accuracy

[`diag.py`](diag.py) takes 151 moments from the held-out demos. At each moment it gives the IDM four kinds of "future" frames and measures how far the 16-step action chunk it predicts is from what the demonstrator did. The metric is L1 on normalised arm actions, lower is better.

![Diagnostic](figures/diag_d3_p72.png)

| Future frames given to the IDM (3 demos/task, video model with 72 pool tasks) | Action error ↓ | Gripper correct |
|---|---|---|
| **true** future frames (ceiling for any video model) | **0.381** | 96.5% |
| none: BC | 0.412 | 96.6% |
| **predicted** by the video model (the policy) | 0.431 | 96.2% |
| current frame repeated (no motion) | 0.500 | 94.5% |
| predicted, 24 sampling steps instead of 12 | 0.435 | — |
| predicted, IDM retrained on the video model's own predictions | 0.422 | 96.1% |

- The futures carry real action information: true futures beat BC.
- The predictions recover about 60% of the gap between "no motion" and "true future". PSNR against the true frames is 25 dB.
- More sampling steps do not help, so the limit is what the model learned from 3 demos per task, not the sampler.
- **IDM retrained on the video model's own predictions** ([`gen_preds.py`](gen_preds.py): 1,910 predicted moments from the 30 labelled demos, swapped in for the true futures half the time):
  - The policy's error falls from 0.431 to 0.422, still behind BC's 0.412.
  - The IDM learned to trust the futures less. Its error with true futures rose (0.381 → 0.403), and with no motion it fell (0.500 → 0.442).
  - So it moves toward BC rather than reading the predictions better.
  - Its simulator run ran out of GPU memory on a shared machine. It was not repeated, because section 4 showed that the failure is at the episode start, which this change does not address.

What the errors look like. Top row: true frames at +4, +8, +12, +16 steps. Bottom row: predicted. The predicted arm heads the right way but trails the real one and smears by +16.

![Predicted vs true futures](results/diag/d3_p72/grid_004.png)

### 3. Does action-free video help?

**The video model: yes.**

![Held-out loss](figures/video_val_loss.png)

Flow-matching loss on held-out target demos, with fixed noise:
- With **3 demos and no pool**, held-out loss turns upward after step 1,000. The model is memorising 30 episodes.
- With **72 pool tasks** it keeps improving and plateaus near 0.110.

**The actions: no.** The plot below gives the IDM's action error with predicted futures, against pool size. Dashed lines mark BC and the true-future ceiling.

![Pool size vs action error](figures/pool_d3.png)

| 3 demos / task | best held-out video loss | action error, predicted futures | PSNR | closed loop |
|---|---|---|---|---|
| no pool | 0.117 (step 1,000, then overfits) | 0.435 | 25.0 dB | 2.5% |
| 18 pool tasks | 0.111 | 0.438 | 25.4 dB | — |
| 36 pool tasks | 0.110 | 0.430 | 25.4 dB | — |
| 72 pool tasks | 0.110 | 0.431 | 25.1 dB | 4.0% |
| **10 demos / task** | | | | |
| no pool | 0.094 | 0.394 | 25.5 dB | 8.5% |
| 72 pool tasks | 0.096 | 0.404 | 25.3 dB | 4.5% |

- With 3 demos, the pool stops the video model overfitting and lowers its loss by 6%. The action error moves by less than 0.01 in either direction, which is within noise.
- With 10 demos the target data alone is enough to avoid overfitting. The pool slightly *raises* both the loss and the action error.
- A likely reason, not tested: flow-matching loss weights every pixel equally. The IDM cares about a small region: where the gripper and the object it's touching will be. Pool video of other scenes improves background and lighting statistics, which the loss rewards, more than the arm motion the IDM needs.
- The bigger reason is section 4. The policy fails at the episode start, where what matters is reading the instruction, and video of *other* tasks carries no information about *these* instructions.

### 4. Why the video policy fails in closed loop

**What the arm does.** "Turn on the stove", initial state 0. Left: BC. Middle: the video policy. Right: the video policy with the section 5 fix ([`rollout_gifs.py`](rollout_gifs.py)):

![Turn on the stove: BC succeeds, both video policies wander](figures/rollouts/task7_init0.gif)

Frames from 4 episodes of the same task, BC on top ([`probe.py`](probe.py)):

![BC vs video policy, turn on the stove](results/probe/d10_p0_task7/bc_vs_video.png)

*Top: BC reaches the stove knob on the left and finishes in about 80 steps. Middle and bottom: the video policy lunges to the middle of the table, twists the gripper, and wanders until the 300-step limit.*

| turn on the stove, 4 episodes | Success | Steps | Mean arm action size |
|---|---|---|---|
| BC | 4/4 | 76–80 | 0.173 |
| video model → IDM | 0/4 | 300 (timeout) | 0.077 |

So the arm is not just slow. It heads for the wrong place from the first moves.

**Does the video model listen to the instruction?** [`prompt_test.py`](prompt_test.py) predicts the same held-out moments twice, once with the true instruction and once with another task's, using the same noise:

| Moment in the demo (10-demo model) | Pixel change from swapping the instruction | Action error, true instruction | Action error, wrong instruction |
|---|---|---|---|
| t = 0, arm still | 0.8 | **0.574** | 0.640 |
| t = 8 | 2.4 | 0.348 | 0.521 |
| t = 16 | 2.0 | 0.294 | 0.333 |
| t = 48 | 2.6 | 0.442 | 0.463 |

- Once the arm is moving (t = 8), the model clearly uses the instruction: the wrong one raises the action error from 0.35 to 0.52.
- At the start (t = 0), it barely does. Swapping the instruction moves the prediction a third as much, and the action error is the worst of any moment.
- At the start of a LIBERO-Goal episode every task looks the same, so the instruction is the only cue. The model has learned only a weak, averaged first move, and the IDM turns it into a small move toward the middle of the table.
- After that the context frames show motion toward the wrong object. The model reads the task from the motion and follows its own mistake.
- The offline diagnostic in section 2 sampled only t ≥ 16, after the demonstrator had already committed to the goal. That is why it understated the gap.
- The 3-demo model (72 pool tasks) listens even less. Swapping the instruction barely changes its action error at any moment (t = 8: 0.414 vs 0.448).

**Test of the diagnosis: give the video policy a correct start.** BC drives the first 16 steps, then the video policy takes over for the rest of the episode. Same 50 episodes (initial states 0–4 of every task), 10 demos per task:

![Same 50 episodes](figures/hybrid.png)

| Policy | Success |
|---|---|
| video model → IDM throughout | 8% (4/50) |
| **BC for 16 steps, then video model → IDM** | **48%** (24/50) |
| BC throughout | 78% (39/50) |
| SmolVLA throughout | 86% (43/50) |

Sixteen steps are a small part of each episode: BC alone finishes even the shortest task in about 80. So the video policy does most of the work in the hybrid. The start explains most of the failure. Even after a good start, the video policy is 30 points behind BC on these episodes.

### 5. A training-side fix for the episode start

The video model is retrained (10 demos, no pool, same steps and learning rate) with two changes ([`train_video.py`](train_video.py) `--start_frac 0.25 --text_drop 0.1`):
- **Episode-start oversampling.** A quarter of each batch is clips whose context reaches back to t = 0, so the still, ambiguous start is no longer rare in training.
- **Text dropout and guidance.** 10% of the time the instruction is replaced with the empty prompt. At sampling time, classifier-free guidance pushes predictions away from the unconditioned ones and amplifies the instruction ([`ltx.py`](ltx.py) `sample(cfg=...)`).

The guidance scale (1, 2 or 4) is picked by the lowest action error on **held-out demos**, not on the simulator. Scale 4 wins.

![Instruction test before and after the fix](figures/instruction_test.png)

| 10 demos / task | t = 0 (still): true / wrong instruction | t = 8: true / wrong | Closed loop |
|---|---|---|---|
| original video model | 0.574 / 0.640 | 0.348 / 0.521 | 8.5% |
| with fix, guidance 1 | 0.435 / 0.661 | 0.320 / 0.542 | — |
| **with fix, guidance 4** | **0.398 / 0.672** | **0.292 / 0.670** | **19.5%** |

- The fix does what it was meant to do. At the still start the instruction now matters: a wrong one raises action error from 0.40 to 0.67, where before it went only from 0.57 to 0.64. The error with the right instruction falls from 0.57 to 0.40.
- Closed-loop success more than doubles, 8.5% → 19.5%. The gains are in "wine bottle on top of the cabinet" (2 → 13 of 20) and "push the plate to the front of the stove" (2 → 9).
- It is still far below BC (84.5%) and below the BC-start hybrid (48% on the same 50 episodes). The drawer, cream-cheese and stove-knob tasks stay at 0–1 of 20. Those need a precise first approach to a small target, and a blurry 512 px prediction from 10 demos does not give the IDM enough to go on.
- Not finished: the same fix with 72 pool tasks, the cleaner test of whether action-free video helps once the start problem is addressed. The H100 running it was shut down by the provider before it completed.

### Run log

| Date (UTC) | Finding |
|---|---|
| 12 Dec | Checks pass: the dataset images match the simulator after a 180° flip; replaying the dataset actions open-loop succeeds in 7/10 tasks; the VAE reconstructs 512 px frames at 34 dB, and the context latents are causal (unchanged by future frames). |
| 12 Dec | BC: 84.5% (10 demos), 64.5% (3 demos). The main regime moves to 3 demos. |
| 13 Dec | Video model with 3 demos and 72 pool tasks finished; the diagnostic shows the video model is the bottleneck (above). |
| 13 Dec | SmolVLA, 10 demos: 87.5%. |
| 13 Dec | SmolVLA, 3 demos: 72.5%. |
| 13 Dec | Video policy in closed loop: 4.0% (3 demos, 72 pool tasks); 10 demos, no pool, about 7% partway. |
| 13 Dec | Probe and instruction test: the failure starts at the first move, where the model ignores the instruction (section 4). |
| 13 Dec | BC for the first 16 steps, then the video policy: 48% vs about 6% for the video policy alone (10 demos, 50 episodes). |
| 13 Dec | IDM retrained on predicted futures: policy error 0.431 → 0.422, still behind BC (0.412). |
| 13 Dec | Video model, 3 demos, no pool: overfits after 1k steps. Its action error with predicted futures is 0.435, vs 0.431 with 72 pool tasks. |
| 13 Dec | Pool sweep done (0 / 18 / 36 / 72 tasks at 3 demos; 0 / 72 at 10): action error flat; closed loop 2.5 / 4.0% (3 demos) and 8.5 / 4.5% (10 demos). |
| 13 Dec | Episode-start fix (start oversampling + text dropout + guidance 4): 8.5% → 19.5%. |

### Not finished

| Run | Where | Status |
|---|---|---|
| Episode-start fix with 72 pool tasks, 10 demos ([`fix_chain.sh`](fix_chain.sh) `72`) | H100 | lost: the provider shut the machine down before it finished |

## Reproduce

Tested on one A100 80GB and one H100 80GB (Brev / Hyperstack), CUDA 12.8 driver.

```bash
uv venv -p 3.12 && cp env.example.sh env.sh && source env.sh
uv pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt

# data: per-episode npz files (front 256 px, wrist 128 px, state, actions)
python prep_data.py goal          # LIBERO-Goal, 428 demos
python prep_data.py pool          # LIBERO-90, action-free pool
python check_orientation.py && python check_vae.py && python test_sim.py

# latents and prompts for the video model
python cache_latents.py text
python cache_latents.py goal      # 13,156 clips (stride 4)
python cache_latents.py pool      # 41,245 clips (30 eps/task, stride 8)

# IDM and BC
python idm.py train --kind idm --demos 3 --steps 20000 --out $VIDACT_RUNS/idm_d3_s0
python idm.py train --kind bc  --demos 3 --steps 20000 --out $VIDACT_RUNS/bc_d3_s0

# video models (one per condition)
python train_video.py --demos 3 --pool 0
python train_video.py --demos 3 --pool 72

# offline diagnostic (~5 min) and closed loop (200 episodes)
python diag.py --video $VIDACT_RUNS/video_d3_p72 --idm $VIDACT_RUNS/idm_d3_s0/best.pt \
               --bc $VIDACT_RUNS/bc_d3_s0/best.pt --out $VIDACT_RUNS/diag/d3_p72
python eval.py bc    --idm $VIDACT_RUNS/bc_d3_s0/best.pt --out $VIDACT_RUNS/eval/bc_d3
python eval.py video --idm $VIDACT_RUNS/idm_d3_s0/best.pt --video $VIDACT_RUNS/video_d3_p72 \
                     --out $VIDACT_RUNS/eval/va_d3_p72
python eval.py smolvla --idm $VIDACT_RUNS/smolvla_d10/checkpoints/last/pretrained_model \
                       --out $VIDACT_RUNS/eval/smolvla_d10

# section 4: what goes wrong in closed loop
python probe.py --video $VIDACT_RUNS/video_d10_p0 --idm $VIDACT_RUNS/idm_d10_s0/best.pt \
                --bc $VIDACT_RUNS/bc_d10_s0/best.pt --task 7 --out $VIDACT_RUNS/probe/d10_p0_t7
python prompt_test.py --video $VIDACT_RUNS/video_d10_p0 --idm $VIDACT_RUNS/idm_d10_s0/best.pt \
                      --demos 10 --out $VIDACT_RUNS/prompt/d10_p0
python eval.py hybrid --video $VIDACT_RUNS/video_d10_p0 --idm $VIDACT_RUNS/idm_d10_s0/best.pt \
                      --bc $VIDACT_RUNS/bc_d10_s0/best.pt --inits 5 --out $VIDACT_RUNS/eval/hybrid_d10_p0_i5

# section 5: the episode-start fix (train, pick guidance on held-out demos, closed loop)
./fix_chain.sh 0      # pool size as the argument
python rollout_gifs.py --task 5 --init 0 --out figures/rollout_main.gif \
    --policy "BC=bc:$VIDACT_RUNS/bc_d10_s0/best.pt" \
    --policy "video model -> IDM=video:$VIDACT_RUNS/video_d10_p0:$VIDACT_RUNS/idm_d10_s0/best.pt:1" \
    --policy "with start fix=video:$VIDACT_RUNS/video_d10_p0_fix:$VIDACT_RUNS/idm_d10_s0/best.pt:4"

# figures and tables from results/
./sync_results.sh && uv run --with matplotlib --with numpy python make_figures.py
```

## Compute

| Job | Hardware | Time |
|---|---|---|
| Cache VAE latents, LIBERO-Goal (13k clips) | A100 | ~50 min |
| Cache VAE latents, pool (41k clips) | H100 | ~65 min |
| Video LoRA, 6,000 steps | H100 / shared A100 | 2.6 h / ~8.5 h |
| IDM or BC, 20k steps | shared A100 | ~1–1.5 h |
| SmolVLA, 20k steps | shared A100 | ~4 h |
| Closed loop, BC or SmolVLA, 200 episodes | A100 | 8–13 min |
| Closed loop, video policy, 200 episodes | A100 / H100, shared | ~2 h (12-step sampling every 8 control steps; guidance doubles it) |
| Offline diagnostic | A100 | ~5 min |

Whole study: roughly $130–150 of rented GPU time (estimate; A100 at $1.68/h, H100 at $3.24/h, two machines for about 30 h).

## Limitations

- **One seed per condition**, and 20 initial states per task. The video policy's sampling noise also makes single rollouts vary: the GIF episode can differ from the same episode in the scored run. A difference of a few points between closed-loop success rates is within noise. The per-task table and the offline diagnostic, which uses 151 matched moments, are there to show where a difference comes from.
- **Simulation only.** LIBERO renders cleanly, and the action-free pool shares the robot and the renderer. Real cross-embodiment or human video is a harder transfer.
- **Small video budget.** 6,000 LoRA steps at batch 16 is much less than a production video-action model gets. The question here is the *direction* of the effect at a fixed budget, not the best absolute number.
- **The IDM sees only the front camera's future**, because the video model predicts only that view.
- **The offline diagnostic sampled only t ≥ 16.** That is the main lesson of section 4: an offline proxy built from mid-demo moments missed the failure that decides closed-loop success.

## Files

| File | Purpose |
|---|---|
| [`common.py`](common.py) | paths and constants (context 9, horizon 16, futures at +4/8/12/16) |
| [`prep_data.py`](prep_data.py) | download the LeRobot datasets and write per-episode `.npz` |
| [`cache_latents.py`](cache_latents.py) | encode 25-frame clips with the LTX VAE; T5 prompt embeddings |
| [`ltx.py`](ltx.py) | LTX-Video pieces: VAE encode/decode, context-conditioned flow-matching loss, Euler sampler |
| [`train_video.py`](train_video.py) | LoRA fine-tuning with an optional action-free pool |
| [`idm.py`](idm.py) | IDM and BC: data, damage augmentation, network, training (`--preds`) |
| [`policy.py`](policy.py) | video→IDM policy, BC policy, SmolVLA wrapper |
| [`sim.py`](sim.py), [`eval.py`](eval.py) | parallel LIBERO rollouts on fixed initial states |
| [`diag.py`](diag.py) | offline diagnostic (true / predicted / still futures vs BC) |
| [`gen_preds.py`](gen_preds.py) | video-model predictions on the labelled demos, for IDM training |
| [`probe.py`](probe.py) | record a few closed-loop episodes of BC and the video policy; action sizes |
| [`prompt_test.py`](prompt_test.py) | instruction-swap test: does the prediction depend on the instruction? |
| [`fix_chain.sh`](fix_chain.sh) | episode-start fix: train, choose guidance on held-out demos, closed loop |
| [`rollout_gifs.py`](rollout_gifs.py) | side-by-side rollout GIFs |
| [`make_figures.py`](make_figures.py) | figures and the per-task table from `results/` |
| [`sync_results.sh`](sync_results.sh) | pull small result files from the GPU machines |
| `check_*.py`, [`test_sim.py`](test_sim.py) | the sanity checks listed in the run log |
| `stage*.sh` | the job queues used on the two GPU machines |
