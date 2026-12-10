# Status — updated 2026-12-09

## Done and verified

- **Research notes** on PyRUA-Lean and the benchmark, with file:line references:
  [docs/research/](research/) (agent loop, kinematics and motion, perception,
  RoboDojo/XPolicyLab interface).
- **All parts of our system are written** (see [architecture.md](architecture.md)):
  agent loop, sandbox, prompt, LLM client, `robo` API, kinematics, perception
  (camera model, 3D location, SAM3 wrapper), bridge, XPolicyLab adapter.
- **63 offline tests pass**, including FK against 8 simulator-logged poses, our IK giving the same answers as PyRUA-Lean's code (run side by side), the
  wrist camera against simulator values, and 3D location on synthetic boxes.
- **End-to-end smoke test passed** with the real GPT-6 Astra and a fake simulator
  (`scripts/smoke_fake_episode.py`).
- **IK aligned with PyRUA-Lean's** (2026-11-25): two slips from the rewrite fixed
  (seed clipping, fingertip table margin); identical on 200 random targets.
- **RoboDojo install finished** (2026-11-25): conda env `RoboDojo` with Isaac Sim 5.1,
  Isaac Lab and cuRobo. pip printed a version-conflict warning (typing-extensions)
  during the torch step; not checked yet. Doctor and demo not run yet.
- **Docs:** [walkthrough.md](walkthrough.md) explains everything from scratch;
  Apple's AMP1 paper is summarised in
  [research/amp1-agentic-manipulation-policies.md](research/amp1-agentic-manipulation-policies.md).

## Not verified yet

- Our own agent has not run in the real simulator yet (only XPolicyLab's demo policy and
  the GPT_6_Astra_Direct_EEF baseline have, on the A10 VM; see below).
- Our RoboDojo clone is today's `main` (`c3af1ac`); PyRUA-Lean's submission ran on
  `cb2a37d` (2026-10-08). Differences not checked.
- SAM3 has never run (the checkpoint is gated, see below).
- Perception on real SAM3 masks (synthetic tests use perfect masks).

## Needs Lucas

1. **SAM3 checkpoint (gated).** Accept the licence at
   https://huggingface.co/facebook/sam3, then `hf auth login` on this machine.
   After that: `hf download facebook/sam3 sam3.pt --local-dir adapters/xpolicylab/RobotUseAgent/checkpoints`.
2. **GPU decision.** This workstation has an RTX 4000 Ada with **12 GB**. RoboDojo
   asks for ≥ 16 GB and GPUs with RT cores; SAM3 needs 8-10 GB on top. Both won't
   fit together here. Options:
   - Isaac Sim here, SAM3 on CPU (slow per call, but the model thinks for minutes
     anyway; untested),
   - Isaac Sim here, SAM3 on the H100 behind HTTP (H100s have no RT cores, so
     Isaac Sim can't render there, but SAM3 is fine),
   - everything on a cloud VM with a full RTX GPU (see the 2026-12-09 sections below:
     an A10 VM now runs RoboDojo).
3. **Budget.** PyRUA-Lean reports ~25 LLM calls, ~13 min and ~USD 2.4 per episode.
   One task at native size is 50 episodes (~USD 120); the full benchmark is 2,100
   episodes per seed (~USD 5,000). Plan: 1 episode first, then a handful of tasks.

## Next steps, in order

1. ~~Assets, doctor, `demo_policy` on one task~~: done on the A10 VM (2026-12-09).
2. On the A10 VM: create our policy env (`conda create -n rua python=3.11`, torch 2.7.0 cu128, then
   `adapters/xpolicylab/RobotUseAgent/install.sh`), link the adapter
   (`scripts/link-adapter.sh`), run the wiring check (`EVAL_ENV_TYPE=debug`).
3. **Validate against the simulator before spending on the LLM:** run the fixed
   program `scripts/programs/probe_motion.py` (no model calls: set `RUA_PROGRAM` to
   its path). It moves each arm, compares our forward kinematics with the pose the
   simulator reports, and opens/closes the grippers. Then a similar probe for
   `locate` on a task's objects.
4. One real episode of an easy task (e.g. `stack_blocks`) with our agent.
5. Track A: the same task with PyRUA-Lean's own adapter, to compare.

## 2026-12-09: RoboDojo needs its own machine (laptop driver 595 crashes Isaac Sim 5.1)

- Laptop: Isaac Sim 5.1 segfaults at renderer start with driver 595 (RoboDojo issues #23/#24:
  stay on R580, no Isaac Sim 6 port planned). Downgrading the laptop driver was rejected
  (other projects use it). `scripts/robodojo-window.sh` is ready for a machine that works.
- The RTX PRO 6000 VM (Azure `NC36ds_xl_RTXPRO6000BSE_v6`): set up on `/data` (persistent): Microsoft GRID driver
  580.178.04 (was 595.58.03; installers in `/data/drivers`), conda in `/data/miniconda3`,
  RoboDojo a2bf7a7 + assets (41 GB) in `/data/robodojo`, env `demo-policy`. Doctor 15/3/0.
  Auto-shutdown set to 05:00 UTC. Left deallocated.
- **Blocker:** that VM size has a quarter of the GPU (MIG-backed vGPU `DC-1-24Q`, 24 GB).
  Isaac Sim's renderer skips it: "Skipping NVIDIA GPU due CUDA being in bad state", then
  "Failed to create any GPU devices". Likely cause (not verified): CUDA's `cuDeviceGetUuid`
  gives the parent GPU UUID while Vulkan gives the MIG instance UUID, so they don't match.
  Vulkan itself works (`vulkaninfo`, ray tracing extensions present); torch CUDA works.
- Options: a full-GPU size (e.g. NC128ds_xl_RTXPRO6000BSE_v6, USD 6.38/h, or 1.43/h spot;
  not verified that the full-GPU vGPU avoids the problem), or a T4/other full-GPU VM.

## 2026-12-09 (later): RoboDojo runs on an A10 VM, watched live; GPT baseline stacks the bowls

**Machine.** An Azure `NV36ads_A10_v5` spot VM (full A10 vGPU `A10-24Q`, ~USD 0.72/h spot;
normal-priority A10 quota is 0). Name, IP and access are in the private `azure-compute` skill,
not here. Ubuntu 22.04 needed `libegl1` before the NVIDIA Vulkan driver showed up (otherwise
Vulkan only lists llvmpipe). Left deallocated; auto-shutdown at 05:00 UTC.

**RoboDojo setup steps that were not obvious:**
- `scripts/install.sh --install` needs conda on PATH (source `~/miniconda3/etc/profile.d/conda.sh`
  in non-interactive shells), then `scripts/init_assets.sh`.
- `python utils/update_embodiment_config_path.py` must run once: it writes
  `Assets/Robots/*/curobo.yml` (without it the planner fails to load).
- `robodojo.sh eval` defaults to `--action-type ee`; `demo_policy` needs `--action-type joint`.

**Watching live** (Isaac Sim WebRTC Streaming Client on the Mac):
- `scripts/robodojo-live.sh` launches one task with `LIVESTREAM=1` (ports TCP 49100, UDP 47998,
  opened in the VM's firewall for one home IP only). Every new run needs the client closed and
  reopened.
- `tools/live_view/live_view.py` (loaded with Kit's `--exec`): head camera as the view, panels
  hidden, and an info box with task, episode, step, time, results, the model's raw `move_eef`
  command and its note. The viewport's top toolbar still shows: disabling its extension crashed
  Isaac Sim, so it was reverted.
- `tools/live_view/gpt_agent_hooks.py`: GPT_6_Astra_Direct_EEF calls the model from the
  simulator's own loop, so the stream froze and the client dropped while it thought. The hook
  runs the call in a thread and redraws (physics paused) meanwhile; also logs the provider's
  full error message. Verified: the stream stayed up for a whole episode.
- `tools/scene_snapshot/` (a demo_policy copy that saves the first camera frames) made the task
  contact sheets; `tools/scene_dump/dump_scene.py` dumps the head camera pose and lens.

**GPT_6_Astra_Direct_EEF on `stack_bowls` (1 episode each)**, run with `scripts/run-gpt-baseline.sh`:
- The first two attempts stopped at ~LLM call 18-22 with HTTP 400: Azure allows at most
  **50 images per request** and the agent keeps every image by default (3 per turn). Fix:
  `L4_INSPECT_KEEP_ALL_IMAGES=0 L4_INSPECT_IMAGE_HORIZON=15`.
- With that, **2 of 2 episodes succeeded** (official success): 28-29 LLM calls, 24-26 moves,
  ~344 of 800 env steps, ~3 min waiting for the model, ~580k input tokens (mostly cached).
- `notebooks/episode-walkthrough.ipynb` takes one of those episodes apart step by step: what
  the model receives, its raw tool call, grasp point → flange → CuRobo → joint steps, and the
  missed grasp it noticed and corrected. Its data (the trace) is in `logs/` (not in git).

**What lives only on the VM** (disk kept while deallocated): the RoboDojo clone and assets, the
`~/.rua-llm.env` key file, copies of `scripts/` and `tools/` (synced one way from this repo with
rsync; nothing was edited there), and run outputs: traces in `~/l4-traces` (one copied to
`logs/robodojo-vm/traces/`), eval videos in `~/robodojo/eval_result`, logs in `~/logs`.
