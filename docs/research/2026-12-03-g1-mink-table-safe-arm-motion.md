# G1 table-safe arm motion with mink: results and runbook

Branch `feat/g1-mink-arm-motion`. Spec: `docs/superpowers/specs/2026-12-03-g1-mink-table-safe-arm-motion-design.md`.
Plan: `docs/superpowers/plans/2026-12-03-g1-mink-table-safe-arm-motion.md`. Contract discussion:
caisarl76/GR00T-WholeBodyControl#23.

## Goal

The G1 must move its arms slowly and without touching the table at three moments: from the stance up to the VLA
init pose at the start ("startup"), back to the init pose between trials ("return"), and down to the stance at the
end ("descent"). A workstation service plans each move with mink (IK with collision limits), checks it in a
closed-loop MuJoCo sim of SONIC (the "gate"), and sends SONIC tokens. The streamer plays only plans that passed.

## State (2026-12-11)

- Offline whole sessions (SONIC decoder in closed loop, real streamer backend): see "Offline session results".
- NVIDIA deploy in MuJoCo (Task 8): the startup plans, passes the gate and plays at 25 cm; no session completes,
  because the robot turns in place while it holds a token (open). See "Deploy-sim results".
- Real-robot exit policy (what the deploy does when the stream stops): **open**. It is decided from the send-cut table.
  No robot run before that decision. Plan mode is sim-only: `--plan-server` needs `--gate-dir`.

## How it moves

- **Return:** a mink path (posture task to the goal, optional hand via-points), re-timed to 1 rad/s and 4 rad/s²,
  verified densely (table rule per geom, self-collision per pair), then gated in closed loop.
- **Startup and descent: the lift path** (user, 12-10). The hands go out 5 cm, rise straight up beside the torso
  (spread 5 cm sideways when stuck, at most 3 times), close to a fist once the closing sweep is clear, move over the
  goal palms 8 cm above them, and go straight down. The descent is the same path built from its goal and reversed.
  The arms hold while the hands change. The path takes about 27 s.
- **Hands:** a hand path never moves with an arm path. Startup starts with the hands as measured at the take-over
  (the deploy holds them closed; user 12-11, option C: opening them first at the deploy stance put the thumbs
  1.5–1.7 cm into the hip model) and ends with the fist, then the init hands; the descent
  starts with the fist and ends with open hands.
- **Gate:** the planned tokens run through SONIC's decoder in MuJoCo from the measured state. If the reached arm
  comes too close, the planner corrects the arm offset (2 passes), then retries at half speed (2 passes), then
  refuses. Backstop 37 s, client timeout 40 s.

## Limits (current values)

| Setting | Value |
|---|---|
| table margin (plan) | 8 cm; target gap ≥ 20 cm (full offline pass only at 25 and 30 cm, see below) |
| hand paths | a finger may drop 1 cm under min(running max, margin), and is always allowed at ≥ 5 cm (user 12-11; was 7 cm) |
| speed / acceleration | 1 rad/s / 4 rad/s² |
| state age | 0.2 s |
| tilt | 5° (user 12-11; was 3°) |
| waist from nominal | 0.2 rad (user 12-11; was 0.1) |
| legs from nominal | 0.6 rad sanity bound (user 12-11; was 0.5) |
| feet planted vs take-over | inter-ankle translation 4 cm, relative yaw 8° |
| yaw since take-over | 15° |
| init pose | palms ≥ 0.95 m for an 80 cm top (checked with the init hands and with the fist) |
| plan wall time | 6 s |

The tilt, waist and leg limits were raised because NVIDIA's deploy stands in planner mode with the waist pitched
0.14–0.155 rad, tilt up to 3.6° and one leg up to 0.53 rad from nominal (Task 8 first run, 12-10). The user chose
to raise the nominal bounds (option B), not to compare with the take-over stance.

## Offline session results

Harness: `sonic_table_startup.py session` (SONIC decoder + MuJoCo in lockstep, the real `SonicBackend`, the real
gated service in a thread). 3 scripted trials per gap; each trial ends 4–8 cm above the table (test input, not judged).

Run run1211b (12-11, HEAD 81db1789b, the 12-11 limits). This run is older than the per-path self floor (0e42e546a),
the take-over hand wait (37791863d) and the startup with held hands (3dd333e05); it is not a check of those.

| gap | session | table contact | reached min (cm) | feet moved (cm) | tilt max (°) | reached arm speed (rad/s) | failing criterion |
|---|---|---|---|---|---|---|---|
| 20 cm | 3 trials, 3 returns, descent | 0 | 3.81 | 1.47 | 3.68 | 1.42 | hold_end 0.121 rad > 0.1 after return 2 (same as before; not a table or body risk) |
| 25 cm | 3 trials, 3 returns, descent | 0 | 4.57 | 1.67 | 2.78 | 1.35 | none (pass) |
| 30 cm | 3 trials, 3 returns, descent | 0 | 6.13 | 1.70 | 3.17 | 1.32 | none (pass) |
| 15 cm | aborted | 0 | 1.59 | 2.26 | 3.38 | 1.09 | gate refused (reached hand 0.16 cm in the gate sim), then yaw 18° > 15° |

Target range: 20 cm or more. Gaps that passed every criterion in this run: 25 and 30 cm. 20 cm completes the whole
session but fails one criterion (hold_end), so it is not a full pass. Videos of run1210c (same path, old limits): `run1210c/video/session_gap{20,30}.mp4`
under `/mnt/data/jihun/reboot-backup-20261209/lerobot-1d/` (workstation).

The first 12-11 try (run1211) found a bug in the 5 cm change: written as a 3 cm tolerance it made the rule stricter
for a finger whose running maximum was between 5 and 7 cm. The fix keeps the 1 cm rule and adds the 5 cm floor as an
absolute floor (`Limits.hand_floor`), so the rule only gets looser.

Earlier run (run1210c, 12-10, before the 12-11 limits): 20/25/30 cm completed with no table contact (reached minimum
3.8 / 4.6 / 5.7 cm, feet 1.4–1.6 cm). 15 cm stopped when opening the hands at the init pose (thumb 6.32 cm under the
old 7 cm floor), then the yaw passed 15°.

Switch holds: the ~6 s holds inside the lift path (arms held while the hands close or open) are reported, not judged
against the 0.1 rad hold limit; SONIC lags 0.14–0.29 rad there with the arms raised. They have no goal pose; the gate
still judges their table and self clearance.

## Deploy-sim results (Task 8)

NVIDIA's official deploy (`g1_deploy_onnx_ref`, SONIC v1.1) in MuJoCo on h100_174 (containers `jihun-mink-sim-174-gpu4`
and `jihun-mink-plan-174`, GPU 4), the real streamer and the gated plan service, scripted trials, no objects. Data:
`task8/<run>/` on h100_174 (`~/jihun/sonic-initpose-sim/`) and the workstation copy
(`/mnt/data/jihun/reboot-backup-20261209/lerobot-1d/task8/`). **No deploy-sim session has completed yet.**

What the deploy sim showed (all at 25 cm unless named):

| run | code | how far it got | stopped by |
|---|---|---|---|
| s2_gap20/25/30/15 (12-10) | 12-11 limits | first plan | start self-collision: NVIDIA's stance puts the closed hands on the hip_roll links |
| c_gap25 | per-path floors, take-over hand wait, startup with held hands (C) | first plan | gate dip (left middle_0–hip 0.78 < 1.00 cm), then a touching index–hip pair under the 1 mm floor |
| c2_gap25 | + hand–hip start contact (start − 1 mm, ≥ −0.5 cm) | **startup gated and played** (closest table 11.9 cm, tilt ≤ 3.4°, 8 contacts) | feet relative yaw 10° > 8° after a 9 s hold at the init pose |
| c3_gap25 | tokens with take-over legs and measured waist | first plan | gate: left fingers 3–4 mm under their hip floors (the waist stays leaned) |
| c4_gap25 | option 1: nominal path, then a 1 s switch to that hold token | first plan | gate: one foot corner lifts after the switch (7 contacts) |
| c5_gap25 | deploy's own token captured at the init pose, held after the startup | startup played | one foot pivoted: feet relative yaw 34° (8 contacts) |

Findings:
- **NVIDIA's planner stance** has the waist pitched 0.14–0.155 rad, a leg up to 0.53 rad off nominal, and the closed
  hands resting on the hip_roll links (−0.01 to −0.02 cm for the whole run). Opening the hands there puts the thumbs
  1.5–1.7 cm into the hip model, so the startup now lifts with the hands as held (option C) and closes them up high.
- **The robot turns in place while it holds a token.** A held token is a body-relative command, so a token that encodes
  a turn keeps turning (Tips bridge-sim result, 12-11). Pelvis yaw rates with 8 foot contacts (no steps):

  | held token | deploy sim | gate sim, 30 s |
  |---|---|---|
  | NVIDIA's own planner token (PLANNER, or held in POSE) | +0.22 to +0.28°/s | +0.08°/s |
  | our init-pose token (nominal legs and waist) | −0.65°/s | −0.39 to −0.49°/s |
  | our init-pose token, take-over legs + measured waist | — | −0.055 to −0.17°/s (but the startup fails the gate, c3) |
  | deploy's own token captured at the init pose (Tips method) | −0.06°/s in its capture run; foot pivot 34° in c5 | — |

  A captured token carries the legs of its capture stance, so it only fits that stance. The 8° feet check catches the
  turn; at −0.65°/s it stops a session after ~12 s of holding at the init pose. **Open.**
- Send cuts (12-10, gap 20, before the lift-path fixes): after `holding:kill` or `holding:drop` the deploy holds the last
  token in POSE mode for 10 s, arms move ≤ 0.03 rad; in the drop run the feet slid 2.8 cm. `exit` was not measured.
- After any refusal the cleanup tries to open the hands at the stance, which is refused for the same thumb–hip reason
  (it should keep the hands as taken over, like option C). **Open.**

## Runbook (sim only)

Workstation plan service (port 5591):

```bash
cd examples/g1_dex3_training
GEAR_ROOT=$HOME/work/GR00T-WholeBodyControl env -u PYTHONPATH uv run --no-project --python 3.12 \
  --with mink==1.4.0 --with mujoco==4.1.0 --with daqp==0.11.2 --with onnxruntime --with pyarrow --with pyyaml \
  --with pyzmq --with msgpack python -u arm_motion_service.py --port 5591
```

Init pose (palms ≥ 0.95 m): `make_init_pose.py` (it refuses a pose whose init hands or fist are too close).

Streamer flags in plan mode (with the usual `--backend sonic` flags):
`--plan-server tcp://WS:5591 --init-pose INIT.npz --table NEAR_X,TOP_Z[,Y,WIDTH,DEPTH] --gate-dir DIR`.
`--table` is in metres in the take-over frame, measured with the robot standing at the POSE switch.

Rules for the operator:
- Measure the table at take-over. If the robot steps or turns (feet moved > 4 cm or yaw > 15°), the streamer says
  "re-measure the table and restart": restart the session.
- A refused plan holds the robot and waits: Enter = retry, Ctrl-C = stop. A Ctrl-C in the cleanup stops sending
  (forced exit); what the deploy does next is the open exit-policy question.

Sim deploy check: `.superpowers/` runbook in the Task 8 report; scripts `sonic_official_sim_host.py` (`NO_OBJECTS=1
TRIALS=n`) and `scripted_policy_server.py serve|stream|analyze`.

## Open

- Real-robot exit policy and recovery from lasting refusals (from the send-cut table).
- Ctrl-C during a played arm path holds a mid-path token.
- In-place turn while holding a token (deploy sim −0.65°/s at the init pose; see "Deploy-sim results"). Not yet
  checked on the real robot. Options left: capture the deploy's token at runtime (two PLANNER/POSE switches per hold),
  or a token whose lower body matches the stance without leaning the waist.
- Cleanup after a refusal opens the hands at the stance (refused: thumbs into the hips).
- 20 and 15 cm: the init pose is 7.97 / 7.73 cm from the table at NVIDIA's stance (waist +0.15 rad), under 8 cm.
- 5th self pair (right thumb_1–hip_roll) near its floor at the 25 cm descent goal.
- Path time: startup and descent take about 27 s.
