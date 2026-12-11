# G1 table-safe arm motion with mink (design, 2026-12-03, rev 4)

Rev 2 applies the 12-03 review: full robot state in the plan request, no completeness claim for local IK,
an execution contract while waiting for a plan, token boundaries checked as part of the whole session, the
hand-open order the user chose, and 2 rad/s limited to an offline candidate.

Rev 3 applies the second 12-03 review:
- hands and arms never move together, and every hand motion is a verified path too;
- on arrival, the state is re-checked for age (local clock), validity and change, including the body;
- the table frame is fixed at take-over;
- a sender-ownership rule, and a plan-mode cleanup that never falls back to an unverified blend;
- the offline check drives the real streamer backend, with numeric pass criteria;
- three start-clearance cases.

## Intent

At a table, the robot must move its arms between the planner stance (arms down) and the policy's initial pose
slowly and without touching the table: at the session start, between trials, and at the session end. Today
LeRobot has two partial answers, each tied to one situation:

- `sonic_table_startup.py plan`: a hand-written layered grid search over arm waypoints. It has one fixed start
  (the measured planner stance) and one fixed goal (median first frame of the Unitree joint28 episodes). It is
  precomputed offline into a `.npz` (`--startup-tokens`).
- `make_ready_pose.py` + `--ready-pose`: a recorded raise path, a re-encoded reverse, and a 1 s blend from
  wherever a trial ended back to the ready pose. None of these is collision-checked.

The goal is one planner, built on **mink** (differential IK on MuJoCo, Apache 2.0, collision avoidance
between geom pairs). Within a stated range of robot states and table poses, it finds a path, verifies it, and
plays it. If it cannot find a verified path, it refuses clearly and the robot keeps holding. It does not
promise a path from every pose. This session ports LeRobot. GR00T-WholeBodyControl follows through
caisarl76/GR00T-WholeBodyControl#23.

## Session flow (user, 2026-12-03)

1. The robot hangs from the crane (sim: elastic band). The SONIC deploy prints `Init Done`.
2. `k` (LeRobot: Enter at the `deploy_ready` gate): control on, PLANNER mode, standing stance.
3. The robot is lowered and released. In the sim, the table appears only now, 10–20 cm in front of the
   torso. If it is there from the start, the hanging robot can collide with it.
4. `i` (LeRobot: Enter at the next gate): switch to POSE mode on the planner's own token (no jump, as with
   GR00T-WBC `--initial-pose planner`). This fixes the table frame (see "Plan request"). Before the switch the
   streamer holds the planner token until the measured hands change < 0.01 rad over 0.5 s (at most 3 s, user 12-11);
   the settled hands become the held hand command. Not settled after 3 s: the streamer refuses before the switch
   and the robot stays in PLANNER mode (review 12-11). Then:
   1. (none: user 12-11, option C) the hands stay as measured at the take-over. At the deploy stance the deploy
      holds them closed, and opening them there puts the thumbs 1.5–1.7 cm into the hip model;
   2. the planned arm path (the lift path) to the initial pose: the arms spread at the sides behind the table's
      near edge, the hands rise above the top and change to the fist there, then they go into the initial pose;
   3. if the initial pose's hands are not open, a hand path to them, arms held.
5. `p` (LeRobot: Enter): the trial runs.
6. Trial end, in this order:
   1. The operator presses Enter. The arms hold. The operator clears the space or takes the object.
   2. The hands open while the arms hold (a verified hand path).
   3. The streamer confirms the hands are open.
   4. An arm path is planned from the latest measured state back to the initial pose. The hands stay open.
   5. The path plays. If the initial pose's hands are not open, a hand path to them follows. Then the next
      trial.
7. Session end: hands open (hand path), then an arm path from the initial pose down to the stance (spread at
   the sides, down past the near edge). Then a blend to the planner token and PLANNER mode.

**Hands and arms never move together.** Every motion is one of two kinds: an arm path with the hands
fixed, or a hand path with the arms held on the same token. Both kinds are planned and verified by the
service, with the arms and the hands of every sample in the check.

## Goals

1. **Planner module**, `examples/g1_dex3_training/arm_motion_planner.py` (mink). The full contract is under
   "Plan request" and "Planning and verification". In short:
   - Input: a time-stamped robot state and a table pose in a named frame.
   - Output: either a verified 30 Hz arm and hand path with its tokens, or a refusal with a reason.
2. **Plan service** on the workstation (ZMQ REQ/REP, like `sonic_policy_server.py`). The PC2 streamer asks it
   at steps 4, 6 and 7 and plays the result. Nothing new is installed on PC2.
3. **`sonic_table_startup.py plan` uses the planner** instead of `plan_arm`. The `.npz` format stays the same.
4. **`make_init_pose`**: makes a scenario's initial pose in MuJoCo.
   - Hand targets above the table, solved with mink IK under the same limits.
   - It saves joints and tokens and renders a picture.
   - A recorded ready pose (`make_ready_pose.py`) is the other source.
5. **Whole-session check in MuJoCo**, closed loop. See "Verification".

## Non-goals

- Code changes in GR00T-WholeBodyControl (issue #23 only).
- Obstacles other than the table. No perception: the table pose comes from parameters.
- Planning leg or waist motion. Those joints are measured and kept fixed (see below).
- Moving the hands and the arms at the same time at trial end. That would be a separate user decision.

## Anti-goals (fails even if it "works")

- Fast or jerky arm motion: speed and acceleration caps both hold.
- A path that only clears the table on paper. SONIC follows the joint path loosely (09-27: the arm sagged
  toward the edge on the way down). The closed-loop whole-session result decides.
- Playing a partial or unverified path.
- New installs on the H100 hosts or on PC2.

## Plan request (input contract)

- `request_id`: a counter, echoed in the reply.
- `kind`: `startup`, `return` or `descent` (arm paths, hands fixed), or `hands` (hand path, arms held).
- `state`, from one `g1_debug` message, with its age on the streamer's monotonic clock:
  - `body_q` (29, motor order);
  - Dex3 hand q (14);
  - `base_quat`, for the gravity direction;
  - the command now being held (hands). An arm path keeps these hands; a hand path starts from them.
- `goal`: arm joints (14) for an arm path, or hand targets (14) for a hand path. Sources: `make_init_pose`,
  a ready pose, or the stance.
- `table`: a box in the **take-over frame**.
  - The frame is fixed once, at the POSE switch: origin on the floor under the pelvis, x forward along the
    pelvis yaw at that moment, z up. It does not move with the pelvis later.
  - Fields: near-edge x, top height z, lateral offset y (0 = centred), width, depth, thickness.
  - Yaw relative to the robot is 0 and stays out of scope.
  - On the real robot the operator measures it with the robot standing at take-over. In the sim it comes
    from the scene at the same moment.
- `takeover`: the leg joints (12) and the base yaw recorded at the POSE switch.
- `margin` and the speed and acceleration caps. Defaults: 8 cm (user 12-04; was 3 cm), 1 rad/s, 4 rad/s².

**Validity range.** The planner refuses the request with a reason if any of these fail. All bounds are
initial values, tuned by the checks:
- the state is older than 0.2 s;
- tilt from `base_quat` is over 5° (user 12-11; was 3°);
- a waist joint is more than 0.2 rad from nominal (user 12-11; was 0.1 rad);
- a leg joint is more than 0.6 rad from nominal standing (sanity bound, user 12-11; was 0.5 rad; see "Session check update").
  NVIDIA's deploy stands in planner mode with the waist pitched 0.14–0.155 rad, tilt up to 3.6° and a leg up to
  0.53 rad from nominal (Task 8, 12-10); the user chose to raise the nominal bounds, not to compare with the take-over;
- **the robot moved since take-over:** the feet-planted check fails (below), or the base yaw differs by more
  than 15°. The table pose is then unknown. The streamer says to re-measure the table and
  restart the session;
- the measured hands differ by more than 0.1 rad from the held hand command (not settled);
- any value is not finite.

**Session check update (user, 2026-12-04).** The whole-session check showed that SONIC stands 0.12 rad off
nominal and bends the ankles 0.17–0.22 rad to balance forward arms, and that the robot turns slowly in place
(0.3°/s holding, 2–4° per reach; maybe a sim artifact). So:
- the leg tolerances (0.15 rad from nominal, 0.1 rad from take-over) are replaced by a **feet-planted check**:
  the two feet keep their take-over relation: a rotation-invariant translation between them of at most 4 cm
  (user 12-10; was 2 cm),
  and a relative yaw between them of at most 8° (user 12-09; was 3°: the sim showed a 4° twist after one trial,
  judged acceptable from the video) (measured separately, so one foot turning in place is a yaw,
  not a translation)
  (service side). Legs may bend; a sanity bound of 0.6 rad from nominal (user 12-11) stays on the streamer side;
- the yaw-since-take-over limit is 15° (the planner turns its model by the measured yaw); Task 8 measures
  whether the turning is real.

**Known limit.** The robot has no position estimate. A step that ends with the same leg joints and yaw is not
detected. The operator restarts the session if the robot steps. In the sim checks, the feet must not move.

**Fixed joints are not in the optimisation.** For each request, the model's configuration is set to the
measured pose:
- The pelvis height comes from leg forward kinematics, with the feet on the floor.
- The base roll and pitch come from `base_quat`. The base yaw is the current yaw minus the take-over yaw:
  the table stays fixed in the take-over frame and the robot model turns. The pelvis x and y stay at the
  origin (no position estimate; see "Known limit").

Every non-arm degree of freedom is then held by mink's `DofFreezingTask` as a hard equality constraint (zero
velocity). This covers the free base, legs, waist and hands. So the solver cannot trade leg motion for
clearance. A large posture weight would only make that less likely.

## Planning and verification

mink is local IK. Collision limits are linearised at each step. So the planner treats every result as a
candidate and verifies it separately.

1. **Validate the start and the goal.**
   - Both must be inside the joint limits.
   - The goal must clear the table by at least `margin`.
   - Self-collision is checked per geom pair: every arm/hand–body pair and every left–right arm pair keeps at
     least 1 cm, except an explicit list of adjacent-hull pairs that overlap in the model at the known poses
     (each with its own floor). The path search and the dense check use the same per-pair rule.
   - Per path (user 12-11): a pair under that floor at the path's start or goal gets min(start, goal) − 1 mm on that
     path, never under 0 (a pair under 1 mm at either end is refused); a pair above its floor at both ends keeps it.
     Validate, mink, the shortcut, verify and the gate's reached check all use these path floors.
   - The request's limits are checked first: real finite numbers, positive caps, 0 < start minimum ≤ margin,
     and never looser than the service defaults (a looser offline candidate needs an offline-only switch).
   - The start may be closer to the table, for example at a trial end. Three cases:
     - start clearance under 0.5 cm: refuse;
     - 0.5 cm to `margin` (8 cm): allowed. The rule is per geom: each arm or hand geom keeps a running
       maximum of its table distance, and until that maximum reaches `margin` the geom may not drop below it
       (minus a fixed 0.5 mm numeric tolerance, never accumulated). One geom being close never lets another
       geom come closer;
     - `margin` or more: normal.
   - Otherwise: refuse.
   - A hand path: no finger or hand geom may drop more than 10 mm under min(its running maximum, `margin`)
     unless it stays at 5 cm or more (`hand_floor`, user 12-11, after opening the hands at the init pose at 15 cm
     dipped a thumb to 6.32 cm under the old 7 cm), never under 0.5 cm (user 2026-12-10: 2 mm, then 10 mm; opening the hand at a trial end 5.6 cm from the table
     dipped a finger 0.5 mm on 12-09 and 2.1 mm on 12-10, and a finger at 8.03 cm dipped to 8.00 cm).
2. **Find a geometric path with mink** (a "return"; startup and descent use the lift path, below).
   - `PostureTask` to the goal, plus optional hand `FrameTask` via-points.
   - Limits: `ConfigurationLimit`, `VelocityLimit` and `CollisionAvoidanceLimit`. The pairs are arm and hand
     geoms vs table, arm vs torso/legs, and left arm vs right arm.
   - Stop conditions:
     - success: within tolerance of the goal;
     - QP solver failure;
     - an iteration cap, a wall-time cap (default 6 s; was 2 s, raised 12-10 because a lift path takes about 2–3 s), or no progress for N steps.
   - If it gets stuck, try a fixed short list of via-points: the hands spread at the sides behind the near
     edge, at some heights, then up over the top plus the margin.
   - If every attempt fails: refuse.
3. **Re-time the path.**
   - Arc-length resample, then a trapezoidal velocity profile along the path. The peak joint speed and the
     peak joint acceleration stay under their caps.
   - Add a ≥ 1 s hold at the start and at the end (see "Token boundaries").
4. **Verify the timed path densely, on the full-state model.**
   - The check takes the arms and the hands of every sample: exactly the configuration that will be sent.
   - A hand path is a straight joint interpolation over at least 1 s, re-timed and checked the same way.
   - Check at 200 Hz, with at most 5 mm of hand or fingertip travel between checks.
   - Each sample must hold: table clearance (with the start rule from step 1), body and arm-to-arm
     clearance, joint limits, and the speed and acceleration caps.
   - Any violation: refuse. Never send a partial path.
5. **Encode.** Turn the timed 30 Hz joint path into tokens (`build_encoder_inputs`, no slew limit, +
   `SonicEncoder`). Reply with tokens, hands, the joint path and the verification numbers.

## Closed-loop gate and correction (user, 2026-12-04)

The decoder+physics check showed that a kinematically verified path is not enough. While the arms move, the
pelvis turns about 4°, which carries a hand about 3 cm toward the table. At the init hold, SONIC leaves a
constant arm offset (right shoulder yaw −0.25 rad, 2.9 cm lost). Fingers touched the table at 10 and 15 cm gaps.

So the service checks the reached motion, not only the planned one:
1. **Simulate.** Run the exact tokens and hands through the decoder+physics sim (the `check` harness), from the
   request state. The sim starts at the measured pose, holds the request's **held token** for 2 s, then plays
   the segment and a 2 s end hold. The table is placed in the take-over frame.
2. **Correct.** For arm paths, a fixed number of passes (see step 4): commanded arms(t) += planned arms(t) − reached arms(t), clipped
   to the joint limits and to the speed and acceleration caps; re-encode; simulate again. The commanded path may
   come closer to the table on paper; the reached motion is what is judged.
3. **Gate.** Send the segment only if the simulated reached motion passes, over the whole segment and both
   holds:
   - reached clearance at least 1.5 cm for every arm, hand and finger geom (no contact);
   - the per-pair self-collision floors;
   - 8 foot contacts, feet moved ≤ 4 cm (user 12-10; was 1 cm), tilt < 5°;
   - reached arm joint speed ≤ 1.5 rad/s.
   The 2 s warm-up hold is not judged: the gate judges from the start of the blend into the segment. If, at the
   end of the warm-up, any arm or hand geom of the sim is more than 2 cm from where it is in the measured pose,
   the gate refuses ("sim mismatch").
4. If the passes fail, try once more at half speed (stricter limits are allowed); the number of passes is fixed (full speed: 2; half speed: 2), not a time budget, so the result does not depend on CPU load; a wall-time backstop (37 s from the start of planning, checked before each simulation and before the half-speed re-time) refuses before the 40 s RPC timeout. If that fails too: refuse,
   with the reached numbers in the reason. Gaps that are refused this way are outside the supported range.

**Margin (user, 2026-12-04).** With a 3 cm planning margin nothing passed the gate: mink paths stay near the
table for 9–10 s (the old grid planner: 1.4–2 s), and the pelvis turn plus the arm offset add up. With an 8 cm
margin a 20 cm gap passed both startup (reached 2.56 cm) and descent (4.19 cm); 15 cm did not. So:
- the planning margin is 8 cm (the default, and the loosest a request may ask for);
- the supported table gap is 20 cm or more for now; 15 cm and below are run and reported only;
- init poses need the palms at 0.95 m or higher for an 80 cm top (make_init_pose checks the pose with the init hands
  and with the fist; at 0.92 m the fist reaches 5.7 cm and is refused);
- the take-over legs and yaw always come from the measured state at the POSE switch (also offline);
- follow-up (not this plan): path shaping that crosses the edge high and fast with a soft 8–10 cm clearance,
  the hard limit back at 3 cm, to bring back 10–15 cm gaps and lower init poses.

The kinematic checks above stay as they are, on the planned path. The plan request carries the held token (64).
Planning may take 10–20 s while the robot holds, so the RPC timeout is 40 s. Replies say whether the gate ran (`gated`); the streamer plays only gated replies. The sim is a model of the robot:
the NVIDIA-deploy sim check (Task 8) and the robot trials judge how well it predicts.

## Lift path for startup and descent (user, 2026-12-10)

The closed-loop check at a 20 cm gap showed why the descent failed: the planned fingers rode the 8 cm margin in front
of the table edge for about 4 s, and the whole robot turned 5–11° in place while the arms moved, which carried the
right hand 7–9 cm forward into the edge. The user judged the turn a SONIC trait (and a hand pressing on the table can
push it). So the path shape changes; the robot turn is not fought:
- **Startup** (stance → init pose) is a fixed sequence of hand moves, solved with mink (palm `FrameTask`s, the same
  limits and hard freezing as before), not a posture search:
  1. *out*: both palms move 5 cm sideways out, same height (away from the hips);
  2. *up*: palms go straight up to the over-the-table height; when stuck (joint limits), they spread another 5 cm
     sideways and keep going, at most 3 times;
  3. *over*: at that height, palms move to above the goal palms;
  4. *down*: palms go straight down onto the goal palms;
  5. *posture*: joint posture to the exact goal.
  The over-the-table height is the highest goal palm + 8 cm. In *out* and *up* every arm/hand geom keeps 18 cm from
  the table (a geom already closer at the start keeps its start distance); in *over*, *down* and *posture* the normal
  `margin`. The whole lift path keeps arm/hand–body pairs ≥ 3 cm (the `ALLOWED_BODY_PAIRS` keep their own floors; per
  path as in step 1, a pair under it at the path's ends keeps min(ends) − 1 mm).
  It is not shortcut-smoothed (that would cut the corner back toward the edge).
- **Fingers closed (user).** The hands close to a fist (`FIST_HANDS`: index, middle and thumb_2 at 90 % of their
  closing end, thumb_0 and thumb_1 at 0) on the way up: hand reach 14.5 → 11 cm. They close once both palms are
  ≥ 10 cm above their start and the whole closing motion, at the arms of that moment, clears every self-collision
  floor + 3 mm and the table margin + 3 mm (closing next to the hip sweeps a fingertip through it). While the hands
  close, the arms hold still (arms and hands never change together). The startup ends with the fist; the hand path
  that follows opens the hands to the init hands.
- **Descent** (init pose → stance) is the startup path solved from the descent goal (stance arms, open hands) up to
  the descent start (fist), then reversed: fist on the high part, the hands open with the arms held, then the low part
  with open hands. Before the descent, a hand path closes the hands to `FIST_HANDS` at the init pose. The descent ends
  with the hands open (`zeros`).
- **Return** (trial end → init pose) keeps the posture search of "Planning and verification" step 2.
- A lift path that cannot be built refuses ("lift: ..."). No fallback to the posture search.
- Measured on the saved 20 cm requests (kinematic): table ≥ 8.7 cm; with the whole robot turned ±8° and moved 3 cm
  forward, ≥ 8.9 cm (the posture-search paths: −1.9 cm, i.e. into the table). Closed loop: startup and descent pass at
  full speed on the first pass, reached table ≥ 5 cm.
- **Feet limits (user, 2026-12-10): 4 cm** for the gate ("feet moved") and for the service's feet-planted
  translation (was 1 cm and 2 cm). The lift paths moved the sim feet 1.1–1.9 cm.

## Execution contract (streamer side)

- **Exactly one sender at every moment, with POSE mode never starved.** The main thread sends, tick by
  tick, except inside `holding()`. Inside `holding()`, only its thread sends; it repeats the command that was
  last sent when it started. The hand-over between the two is within one tick (gaps ≤ 30 ms).
  | Phase | Sender |
  |---|---|
  | operator gate (Enter) | main thread (`hold_for_operator`) |
  | plan RPC (hand path or arm path) | `holding()` thread; the RPC runs on a worker with a 40 s timeout |
  | playing a hand path (held token, hands moving) | main thread |
  | waiting for the measured hands to settle | main thread (held command) |
  | playing an arm path (blend, path, end hold) | main thread |
  | refusal, timeout or failed re-check | main thread, back at the operator gate (Enter = retry) |
  So a failure never just returns: the planned step itself goes back to the operator gate and holds there.
  It returns only after a verified motion has played, or it raises `KeyboardInterrupt`.
- **Stale replies are dropped.** If the reply's `request_id` does not match, or it comes after the timeout,
  it is dropped. After a timeout, the REQ socket is closed and recreated (lazy-pirate pattern), so a late
  reply cannot be taken as the answer to the next request.
- **Still valid on arrival?** When a reply arrives, read the newest `g1_debug` message and check again, on
  the streamer side:
  - its age on the streamer's monotonic clock is at most 0.2 s (not the `age_s` sent with the request). No
    new message during the RPC means the state is stale: refuse;
  - the full validity range above (tilt, waist, legs, take-over drift, hands settled, finite);
  - the change from the request's state: any arm joint, hand joint, waist or leg joint by more than
    0.05 rad, or the tilt by more than 1°.
  A change means: throw the path away and plan again, up to 3 tries, then the operator gate. Invalid or
  stale means: the operator gate with the reason.
- **Hand open at trial end** (step 6): a `hands` plan request (arms held, hands to open). The service checks
  the whole 1 s finger motion, not only the open hand. Play it with the arm token held, then wait ≤ 2 s for
  the measured hands within 0.1 rad of open. Then the arm path request.
- **Plan mode never uses the old unverified moves.** With `--plan-server`, `finish()` and the error cleanup
  never run the 1 s blend back to the rest pose, the recorded `--ready-pose` paths or the table path reverse.
  - Trial end: the step-6 sequence above.
  - Session end and the error cleanup: the step-7 sequence (hands open, planned descent), then the existing
    planner blend from the stance.
  - Ctrl-C at any operator gate or during an RPC: no motion is sent. It goes to the cleanup, which starts at
    an operator gate ("Enter = plan the descent").
  - A second Ctrl-C inside the cleanup is a **forced exit**: the streamer stops sending and exits. It sends no
    stop and no PLANNER command. Its message says only what is known: "streamer stopped sending; what the
    deploy does next needs a separate check". This is **not** the real-robot exit policy. Until that policy is
    decided, plan mode (`--plan-server`) runs only in sim runs (`--gate-dir`); the streamer refuses it otherwise. Repeating the last
    token is not a safe stop either (a token from the middle of a descent can carry motion). The policy is
    decided after the send-cut experiments under "Verification", before any robot run.

## Token boundaries

A token re-encoded from joints does not give an exact pose. The encoder sees joint positions, velocities and
about 1 s of future reference. So the token for a given pose depends on the motion that follows it, and SONIC
tracks it with some error. A hand path is not encoded: it sends the held token unchanged, so it adds no
token boundary. Each arm-path boundary is handled and checked on its own:

1. **Held token (the planner token, or the trial-end command) → first path token.**
   - The path starts with a ≥ 1 s hold at the measured start, so its first tokens encode "still here".
   - The streamer blends from the held token to the first path token over 0.5 s.
   - Check: the jump in reached joint position at the switch.
2. **Last path token → hold at the initial pose → first policy chunk.**
   - The path ends with a ≥ 1 s hold at the goal. Its last token is the token held between trials.
   - The policy start uses the existing 1 s ease-in.
   - Check: the reached pose vs the goal, and the error at the policy start.
3. **Descent path → planner token → PLANNER mode.**
   - The path ends with a hold at the measured stance arms, then the existing blend to the planner token.
   - On 09-27, this last blend touched the table once at 5 cm, because the stance wrists sit about 2 cm under
     the near edge there.
   - This blend is part of the check. If a table gap fails only because of the stance itself, the result says
     so, and that gap is outside the supported range.

## Verification

- The whole session is judged, not only the arm paths. The timeline:
  1. release, then the table is placed;
  2. POSE switch, startup path, hold;
  3. for each trial: a scripted move to an end pose, Enter, hands open, the planned return, hold;
  4. descent, planner blend, then PLANNER mode for 5 s.
- Every hold and transition counts.
- **Pass over the whole timeline** (initial values, reported as measured):
  - no table contact;
  - reached clearance of at least 1.5 cm (arms, hands and fingers);
  - 8 foot contacts, and the feet do not move (≤ 4 cm, user 12-10);
  - tilt below 5°;
  - reached arm joint speed (over 0.1 s windows) at most 1.5 rad/s: the 1 rad/s cap plus 0.5 rad/s for
    tracking;
  - at each token boundary, the reached-arm change over the 0.2 s after the switch differs from the commanded
    change by at most 0.05 rad (no jump);
  - at the end of each hold, the reached arms are within 0.10 rad of the goal (max joint).
- **Table gaps:** 20, 25 and 30 cm must pass. 10 and 15 cm are run and reported (outside the supported range for now).
- **Harnesses:**
  - The offline decoder harness runs every case. It drives the real `SonicBackend` (same take-over, hand
    paths, blends, holds, policy ease-in, trial end and descent code). Its publisher steps the decoder and
    physics one tick per message, and its state source reports the reached state. So the checked command
    sequence is the one the streamer sends.
  - NVIDIA's deploy through `sonic_official_sim_host.py` runs one 3-trial session per gap, with
    `place_table()` after the robot stands. There are no objects, so no trial reset is needed.
- **End poses for the return test:**
  - synthetic: hands just above the top at a grid of reach positions (mink IK);
  - the last frames of recorded episodes that clear the table.
- **Refusal cases are tested too:** a start under 0.5 cm, an out-of-range waist or tilt, a stale state, and
  a robot that moved since take-over. Each must give a refusal with the right reason. A start between 0.5 cm
  and the margin (8 cm) must be accepted with a non-decreasing clearance until the margin.
- **Video:** recorded per gap, as for the 12-03 startup video.
- **Send-cut experiments** (NVIDIA deploy sim only; physics must keep running on its own clock, so not the
  offline lockstep harness):
  - Record the deploy source revision, the binary's hash and its run options.
  - Cut the stream during a still hold, a hand opening, an arm descent and the planner blend.
  - Three ways to cut: normal process exit, abrupt kill (SIGKILL), and a dropped connection with the
    process still alive.
  - For 10 s after the cut, record the deploy mode, the token it uses, the reached arm and hand motion,
    clearance, contacts, foot travel and tilt.
  - The result decides the real-robot exit policy. Local source reading (12-03 review): the deploy warns
    after 150 ms without input and keeps its last ZMQ data; no automatic PLANNER switch or stop was seen.
    The PC2 binary may differ.

## Speed

- 1 rad/s and 4 rad/s² for every path by default.
- 2 rad/s for descent segments is only an **offline candidate**: compare it in the checks, and use it for a
  path configuration only if that exact configuration passes. It is never a rule that speeds up at run time.

## Constraints

- Real robot: the streamer on PC2 (`~/g1_sonic_eval/.venv`) only plays tokens. Planning runs on the
  workstation, which reaches PC2 over the lab WiFi.
- H100 runs are in containers. Extra packages go into a `pip install --target` pylib directory on a mounted
  host folder. In the sim check, the plan service runs in its own CPU container with the workstation's pinned
  versions (mink 1.4.0, mujoco 4.1.0, daqp 0.11.2), apart from the sim image.
- Model: the MuJoCo G1 43-DoF scene and collision geoms used by `sonic_roundtrip_audit` / `Clearance`.

## Decided by the user (2026-12-03)

- mink. LeRobot in this session; GR00T-WBC through issue #23.
- The table appears in the sim after release, with a 10–20 cm gap.
- Planning on the workstation; the PC2 streamer plays the result.
- Between trials the robot stays in POSE mode at the initial pose. The planned paths replace `--ready-pose`'s
  recorded raise and lower paths and its 1 s blend.
- The initial pose comes from a recorded ready pose or from a MuJoCo-made pose for each scenario.
- Trial end: Enter gate, then the hands open (arms holding), then the return.

## Builder's calls (marked)

- Validity bounds, timeouts, retry counts and the caps above are initial values. The checks tune them.
- The via-point list and the stall detection.
- Trapezoidal re-timing, rather than a full time-optimal method such as TOPP.
- The table frame and its fields (take-over frame; yaw out of scope) and the take-over drift bounds.
- The numeric pass criteria under "Verification".
- A second Ctrl-C in the plan-mode cleanup is a forced exit for the sim checks only. The real-robot exit
  policy is open until the send-cut experiments are done.
