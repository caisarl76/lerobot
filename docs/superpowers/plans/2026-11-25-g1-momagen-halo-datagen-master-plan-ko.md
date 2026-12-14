# G1 + Dex3 MoMaGen 데이터 생성과 HALO식 접근 동작 — 마스터 플랜 (한국어판)

> 원문: [2026-11-25-g1-momagen-halo-datagen-master-plan.md](./2026-11-25-g1-momagen-halo-datagen-master-plan.md).
> 내용이 다르면 영어 원문이 기준이다.

> **에이전트 작업자용:** 이 문서는 마스터 플랜이다(워크스트림, 인터페이스, 게이트). 워크스트림마다 구현 전에 별도
> 태스크 단위 플랜(`docs/superpowers/plans/2026-11-2x-g1-<workstream>.md`)을 쓴다. 그 플랜은
> superpowers:subagent-driven-development 또는 superpowers:executing-plans로 실행한다. 이 문서의 체크박스는
> 워크스트림 단위 진행을 표시한다.

**목표:** "테이블로 다가가서, 작업 가능한 자세로 멈추고, 물체를 조작한다"는 시나리오의 G1 + Dex3 시뮬레이션 학습
에피소드를 만든다. 에피소드에는 1인칭 RGB, 전신 관절 상태, 실행된 SONIC 토큰, Dex3 목표값이 들어간다. 방법은
MoMaGen을 G1으로 옮기고, HALO식 접근 동작 생성(Kimodo / ARDY)을 붙여 SONIC으로 실행하는 것이다.

**구조:** 모든 것은 Isaac Lab-Arena(`g1_sonic`, SONIC v1.1이 루프 안에서 동작)에서 돈다. 조작 데이터 생성기는
NVIDIA AutoData(DexMimicGen, G1 양팔 pick-and-place 예제 포함)이고, 여기에 SONIC 임바디먼트 어댑터를 붙인다
(손끝 포즈 -> IK -> 관절 목표 -> SONIC 인코더 -> 토큰). MoMaGen은 플랫폼이 아니라 알고리즘으로만 쓴다. 하드 제약
(도달, 시야, 충돌)을 건 베이스 포즈 샘플링을 가져와 stance 샘플러로 쓴다. 태스크 단계별 흐름은 다음과 같다.

- Stage 1: stance를 샘플링하고, 접근 동작을 만든다(Kimodo/ARDY 운동학 동작 또는 SONIC planner 명령). 이를 물리
  시뮬레이션에서 SONIC으로 실행하고, 도착한 자세에서 실행 가능성을 다시 확인한다.
- Stage 2: AutoData가 소스 서브태스크를 새 물체 좌표계로 변환하고, 어댑터로 실행한다. Dex3 관절은 그대로
  재생하고, 물리 접촉으로 잡는다(weld 없음). 잡은 상태를 확인하고 팔을 거둔다.

성공한 것은 LeRobot 에피소드로 저장한다.

**기술 스택:** Isaac Lab-Arena 0.3.1(Isaac Sim 6.1, Isaac Lab 3.0), AutoData v0.1.0(MimicGen / DexMimicGen /
SkillGen; https://isaac-sim.github.io/AutoData/main/index.html), SONIC v1.1 ONNX(encoder, decoder, planner), MoMaGen
베이스 포즈 샘플링(`momagen/`, MIT + NVIDIA 비상업 라이선스, 이식), cuRobo 또는 Pink IK, Kimodo-G1 / ARDY-G1(NVIDIA
Open Model 라이선스; Llama-3-8B 텍스트 인코더, gated), HALO 데이터 생성 부품(Apple 샘플 코드 라이선스), LeRobot
데이터셋.

**스펙:** [docs/research/2026-11-25-g1-staged-synthetic-data-design.md](../../research/2026-11-25-g1-staged-synthetic-data-design.md)
(단계별 설계, 사용자 결정, 조사). 선행 작업: [Arena 테스트베드 1-3단계](../../research/2026-10-30-synthetic-manipulation-data-sota.md).

## 전역 제약

- 로봇: Unitree `g1_29dof_with_hand_rev_1_0.urdf`(몸체 29 + Dex3 14 관절). 실제 로봇과 `g1_sonic`이 쓰는 모델이다.
  제어기는 SONIC v1.1(decoder `34bae857…`, encoder `fb97de22…`)이고, decoder는 50 Hz, `token_delay_ticks=1`이다.
- 액션 라벨 = tick k에 보낸 토큰 + tick k에 보낸 Dex3 목표 14개(`sonic78`, 50 Hz). 실제 텔레옵 녹화와 같다. 배포
  쪽은 토큰을 k+1에 디코딩하고 손은 바로 적용한다. decoder가 실제로 쓴 토큰(k-1)은 진단용으로만 기록하고 라벨로
  쓰지 않는다. Dex3는 SONIC을 거치지 않는다.
- 걸으면서 조작하지 않는다. 접근(Stage 1)과 조작(Stage 2)은 별개 단계다. Stage 2 동안 다리는 SONIC 서 있는 자세를
  유지한다.
- 장면은 완전히 렌더링한다(정지 사진 합성 없음). 팀이 결정하기 전까지 3D 방 재구성은 하지 않는다.
- 비상업 용도(사용자, 2026-11-16): MoMaGen의 NVIDIA 라이선스와 GRAIL/HALO 조건은 받아들일 수 있다. Hunyuan3D-2.1은
  한국에서 쓸 수 없다.
- Isaac 렌더링은 RTX GPU가 필요하다(지금은 워크스테이션 RTX 3060 x2, 12월에 RTX 5080). H100은 모델 추론(Kimodo
  텍스트 인코더)과 학습에만 쓴다. 공유 H100 호스트에서는 모든 것을 컨테이너 안에서 실행한다.
- 공개 저장소: 커밋 파일에 개인 경로, 호스트, 인증 정보를 넣지 않는다.
- 잡기: **assisted 먼저** (사용자, 2026-12-04). WS2와 WS3는 손이 물체를 잡고 있는 동안 물체를 손바닥에 용접한다.
  MoMaGen의 `"grasping_mode": "assisted"`와 같다. 물리적 잡기(손가락-물체 접촉과 마찰, 용접 없음)는
  caisarl76/lerobot#66으로 미룬다. 그때까지 assisted 모드의 수율은 물리적 잡기 성공률이 아니다. WS2 태스크 플랜:
  `2026-12-04-g1-ws2-source-demos.md`.
- AutoData는 RT 코어가 있고 VRAM이 16 GB 이상인 RTX GPU가 필요하다. RTX 5080(16 GB)은 조건을 만족하고, RTX
  3060(12 GB)은 만족하지 못한다. 12월 전까지 3060에서 AutoData 실행은 best-effort다(env 1개, 작은 장면). 메모리
  부족으로 실패하면 5080을 기다린다.
- BEHAVIOR-1K 에셋은 쓰지 않는다. EULA가 비상업 학술 연구만 허용하고, OmniGibson 안에서만 쓰게 한다(암호화, 추출
  불가).

## 주어진 맥락에 대한 정정과 보충

1. **MoMaGen의 로봇:** 코드는 R1 Pro가 아니라 Galaxea **R1**(`omnigibson.robots.r1.R1`)과 **Tiago**를 쓴다. 로봇
   관련 내용은 여러 곳에 있다:
   - `momagen/utils/robot_config.py`(로봇 설정);
   - `datagen/data_generator.py`, `datagen/waypoint.py`(로봇별 분기);
   - `env_interfaces/omnigibson.py`(태스크 인터페이스);
   - 가장 큰 부분은 BEHAVIOR-1K 서브모듈(브랜치 `proj/momagen`) 안에 있다. OmniGibson 로봇 클래스, 제어기
     (`HolonomicBaseJointController`, 팔 `JointController`, `MultiFingerGripperController`), cuRobo 로봇 설정, 액션
     프리미티브(`env.primitive`: 도달 + 시야 확인, 베이스와 팔의 cuRobo 동작 생성)가 여기에 있다.
2. **로봇 교체는 URDF 교체로 끝나지 않는다.** MoMaGen은 속도 관절로 holonomic 베이스를 움직이고, 팔은 위치
   제어한다. G1은 SONIC으로 걷고, 팔도 위치 제어가 아니라 SONIC이 추종한다. 손바닥 오차는 p95 약 2-3 cm이고(감사
   결과), 팔꿈치 회전각(swivel)은 SONIC이 스스로 정한다. 그래서 잡기 재생에는 폐루프 보정이 필요하거나, 성공
   필터에 허용 오차가 필요하다. 플랫폼은 아래 결정 D1에서 정한다.
3. **"sim에서 URDF로 G1 돌리기"는 Arena에서 일부 끝났다.** `g1_sonic`이 그 URDF를 불러오고, SONIC decoder를 같은
   프로세스에서 돌리며, C++ 배포와 일치한다(손바닥 p95 0.29-0.63 cm). 이 플랜에 빠진 것은 다음과 같다: **루프 안의
   인코더**(관절 목표 -> 토큰, 움직이는 heading anchor 항 포함), Dex3 잡기 감지, 손끝 좌표계, IK.
4. **소스 데모가 필요한데 없다.** MoMaGen은 태스크마다 주석 달린 소스 데모가 1개 이상 필요하다. 데모는 _이
   시뮬레이터에서 이 로봇으로_ 녹화해야 한다(논문은 JoyLo 사용). G1은 두 가지 방법이 있다. 실제 텔레옵 에피소드를
   sim 소스 데모로 바꾸는 방법이 있다(실제 잡기 위치에 물체를 두고 SONIC으로 재생; 그리드 재생 8/8 일치가 이 방법이
   된다는 것을 보여 준다). 또는 sim에서 G1을 텔레옵한다(SONIC VR 모드).
5. **Kimodo/ARDY 출력은 운동학 동작이다.** HALO는 물리 없이 렌더링하고, 자체 트래커를 학습한다. 우리는 이것을
   물리 시뮬레이션에서 SONIC(encoder g1 모드)으로 실행해야 실제 토큰과 실제 도착 자세를 얻는다. 도착 판정은 생성된
   동작이 아니라 시뮬레이션 로봇으로 한다. ARDY(자기회귀, 실시간)는 실제 자세에서 다시 계획할 수 있다. Kimodo는
   클립 전체를 한 번에 만든다(HALO: best-of-16, 게이트 통과 77.3 %).
6. **프레임 레이트:** Kimodo 30 fps, ARDY-G1 25 fps, planner 30 Hz. 인코더에 넣기 전에 50 Hz로 리샘플한다(미래 10
   프레임 x 5 tick = 1 s 미리보기).
7. **장면 레이어:** MoMaGen은 BEHAVIOR 장면과 BDDL 태스크 인스턴스를 쓴다. HALO는 Infinigen 방과 배치용 점유
   분석을 쓴다. Arena에는 테이블/방, 물체, 경로 계획용 점유 맵, 좌표 변환용 물체 포즈가 필요하다.

## 결정 D1: 플랫폼 — A로 결정 (사용자, 2026-11-26)

이유(2026-11-25/26 조사):

- MoMaGen 소스 데모 5개가 모두 `"grasping_mode": "assisted"`를 쓴다(손가락 두 개가 닿으면 물체를 손에 용접).
  그래서 MoMaGen의 생성 성공은 물리적 잡기를 뜻하지 않는다.
- OmniGibson에는 G1이 없고, 휴머노이드도, 손재주 있는 이동 로봇도 없다.
- MoMaGen 브랜치는 Isaac Sim 4.5 / OmniGibson 3.7.1에 고정되어 있고, OmniGibson main에서는 깨진다.
- BEHAVIOR 에셋은 OmniGibson 밖으로 꺼낼 수 없다.
- RoboLab은 평가 벤치마크이지 생성기가 아니다. Isaac 쪽 생성기는 AutoData다.

MoMaGen에서 가져가는 것: 알고리즘(stance 샘플링, 이동 전에 팔 거두기, 물체 좌표계 기준 재생).

|            | A. MoMaGen 핵심을 Arena로 이식 (선택)                                                                              | B. OmniGibson에 G1 추가                                                                        |
| ---------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| 제어기     | SONIC이 루프 안에 있고, C++ 배포와 대조해 검증됨                                                                   | SONIC 없음. G1 베이스는 가상 holonomic 관절, 팔은 위치 제어: 실제 로봇이 실행할 수 없는 데이터 |
| 작업량     | env 인터페이스 + 프리미티브(도달/시야 확인, 동작 계획, 재생)를 Arena에 다시 구현; 로봇 무관 핵심 약 1,500줄 재사용 | 새 OmniGibson 로봇 클래스, 제어기, cuRobo 설정; 그 뒤에도 SONIC 실행이 따로 필요               |
| 시뮬레이터 | Isaac Sim 6.1(우리 테스트베드, handover 장면, 카메라 보정 완료)                                                    | Isaac Sim 4.5(OmniGibson); 두 번째 스택                                                        |
| 장면       | Arena + Infinigen/HALO 테이블과 방                                                                                 | BEHAVIOR 장면과 BDDL 태스크를 그대로 사용                                                      |

## 워크스트림 간 인터페이스 (Python, `examples/g1_dex3_training/arena_sonic/`)

- `G1Robot` (WS1): `eef_pose(side) -> (pos[3], quat_wxyz[4])`(손바닥 좌표계), `joint_state() -> q[43]`,
  `holding(side, obj) -> bool`, `reset_standing(root_xy_yaw)`.
- `JointTargetExecutor` (WS1): `play(q29[T,29] @50Hz, hands14[T,14], anchor_heading) -> Rollout`. 보낸 `sonic78`
  라벨과 디코딩된 토큰을 기록한다.
- `G1IK` (WS1): `solve(targets: {side: pose}, q_init, fixed="legs") -> q29 | None`, `collision_free(q, scene) -> bool`.
- `SonicEmbodimentAdapter` (WS3): G1용 AutoData 액션(절대 손바닥 포즈 2개 + Dex3 관절 14개) -> `G1IK.solve` ->
  `JointTargetExecutor`. 스텝마다 IK 실패와 손바닥 추종 오차를 보고한다.
- `SourceDemo` (WS2): AutoData의 주석 데이터셋 형식(서브태스크 경계, 물체 참조)에 G1 손바닥 포즈, 물체 포즈, Dex3
  관절, 관절 상태를 담는다. 녹화 시점의 stance도 함께 저장한다(WS4용).
- `StanceSampler` (WS4): `sample(scene, target_obj, eef_targets) -> [Stance(x, y, yaw, squat_height)]`. 도달, 시야,
  충돌 판정을 함께 돌려준다.
- `ApproachGenerator` (WS5): `generate(start: Stance, goal: Stance, scene) -> KinematicClip(q36[T] @fps)`;
  `ApproachExecutor`: `execute(clip | planner_goal) -> Arrival(error_xy, error_yaw, upright, rollout)`.
- `EpisodeWriter` (WS7): `add_frame(ego_rgb, q43, gravity, token64, hands14, phase)`, `finish(success, meta)`.

## 워크스트림

- [ ] **WS0. 우리 Arena 컨테이너에 AutoData 설치.** `isaaclab_arena` 이미지 안에서 우리 Arena 체크아웃
      (release/0.3.1, `c7edf3a9d5`, AutoData가 고정한 커밋; 확인 필요)에 맞춰 AutoData v0.1.0을 설치한다. AutoData의
      G1 DexMimicGen pick-and-place 예제를 수정 없이 돌린다(예제 자체의 로봇과 액션 사용). 그다음 우리 로봇 레이어가
      바꿔야 할 부분(액션 공간, 임바디먼트, 성공 판정)을 정리한다. 서브태스크 선택과 물체 좌표계 변환은 AutoData가
      제공하므로, MoMaGen의 같은 기능 모듈은 가져오지 않는다. 게이트: 예제가 성공 데모를 10개 이상 만들고(메모리가
      되면 3060에서, 아니면 5080에서), 그 데모가 재생된다.

- [ ] **WS1. Arena의 G1 + Dex3 로봇 레이어.**

  1. 관절 목표 실행기: SONIC 인코더(g1 모드: 미래 관절 위치/속도 10x5, delta-heading 항이 있는
     `motion_anchor_orientation_heading`) -> 디코더. 게이트:

     - 관절 경로(인코더가 루프 안에 있음)가 같은 관절 기준값에서 오프라인 토큰 경로를 재현한다. 손바닥 p95 <= 1 cm.
       (C++ 배포는 토큰만 실행했고, `WBC_I28`은 텔레옵 토큰을 재생한다. 오프라인 토큰 경로는 2단계에서 C++ 배포와
       맞춘 경로다.)
     - 스폰 yaw를 90도로 해도 골반 좌표계 기준 손바닥 경로가 같다(anchor heading 확인).

     태스크 플랜: `2026-11-27-g1-ws0-ws1-autodata-and-robot-layer.md`.

  2. 손끝 좌표계(손바닥 점 = `*_hand_index_0_link`/`*_hand_middle_0_link`의 평균, 판정기와 같음)와 Dex3 잡기 감지
     (손가락-물체 접촉 센서).
  3. 다리를 서 있는 자세로 고정한 상체 IK(`isaaclab_arena_g1`의 Pink, 또는 충돌 인식 계획용 충돌 구가 있는 cuRobo G1
     설정). 게이트: 테이블 위 목표 그리드에서, IK 해를 SONIC으로 실행했을 때 손바닥이 목표의 3 cm 안, 손목이 10도
     안에 들어온다. 로봇은 yaw가 0이 아닌 상태다. 분모는 전체 목표이며, IK 수렴과 추종 성공은 따로 보고한다.
  4. Dex3 물리 잡기 품질(weld 없음). 손가락과 물체의 접촉 설정(마찰, contact/rest offset, solver 반복 횟수, 물체
     질량과 관성)과 Dex3 게인(실제 손과 같은 kp 1.5 / kd 0.1)은 한 번 정하고 유지한다. 튜닝은 3단계 그리드 재생에서
     한다(케이스 위 10 cm에서 손을 닫고 들고 있기). 판정은 WS1 수락 테스트로, 튜닝에 쓰지 않은 배치에서 한다:
     IK -> 관절 경로 -> 소스 잡기 -> 10 cm 들기, +-10 cm/s 옆 이동, 2 s 유지. 게이트:

     - 10개 배치 중 9개 이상에서 유지;
     - 유지 중 물체 미끄러짐 <= 1 cm;
     - 관통이나 떨림 없음(손가락-물체 관통 <= 2 mm).

     비현실적인 마찰(> 1.5)에서만 유지되는 잡기는 통과하지 않는다.

- [x] **WS2. sim의 G1 소스 데모.** (2026-12-04; 2026-12-09 리뷰 3 후 전체 재실행: PASS, assisted grasp 데모 23개, load 23/23, replay 1 cm 이내 18/23; 설계 문서 "WS2 result") 실제 텔레옵 에피소드(bottle pick / handover)를 sim 데모로 바꾼다. `g1_sonic`으로
      재생하되, 재생이 성공하는 위치에 물체를 둔다. 손끝 포즈, 물체 포즈, Dex3 관절, 관절 상태를 기록한다. 단계에
      주석을 단다(`MP_end_step` = pre-grasp, `subtask_term_step` = 들어 올림). 게이트: 저장한 데모를 재생하면 성공한다.
      주석이 WS0 핵심 코드에서 로드된다.

- [x] **WS3. Stage 2 조작 생성기 (SONIC을 거치는 G1용 AutoData DexMimicGen).** (2026-12-11: 보고 완료. D0 50번 중 27번 성공, 6 cm 부착 기준 없이 47번. D1 16번, 32번. D1은 x 0.65 m 너머에서 IK로 실패한다(stance, WS4). 설계 문서 "WS3 result")

  - AutoData용 G1 + Dex3 임바디먼트를 만든다. AutoData G1 예제의 로봇 대신 우리 `g1_sonic`을 쓰고,
    `SonicEmbodimentAdapter`를 붙인다.
  - AutoData가 소스 서브태스크를 새 물체 좌표계로 변환하고, 변환된 pre-grasp까지 보간한다.
  - 어댑터가 프레임마다 IK를 풀고 `JointTargetExecutor`로 보낸다. Dex3는 소스 값을 쓴다.
  - 성공은 물리적 `holding`일 때만 인정한다(WS1.4 설정).
  - 다음 서브태스크 전에 팔을 접은 자세로 거둔다(MoMaGen 방식). 그리고 판정한다.
  - 충돌 없는 팔 동작: SkillGen은 G1 cuRobo 설정(양팔 + 허리, Dex3 충돌 구)이 필요한데, SkillGen은 Franka 설정만
    제공한다. 그래서 DexMimicGen 보간으로 시작하고, 실패 원인에 테이블 충돌이 나올 때만 cuRobo 설정을 추가한다.
  - WS1.3에서 SONIC 추종 오차 때문에 잡기가 깨지면 폐루프 손바닥 보정을 넣는다.

  게이트: D0(+-15 cm, +-15도, 같은 테이블)와 D1(테이블 위 어디든)에서 생성 성공률을 낸다. 실패 원인(IK, 추종, 잡기,
  sim 불안정)과 함께 보고하고, MoMaGen의 D0 63 %와 비교한다.

- [ ] **WS4. Stage 1 stance 샘플링과 실행 가능성 판정 (MoMaGen 베이스 포즈 샘플링 이식).** (2026-12-14: 보고 완료. 커버리지 게이트 실패 21/50(팔-케이스 충돌을 알기 전 37/50). 채택된 stance는 6 cm 기준 없이 21/21 성공, ik/tracking 실패 0. 50개 전체: 10/50, 21/50 (WS3 16/50, 32/50). 가까운 stance는 팔 동작 플래너가 필요하다. 설계 문서 "WS4 result")

  AutoData에도, Isaac Lab locomanipulation SDG에도 없는 부분이다(SDG는 멈춤 자세를 소스 데모에서 그대로 복사한다).
  `momagen/datagen/data_generator.py` / `waypoint.py`의 알고리즘과 BEHAVIOR 프리미티브(도달 + 시야 확인)를 가져와,
  Arena 위에서 `G1IK`와 머리 카메라로 다시 쓴다. 물체 근처 테이블 앞에서 링/띠 모양으로 샘플링한다. 하드 확인 항목:

  - pre-grasp와 grasp 포즈의 IK 도달(WS1.3);
  - 머리 카메라 시야(보정된 D435i);
  - 몸-테이블 충돌;
  - 낮은 테이블용 쪼그려 앉는 높이.

  게이트: 샘플러가 받아들인 stance 중, 로봇을 그 자리에 바로 놓았을 때(텔레포트) WS3 성공으로 이어지는 비율이 정한
  값 이상이어야 한다. 즉 판정기가 조작 가능성을 예측해야 한다.

- [ ] **WS5. 접근 동작 생성과 도착 확인 (병렬 트랙).**

  1. 루트 경로: 장면 점유 맵, A\* 통로 + 가속도 제한 unicycle 경로(HALO `unicycle.py`, `common/placement.py`). 시작점은
     1.5-3.0 m 떨어진 곳에서 샘플링한다(HALO의 sit 스펙을 템플릿으로).
  2. Kimodo-G1 단계 생성: 걷기 -> 회전 -> stance에서 서기 키프레임(SONIC 서 있는 자세). HALO `motion_check` 게이트로
     best-of-N을 고른다(태스크 임계값은 "테이블에 서기"에 맞춰 다시 보정). 대안은 ARDY-G1.
  3. SONIC으로 실행(`JointTargetExecutor`, 50 Hz로 리샘플, anchor heading은 클립 루트에서). 두 번째 옵션은 SONIC
     planner 모드 실행기이고, 같은 `ApproachExecutor` 인터페이스를 쓴다.
  4. 시뮬레이션 로봇에서 도착 확인: stance 오차(xy, yaw)가 허용 범위 안이고, 똑바로 서 있는지 본다. 그다음 도착한
     자세에서 WS4 확인을 다시 돌린다. 실패하면 마지막 1 m를 다시 계획한다(실제 자세에서 ARDY, 또는 planner 명령).
     게이트: 생성기별 도착 성공률과 멈춤 오차 분포, 도착 시점의 실행 가능 비율.

- [ ] **WS6. 장면과 에셋.** 파라메트릭 테이블(Infinigen table/desk 팩토리, BSD-3: 크기, 모양, 높이 0.60-0.85 m, 재질)을
      convex-decomposition 충돌과 함께 USD로 내보낸다. 테이블 위 물체 에셋을 둔다. 나중에 방(HALO scene_gen + bake)을
      넣고, 에피소드 전체를 빈 공간에 SE(2) 배치한다. 게이트: 테이블 N개가 Arena에서 물리적으로 안정하게 로드된다.
      점유 맵이 렌더링된 형상과 맞는다.

- [ ] **WS7. 녹화, 내보내기, 시각 DR.** 프레임마다: 1인칭 RGB(보정된 머리 카메라), 43-D 관절 상태, 투영된 중력,
      보낸 토큰과 보낸 Dex3 목표(`sonic78` 라벨; 디코딩된 토큰이 아님), 단계와 서브태스크 라벨. 에피소드마다:
      stance, 장면 id, 소스 데모 id. GR00T `unitree_g1_sonic` 키로 LeRobot 내보내기. 시각 DR: HALO `cam_fx` 센서
      효과 + Isaac 조명 / 재질 / 카메라 외부 파라미터 지터(VIRAL 범위). 게이트: GR00T 로더에서 데이터셋이 로드된다.
      영상을 검토한다.
      남은 데이터 품질 문제(WS3에서, 2026-12-11): WS3 데모는 손바닥을 보정하는 동안 9–12초 멈춰 있다. 이 멈춤
      프레임은 SONIC의 시간 정렬로 자르기를 검증하기 전까지 지우지 않는다(저장된 라벨은 보낸 명령보다 46틱 늦다).
      far_attach 데모는 데이터 품질 실험용으로 남기고, 기본 데이터셋에는 넣지 않는다.

- [ ] **WS8. 통합과 확장.** 전체 에피소드(접근 + 조작), 샤딩, RTX 3060 / 5080 처리량, 데이터셋 통계. 그다음 실제
      텔레옵 데이터와 함께 학습하는 실험.

순서: WS0과 WS1 병렬 -> (WS2, WS4, WS6 병렬) -> WS3. WS5는 WS1.1 뒤에 시작하고(인코더 경로가 필요), WS2-WS4와
병렬로 진행한다. WS7은 WS3과 WS5가 롤아웃을 낸 뒤에 한다. WS8은 마지막이다.

## 리뷰 포인트

- 서서 닿기에 너무 낮거나 높은 테이블: stance 샘플러는 쪼그려 앉는 후보를 내거나 stance 없음을 돌려줘야 한다.
  조작 단계에서야 실패하는 stance를 내면 안 된다(WS4 게이트가 이 경우를 센다).
- xy 오차는 작지만 yaw 오차가 있는 도착: 도착 확인은 xy 허용 범위를 믿지 말고, 도착한 자세에서 도달과 시야를 다시
  확인해야 한다(WS5.4 테스트, yaw 오프셋 10-15도).
- 왼손 잡기나 양손 잡기인 소스 데모: 주석의 서브태스크/팔 역할이 IK와 Dex3 재생에 쓸 손을 정해야 한다(WS2/WS3
  테스트, 왼손 데모).
- SONIC의 팔꿈치 회전각이 IK와 다른 경우: 성공 판정은 IK 목표가 아니라 시뮬레이션의 손바닥과 물체로 해야 한다(WS3
  테스트: IK로는 닿지만 3 cm 안에서 추종되지 않는 목표는 추종 실패로 보고).
- AutoData 자체 성공 판정은 통과하지만, 물체가 안정되게 잡히지 않고 손가락 위에 얹혀 있거나 테이블 위로 밀려가는
  경우: 물리적 유지 확인만 인정한다(WS3 테스트: 밀렸지만 들리지 않은 물체는 실패, 라벨 "grasp").
- 운동학적 끝 자세는 괜찮지만 SONIC이 발 미끄러짐이나 넘어짐으로 실행하는 Kimodo 클립: 물리 도착이 결정한다.
  넘어짐은 조용히 버리지 않고 라벨을 단다(WS5 게이트가 보고).

## 자원과 위험

- GPU: Arena 렌더링 + 물리는 워크스테이션 RTX 3060(12월부터 RTX 5080). AutoData의 최소 사양이 VRAM 16 GB라서 큰
  생성 실행은 5080을 기다린다. Llama-3-8B 텍스트 인코더(~16 GB)를 쓰는 Kimodo/ARDY는 H100 컨테이너에서 돌린다
  (허용된 GPU만, 먼저 물어볼 것). cuRobo는 CUDA GPU가 필요하다.
- 위험:
  - 잡기 규모에서의 SONIC 추종 오차(WS1.3, WS3);
  - Dex3 물리 잡기는 weld보다 덜 안정적이므로, 생성 수율이 MoMaGen의 63 %보다 낮을 수 있음(WS1.4, WS3);
  - AutoData 0.1.0은 새 버전이고, G1 경로가 SONIC이 아니라 포즈 액션을 씀(WS0에서 결합 방식 확인);
  - planner와 Kimodo 동작이 몇 cm 안에서 멈추지 못할 수 있음(WS5.4 재계획);
  - 렌더링 장면의 sim-to-real 격차(WS7 DR, 나중에 공동 학습);
  - MoMaGen의 OmniGibson 결합이 로봇 파일보다 큼(WS4 이식 작업량).

## 다음 단계

1. D1 결정 완료(A, 2026-11-26).
2. WS0 + WS1 태스크 단위 플랜 작성(첫 산출물: 우리 컨테이너에서 도는 AutoData G1 예제, 그리고 parity 게이트가 있는
   인코더-인-루프 실행기).
