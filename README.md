# Task Progress GUI

> [!TIP]
> **🤖 AI로 바로 설치하기 — [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 도구에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 환경을 판단해 설치부터 실행 확인까지 스스로 합니다.
>
> ```
> https://github.com/Seungtae451/task_progress_gui/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**로봇 작업 영상을 보고 "지금 몇 % 했는지(task progression)"와 "성공했는지"를 로컬 비전-언어 모델로 판단하는 브라우저 도구입니다.**
제로샷으로 바로 써 보고, 내 데이터셋에 성공/실패 라벨을 달아 LoRA 로 튜닝하면 우리 작업에 맞게 정확해집니다. RTX PRO 6000 (96 GB) 한 장 기준입니다.

> "pick_place 데이터셋 200개 에피소드에서 실패한 것을 자동으로 골라내고, 정책 평가 영상의 진행도를 숫자로 보고 싶어."
>
> → 라벨 탭에서 **라벨 없는 에피소드 모두 성공**을 누르고 실패한 것만 고쳐 최종 진행도를 적습니다.
> 학습 탭에서 **학습 시작** → 예측 탭에서 만든 어댑터로 **검증 세트 평가** → 작업 탭에서 MAE·성공 정확도를 확인합니다.

![LeRobot v2.1 / v3](https://img.shields.io/badge/LeRobot-v2.1_%7C_v3-ffcc4d) ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab) ![offline install](https://img.shields.io/badge/install-offline-2ea44f) ![RTX PRO 6000](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB-76b900)

![화면](docs/screen.png)

---

## 무엇을 해 주나요

| | |
|---|---|
| 🎯 **진행도 + 성공 판정** | 에피소드에서 고른 프레임을 모델에 보여 주고, 프레임마다 진행도(0~100 %)와 마지막 순간의 성공 여부를 JSON 으로 받습니다. 정답 곡선과 겹쳐 그려 바로 비교합니다. |
| ⚡ **제로샷 바로 사용** | `models/` 에 Qwen3.8-27B · Qwen3.5-9B · Gemma 4 31B 같은 로컬 모델을 넣으면 학습 없이 바로 예측합니다. |
| 🔧 **LoRA 튜닝** | 성공/실패와 최종 진행도만 표시하면 학습 데이터가 자동으로 만들어집니다. 96 GB 한 장에서 27B bf16 LoRA, 메모리가 부족하면 QLoRA. |
| 🧩 **단계 라벨 재사용** | [subtask_labeling_gui](https://github.com/Seungtae451/subtask_labeling_gui) 로 단 단계(reach → grasp → place) 라벨이 있으면 그것으로 더 정확한 정답 진행도를 계산합니다. |
| ⏱️ **실시간 모드** | 로봇이 일하는 중처럼 "그 시점까지의 영상"만 보고 판단하는 방식으로도 평가할 수 있습니다 (모니터링·조기 종료용). |
| 📊 **평가 지표** | 진행도 MAE, 최종 진행도 오차, 시간순 상관(VOC), 성공 정확도·정밀도·재현율을 학습/검증 세트별로 보여 줍니다. |
| 🔒 **완전 오프라인** | `127.0.0.1` 에서만 열리고 실행 중 외부로 요청을 보내지 않습니다. 데이터셋에는 `meta/progress_labels.json` 하나만 씁니다. |

## 설치와 실행

```bash
git clone https://github.com/Seungtae451/task_progress_gui.git && cd task_progress_gui
bash scripts/setup.sh          # GUI 패키지·모델 패키지는 리포 안 wheels/ 에서 오프라인 설치, PyTorch 는 PyPI/사내 미러
bash scripts/run_gui.sh        # http://127.0.0.1:7900/
```

- 사내 PyPI 미러: `PYPI_MIRROR=https://<미러>/simple bash scripts/setup.sh`, 사내 인증서: `SSL_CERT_FILE=/path/ca.pem`
- 모델 받기 (Hugging Face 가 되는 곳에서): `bash scripts/download_models.sh` (기본 Qwen3.8-27B) → `models/` 폴더를 서버로 복사
- 원격 GPU 서버: 서버에서 `bash scripts/run_gui.sh --no-browser`, 내 PC 에서 `ssh -N -L 7900:127.0.0.1:7900 <사용자>@<서버>` 후 `http://localhost:7900/`
- GPU 없이 화면만 시험: `bash scripts/run_gui.sh --demo` (가짜 모델이 목록에 생김)

## 추천 모델 (2026년 12월 기준)

| 모델 | 크기 | 용도 |
|---|---|---|
| `Qwen/Qwen3.8-27B` | 27B dense, 영상 지원, Apache 2.0 | 기본. 제로샷 품질 우선, 96 GB 에서 bf16 LoRA 가능 |
| `Qwen/Qwen3.5-9B` | 9B | 빠른 실험, 여러 번 튜닝해 볼 때 |
| `google/gemma-4-31B-it` | 31B dense | 비교용 (라이선스 동의 필요) |

## 문서

- 📘 [사용자 매뉴얼](docs/MANUAL.md): 설치, 모델 준비, 라벨 달기, 예측·평가, 학습, 문제 해결
- 🤖 [AGENTS.md](AGENTS.md): AI 에이전트용 설치·실행 지침
- 🧩 [DESIGN.md](DESIGN.md): 설계 결정과 남은 위험 (개발자용)
