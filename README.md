# 건설현장 추락사고 AI 감지 시스템

## 개요
건설 현장에 카메라를 설치하고, AI로 **안전모/안전대 미착용**, **추락 동작**, **쓰러진 작업자**를 실시간 감지하여 사고를 예방하는 시스템.

## Demo

### 정상 자세 (Standing) - NORMAL
![Standing](docs/pose_standing.png)
*YOLOv8-Pose로 관절 17개 실시간 추적 (17.8 FPS, Jetson Orin Nano)*

### 쓰러짐 감지 (Fallen) - WARNING
![Fallen Warning](docs/pose_fallen_warning.png)
*수평 자세 감지 → WARNING 알림 표시 (14.8 FPS)*

---

## 연관 프로젝트
- [[Jetson-Zybo-AI카메라-통합프로젝트]] — Jetson Orin Nano YOLOv8 환경 (구축 완료)
- [[멀티보드-카메라-스트리밍-시스템]] — 원격 모니터링 + Tailscale (구축 완료)

---

## 감지 대상

| 감지 대상 | AI 모델 | 우선순위 |
|----------|---------|---------|
| 안전모 미착용 | YOLOv8 객체탐지 (커스텀 학습) | 높음 |
| 안전대(하네스) 미착용 | YOLOv8 객체탐지 (커스텀 학습) | 높음 |
| 추락 동작 감지 | YOLOv8-Pose (포즈 추정) | 높음 |
| 쓰러진 작업자 | YOLOv8-Pose + 시간 분석 | 중간 |
| 위험구역 침입 | YOLOv8 + 영역 설정 | 중간 |
| 안전조끼 미착용 | YOLOv8 객체탐지 | 낮음 |

---

## AI 모델 구성

### 모델 조합
```
1차: YOLOv8n (객체탐지) — 안전모, 안전대, 작업자 탐지
2차: YOLOv8n-Pose (포즈추정) — 관절 17개 추적, 추락/낙상 자세 판별
3차: DeepSORT (추적) — 작업자별 ID 부여, 이동 경로 추적
```

### 추락 판단 로직
```python
# 포즈 추정으로 추락 감지
if 머리_y좌표가 급격히 하강 (속도 > 임계값):
    → 추락 경고

if 사람이 수평 자세 (머리와 발 높이 비슷) + 일정 시간 유지:
    → 쓰러짐 감지 → 긴급 알림
```

### 필요한 데이터셋

| 데이터셋 | 용도 | 출처 |
|---------|------|------|
| Safety Helmet Dataset | 안전모 탐지 | Roboflow, Kaggle |
| Construction Safety Dataset | 안전대, 조끼 등 | Roboflow |
| COCO-Pose | 포즈 추정 (사전학습) | ultralytics 기본 제공 |

---

## 적합한 보드

| 보드 | AI 성능 | YOLOv8n FPS | 적합도 | 비고 |
|------|--------|------------|--------|------|
| **Jetson Orin Nano (보유)** | ~20 TOPS | ~24 fps | 최적 | TensorRT, 이미 세팅 완료 |
| Jetson Orin NX | 100 TOPS | ~60 fps | 더 좋음 | 다중 카메라 처리 |
| Jetson AGX Orin | 275 TOPS | ~100+ fps | 최고 | 비쌈 (~$1000+) |
| RPi 5 + Hailo-8 | 13 TOPS | ~40 fps | 가능 | 공식 지원 |
| Orange Pi 5 | 6 TOPS | ~15-20 fps | 가능 | 가성비 |

### 추천: Jetson Orin Nano (이미 보유)

현재 보유 장비로 바로 시작 가능:
- Jetson Orin Nano 4GB — YOLOv8 TensorRT 환경 완료
- IMX219 카메라 — 연결 + 테스트 완료
- Tailscale — 원격 모니터링 완료
- 스트리밍 서버 — 멀티스레드 완료

---

## 시스템 아키텍처

```
건설 현장                              관리자
┌──────────────────────┐           ┌──────────────────┐
│ IMX219 카메라         │           │ PC / 휴대폰       │
│       ↓              │           │                  │
│ Jetson Orin Nano     │           │ 통합 뷰어         │
│ ├─ YOLOv8n (안전모)   │──Tailscale──→ 실시간 영상     │
│ ├─ YOLOv8-Pose (추락) │           │ 알림 수신         │
│ ├─ DeepSORT (추적)    │           │ 사고 기록 확인     │
│ └─ 알림 전송          │           │                  │
└──────────────────────┘           └──────────────────┘
```

---

## 알림 시스템 구상

| 알림 방법 | 설명 | 난이도 |
|----------|------|--------|
| 웹 대시보드 경고 | 통합 뷰어에 빨간 경고 표시 | 쉬움 |
| 소리 알림 | 보드 스피커에서 경고음 | 쉬움 |
| 텔레그램 봇 | 감지 시 사진 + 메시지 전송 | 중간 |
| 푸시 알림 (앱) | 모바일 알림 | 어려움 |

---

## 개발 순서

### Phase 1: 포즈 추정 기반 추락 감지
1. YOLOv8n-Pose TensorRT 엔진 빌드
2. 추락 판단 로직 개발 (관절 좌표 분석)
3. 실시간 스트리밍에 추락 경고 오버레이
4. 테스트 (추락 시뮬레이션)

### Phase 2: 안전모/안전대 탐지
1. Roboflow/Kaggle에서 데이터셋 수집
2. YOLOv8n 커스텀 학습 (PC 또는 Colab)
3. TensorRT 엔진 변환 → Jetson 배포
4. Phase 1과 통합

### Phase 3: 알림 + 기록
1. 감지 이벤트 로깅 (시간, 유형, 스크린샷)
2. 텔레그램 봇 알림
3. 웹 대시보드에 사고 기록 표시

### Phase 4: 현장 배포
1. 방수/방진 케이스
2. PoE 카메라 또는 외부 전원
3. 다중 카메라 지원
4. 야간 적외선 카메라

---

## 참고 논문/자료

- YOLOv8 PPE Detection + Edge Device: https://ascelibrary.com/doi/10.1061/JCEMD4.COENG-14985
- YOLOv8-CGS 안전모 탐지 모델: https://pmc.ncbi.nlm.nih.gov/articles/PMC12091821/
- 안전모+안전대 딥러닝 탐지: https://link.springer.com/article/10.1007/s11760-025-05076-6
- 위험 상황 감지 특허 (한국): https://patents.google.com/patent/KR20190036315A/ko

---

## 현재 상태
Phase 1 포즈 추정 기반 추락 감지 프로토타입 완료.
- YOLOv8n-Pose TensorRT INT8 엔진 빌드 완료
- 추락/쓰러짐 판단 로직 구현 완료
- 실시간 웹 스트리밍 + 경고 표시 동작 확인

---

*최종 업데이트: 2026-03-29*
