# 블루베리 나무 사진에서 익은 열매 검출과 수확 시기 판정

딥러닝 응용 팀 프로젝트(2026-2학기) **T1** · 진호영(팀장, 모델·실험) · 서지윤(데이터·평가·분석)

블루베리 나무 사진 한 장에서 열매마다 **익음(Blue) / 안 익음(Unblue)** 을 검출해 **열매 수**와 **익은 비율(%)** 을 내고,
이를 바탕으로 **수확 시기**를 판정합니다. 미시간주립대 Extension에 따르면 열매의 약 25%가 익을 때 첫 손 수확,
75%일 때 첫 기계 수확을 하는 경우가 많습니다.

| 익은 비율 | 판정 |
|---|---|
| 25% 미만 | 아직 이르다 |
| 25% 이상 | 첫 손 수확 시기 |
| 75% 이상 | 첫 기계 수확 시기 |

## 결과 요약

최종 모델(팀 모델 B, **E04**)은 COCO로 사전 학습한 YOLOv8n을 전체 미세조정하고 입력을 1536px로 키운 모델입니다.
시험 사진 20장은 모든 설정을 정한 뒤 한 번만 평가했습니다.

| 실험 | 내용 | 검증 mAP50 | 검증 개수 MAE | 검증 익은 비율 오차 | 시험 mAP50 | 시험 개수 MAE | 시험 익은 비율 오차 |
|---|---|---|---|---|---|---|---|
| E00 | 0번 기준(학습 데이터 평균으로 예측) | 0 | 68.65 | 12.74%p | 0 | 77.15 | 18.17%p |
| E01 | 기준선 A(제안서): Detect 헤드만 학습, 60에폭 | 0.611 | 13.95 | 6.29%p | 0.542 | 27.25 | 7.77%p |
| E01_150 | 기준선 A(비교 기준): 150에폭 | 0.647 | 13.25 | 5.36%p | 0.583 | 21.35 | 8.26%p |
| **E04** | **팀 모델 B: 전체 미세조정 + 입력 1536px** | **0.893** | **6.70** | **4.05%p** | **0.869** | **8.10** | **3.46%p** |

- **성공 기준 달성:** 시험 20장에서 제안서의 성공 기준 세 가지(mAP50 ≥ 0.70, 개수 MAE ≤ 10개, 익은 비율 오차 ≤ 4%p)를 모두 넘었습니다.
- **수확 시기 판정:** 시험 20장 중 18장이 정답과 같았습니다. 틀린 2장은 정답 25.7%·26.5%를 21.4%·23.8%로 본 경계 사례입니다.
- **시드 반복(검증, 시드 3개 평균 ± 표준편차):**
  - 기준선 A: mAP50 0.644 ± 0.005, 개수 MAE 12.70 ± 0.64, 익은 비율 오차 5.79 ± 0.74%p
  - E04: mAP50 0.889 ± 0.004, 개수 MAE 7.43 ± 0.81, 익은 비율 오차 3.81 ± 0.36%p

<details>
<summary>한 번에 하나씩 바꾼 비교 실험 (검증 20장)</summary>

| 실험 | 바꾼 것 (비교 대상) | mAP50 | 개수 MAE | 익은 비율 오차 | 학습 시간 |
|---|---|---|---|---|---|
| E02 | 전체 미세조정 (E01_150) | 0.841 | 8.25 | 4.17%p | 7.4분 |
| E03 | P2 검출 헤드 추가 (E02) | 0.837 | 8.75 | 3.89%p | 23.9분 |
| E04 | 입력 1024 → 1536px (E02) | 0.893 | 6.70 | 4.05%p | 16.2분 |
| E07 | P2 헤드의 COCO 초기화를 고침 (E03) | 0.846 | 9.80 | 4.51%p | 21.8분 |
| E08 | 작은 열매 손실 가중 (E04) | 0.891 | 6.75 | 2.96%p | 23.1분 |
| E05 | 학습 사진 100 → 50장 (E04) | 0.833 | 10.75 | 6.38%p | 11.2분 |
| E06 | 학습 사진 100 → 25장 (E04) | 학습 실패(34에폭에 조기 종료) | — | — | 2.4분 |

- 학습 시간은 Colab T4 GPU 기준입니다.
- E07·E08·E05·E06은 결과를 본 뒤 추가한 분석 실험이라 최종 모델 후보에서 뺐습니다.

</details>

## 저장소 구성

```
T1_code.ipynb       # 전체 실험 노트북 (데이터 내려받기 → 학습 → 평가 → 결과 표)
app.py              # Streamlit 데모: 사진을 올리면 E04로 예측해 열매 수·익은 비율·수확 시기를 보여 줌
requirements.txt    # 데모 실행용 패키지
best.pt             # (선택) E04 가중치. 없으면 아래 "가중치" 참고
```

데이터 파일은 라이선스(CC BY-NC 4.0)에 따라 저장소에 넣지 않습니다. 노트북이 Zenodo에서 직접 내려받습니다.

## 노트북 실행 (Google Colab)

1. Colab에서 `T1_code.ipynb`를 열고 **런타임 → 런타임 유형 변경 → T4 GPU**를 고릅니다.
2. 맨 위 **[0] 설정 셀**을 확인합니다.

   | 설정 | 값 |
   |---|---|
   | `SMOKE` | `False` |
   | `FINAL_B` | `'E04'` |
   | 실험별 `RUN` | 돌릴 실험만 `True` |

   처음 실행할 때는 `SMOKE = True`로 한 번 끝까지 돌려 오류가 없는지 확인하는 것을 권합니다.
3. **런타임 → 모두 실행**을 누릅니다.
   - **Google Drive 연결:** 체크포인트·그림·기록이 `MyDrive/T1_blueberry/`에 저장됩니다.
   - **끊긴 학습:** 이어서 학습합니다.
   - **끝난 학습:** 다시 학습하지 않고 저장된 가중치를 씁니다.
4. 노트북 **마지막 셀 [20]** 에 모든 실험의 결과 표가 나옵니다.

| 단계 | 셀 | 걸리는 시간 (T4) |
|---|---|---|
| 설치, 데이터 내려받기·MD5 확인·전처리·분할 | [1]~[10] | 약 4분 |
| 학습 (실험 1회) | [13]~[15-6] | 3.7분(E01) ~ 23.9분(E03). E01~E08 합계 약 1시간 46분(시드 반복·E05·E06 제외) |
| 분석, 시험 평가, 부트스트랩, 결과 표 | [16]~[20] | 약 5분 |

재현에 필요한 값은 모두 노트북 안에 고정돼 있습니다.
- 시드 42
- ultralytics 8.4.216
- 사진 단위 분할 100 / 20 / 20장, 익은 비율 5구간 층화 (`split_manifest.csv`)

## Streamlit 데모

E04 가중치(`best.pt`)로 사진을 실제로 예측합니다. 노트북 [18-3]과 같은 방식으로 셉니다.
- **전처리:** 사진 방향을 바로잡고 긴 변을 2048px로 줄입니다.
- **예측 설정:** 입력 1536px, NMS iou 0.5, 신뢰도 기준 0.25(E04가 검증에서 고른 값)
- **정답 비교:** 같은 이름의 YOLO 라벨 `.txt`를 함께 올리면 정답과 비교해 판정이 맞았는지 보여 줍니다.

**내 컴퓨터에서 실행할 때**

```bash
pip install -r requirements.txt
# best.pt를 app.py와 같은 폴더에 둔다 (또는 환경 변수 T1_WEIGHTS에 경로 지정)
streamlit run app.py
```

**Colab에서 실행할 때** (가중치가 Drive에 있을 때)

```python
!pip -q install streamlit
!wget -q -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x cloudflared
import os, subprocess
os.environ['T1_WEIGHTS'] = '/content/drive/MyDrive/T1_blueberry/runs/E04/weights/best.pt'
subprocess.Popen(['streamlit', 'run', '/content/app.py', '--server.port', '8501', '--server.headless', 'true'])
!./cloudflared tunnel --url http://localhost:8501   # 출력되는 https://….trycloudflare.com 주소로 접속
```

### 가중치

노트북으로 학습하면 `MyDrive/T1_blueberry/runs/E04/weights/best.pt`에 저장됩니다(약 6MB). `E04_s1`, `E04_s2`는 시드 반복용 학습이고, 최종 모델은 `E04` 폴더의 `best.pt`입니다.

## 데이터

**BlueberryDCM** (Lu, 2024, Zenodo, [doi:10.5281/zenodo.14002517](https://doi.org/10.5281/zenodo.14002517), **CC BY-NC 4.0**)

- **사진:** 블루베리 나무 사진 140장. 2022년 시즌에 미시시피 134장, 미시간 6장을 찍었습니다.
- **박스:** 17,955개. 원 라벨 4종(Blue/Unblue × 보임/가려짐)을 Blue / Unblue 2종으로 합쳐 썼습니다.
- **분할:** 사진 단위로 학습 100장, 검증 20장, 시험 20장입니다.

| 묶음 | 사진 | 열매 | Blue | Unblue |
|---|---|---|---|---|
| 학습 | 100 | 13,891 | 5,481 | 8,410 |
| 검증 | 20 | 2,038 | 567 | 1,471 |
| 시험 | 20 | 2,026 | 926 | 1,100 |

## 한계

- **평가 규모:** 검증·시험이 20장씩이라 작은 차이는 우연과 구분하기 어렵습니다. 보고서에는 사진 단위 부트스트랩 95% 구간과 시드 반복을 함께 적었습니다.
- **데이터 분포:** 학습 사진이 대부분 미시시피 한 지역의 사진입니다. 다른 품종·지역·촬영 거리(드론, 먼 거리)에서는 성능을 알 수 없습니다.
- **열매 수의 의미:** 사진이 나무의 한쪽 면만 담으므로 나무 전체의 열매 수가 아닙니다. 놓친 열매와 오검출이 상쇄돼 개수만 맞는 경우도 있습니다.
- **쓰임새:** 수확량 보증이나 보험·거래 가격 산정에 그대로 쓰면 안 됩니다. 사람이 수확 시기를 판단할 때 참고하는 보조 도구입니다.

## 참고 자료

1. Lu, Y. (2024). *BlueberryDCM: A Canopy Image Dataset for Detection, Counting, and Maturity Assessment of Blueberries*. Zenodo. https://doi.org/10.5281/zenodo.14002517
2. Deng, B., & Lu, Y. (2024). Detection, counting, and maturity assessment of blueberries in canopy images using YOLOv8 and YOLOv9. *Smart Agricultural Technology*, 9, 100620. https://doi.org/10.1016/j.atech.2024.100620
3. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
4. Michigan State University Extension. *Growth Stages (Blueberries)*. https://www.canr.msu.edu/blueberries/growing_blueberries/growth-stages
5. Wang, J., Xu, C., Yang, W., & Yu, L. (2021). A Normalized Gaussian Wasserstein Distance for Tiny Object Detection. arXiv:2110.13389

## 라이선스 참고

- **Ultralytics:** AGPL-3.0입니다. 이 코드로 만든 모델을 서비스로 공개하면 소스 코드 공개 의무가 생깁니다.
- **BlueberryDCM:** CC BY-NC 4.0입니다. 비상업 용도로만 쓸 수 있고 출처를 밝혀야 합니다. 이 데이터로 학습한 가중치(`best.pt`)도 같은 조건으로 공유합니다.
