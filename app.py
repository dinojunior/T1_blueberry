# T1 블루베리 수확 시기 판정 데모 (Streamlit)
# 최종 모델 B(E04: YOLOv8n 전체 미세조정, 입력 1536px)의 best.pt로 사진을 실제로 예측한다.
# 개수·익은 비율은 노트북 [11] evaluate, [18-3]과 같은 방식으로 센다:
#   긴 변 2048px로 줄인 사진 → conf 0.05로 한 번 예측(NMS iou 0.5, 최대 1000개) → 신뢰도 기준(기본 0.25, E04가 검증에서 고른 값) 이상만 센다
# 실행: streamlit run app.py   (가중치 경로는 왼쪽 사이드바에서 바꿀 수 있다)
import io
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

DEFAULT_WEIGHTS = os.environ.get('T1_WEIGHTS', 'best.pt')   # Colab이면 /content/drive/MyDrive/T1_blueberry/runs/E04/weights/best.pt
IMGSZ, NMS_IOU, MAX_DET, BASE_CONF, PREP_MAX = 1536, 0.5, 1000, 0.05, 2048
E04_CONF = 0.25                                               # 노트북 결과 표의 E04 conf
CLASS_NAMES = {0: 'Unblue(안 익음)', 1: 'Blue(익음)'}
BOX_COLORS = {1: (30, 90, 255), 0: (40, 200, 40)}           # 노트북 [9]와 같은 색: 파랑 = 익음, 초록 = 안 익음
STAGES = [(0.75, '75% 이상: 첫 기계 수확 시기', '#23305e'),
          (0.25, '25% 이상: 첫 손 수확 시기', '#2f4aa8'),
          (0.0, '25% 미만: 아직 이르다', '#3f8f4a')]          # MSU Extension 기준 (보고서 참고문헌 [4])

st.set_page_config(page_title='블루베리 수확 시기 판정', layout='wide')


def stage_of(ratio):
    for th, text, color in STAGES:
        if ratio >= th:
            return text, color


@st.cache_resource(show_spinner='모델을 불러오는 중…')
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def prep_image(data):
    # 노트북 [7]처럼 사진 방향(EXIF)을 바로잡고 긴 변을 2048px로 줄인다
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    s = PREP_MAX / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im


@st.cache_data(show_spinner=False, max_entries=64)
def predict(weights, data):
    # 낮은 기준(0.05)으로 한 번만 예측해 두고, 신뢰도 기준을 바꾸면 다시 예측하지 않고 다시 센다
    im = prep_image(data)
    r = load_model(weights).predict(im, imgsz=IMGSZ, conf=BASE_CONF, iou=NMS_IOU, max_det=MAX_DET, verbose=False)[0]
    return (r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy(),
            float(r.speed.get('inference', np.nan)))


def read_gt(label_file):
    # 선택: YOLO 형식 라벨(.txt: 클래스 cx cy w h). 개수와 익은 비율만 비교한다
    if label_file is None:
        return None
    cls = [int(float(line.split()[0])) for line in label_file.getvalue().decode().splitlines() if line.strip()]
    n, b = len(cls), sum(c == 1 for c in cls)
    return dict(n=n, b=b, ratio=b / max(n, 1))


def draw(im, cls, xyxy):
    im = im.copy(); d = ImageDraw.Draw(im); lw = max(2, round(max(im.size) / 700))
    for c, (x1, y1, x2, y2) in zip(cls, xyxy):
        d.rectangle([x1, y1, x2, y2], outline=BOX_COLORS.get(int(c), (255, 0, 0)), width=lw)
    return im


def gauge_html(ratio, gt_ratio=None):
    mk = lambda r, label, color, top: (f'<div style="position:absolute;left:{100 * r:.1f}%;top:{top}px;transform:translateX(-50%);'
                                       f'font-size:13px;font-weight:700;color:{color};white-space:nowrap">{label}</div>')
    gt = mk(gt_ratio, f'▲ 정답 {100 * gt_ratio:.1f}%', '#3f8f4a', 40) if gt_ratio is not None else ''
    return ('<div style="position:relative;height:66px;margin:6px 8px 0">'
            '<div style="position:absolute;top:22px;left:0;right:0;height:12px;border-radius:6px;'
            'background:linear-gradient(90deg,#7fbf6a 0 25%,#7f8fd6 25% 75%,#23305e 75%)"></div>'
            '<div style="position:absolute;left:25%;top:14px;height:28px;border-left:2px dashed #555"></div>'
            '<div style="position:absolute;left:75%;top:14px;height:28px;border-left:2px dashed #555"></div>'
            + mk(ratio, f'▼ 모델 {100 * ratio:.1f}%', '#2f4aa8', 0) + gt + '</div>'
            '<div style="position:relative;height:18px;font-size:12px;color:#777;margin:0 8px">'
            '<span style="position:absolute;left:0">0%</span>'
            '<span style="position:absolute;left:25%;transform:translateX(-50%)">25% 첫 손 수확</span>'
            '<span style="position:absolute;left:75%;transform:translateX(-50%)">75% 첫 기계 수확</span>'
            '<span style="position:absolute;right:0">100%</span></div>')


# ---------------- 사이드바 ----------------
st.sidebar.header('설정')
weights = st.sidebar.text_input('가중치(best.pt) 경로', DEFAULT_WEIGHTS)
conf = st.sidebar.slider('신뢰도 기준(conf)', 0.05, 0.70, E04_CONF, 0.05,
                         help='E04가 검증 개수 MAE로 고른 값은 0.25입니다. 바꾸면 다시 예측하지 않고 다시 셉니다.')
st.sidebar.caption(f'입력 {IMGSZ}px · NMS iou {NMS_IOU} · 사진당 최대 {MAX_DET}개 · 노트북 [11]·[18-3]과 같은 방식')
st.sidebar.markdown('**박스 색**: 파랑 = 익음(Blue), 초록 = 안 익음(Unblue)')

st.title('블루베리 수확 시기 판정')
st.caption('T1 · 최종 모델 B(E04: YOLOv8n 전체 미세조정, 입력 1536px) · 나무 사진을 넣으면 열매 수, 익은 비율, 수확 시기를 판정합니다')

if not os.path.exists(weights):
    st.error(f'가중치 파일을 찾을 수 없습니다: {weights}\n\n'
             '노트북의 runs/E04/weights/best.pt를 이 앱과 같은 폴더에 두거나, 왼쪽에 경로를 입력하세요.')
    st.stop()

files = st.file_uploader('블루베리 나무 사진 (여러 장 가능)', type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
labels = st.file_uploader('(선택) 같은 이름의 정답 라벨 .txt (YOLO 형식) — 넣으면 정답과 비교', type=['txt'],
                          accept_multiple_files=True)
gt_by_stem = {os.path.splitext(f.name)[0]: f for f in (labels or [])}

if not files:
    st.info('사진을 올리면 예측을 시작합니다. 시연에서는 성공 사례 1장, 실패 사례 1장을 차례로 올리면 됩니다.')
    st.stop()

rows = []
for f in files:
    data = f.getvalue()
    with st.spinner(f'{f.name} 예측 중…'):
        cls_all, cf_all, xy_all, ms = predict(weights, data)
    keep = cf_all >= conf
    cls, xyxy = cls_all[keep], xy_all[keep]
    n, b = len(cls), int((cls == 1).sum())
    ratio = b / max(n, 1)
    stage, color = stage_of(ratio)
    gt = read_gt(gt_by_stem.get(os.path.splitext(f.name)[0]))

    st.divider()
    left, right = st.columns([1.4, 1])
    with left:
        st.image(draw(prep_image(data), cls, xyxy), caption=f'{f.name} — 모델 출력 (박스 {n}개)', width='stretch')
    with right:
        st.markdown(f'<span style="background:{color};color:#fff;font-weight:700;padding:6px 12px;border-radius:999px">'
                    f'{stage}</span>', unsafe_allow_html=True)
        st.metric('익은 비율', f'{100 * ratio:.1f}%')
        c1, c2, c3 = st.columns(3)
        c1.metric('전체 열매', n); c2.metric('익음', b); c3.metric('안 익음', n - b)
        st.markdown(gauge_html(ratio, gt['ratio'] if gt else None), unsafe_allow_html=True)
        if gt:
            gstage = stage_of(gt['ratio'])[0]
            st.table(pd.DataFrame({'모델': [str(n), str(b), f'{100 * ratio:.1f}%', stage],
                                   '정답': [str(gt['n']), str(gt['b']), f"{100 * gt['ratio']:.1f}%", gstage]},
                                  index=['전체 열매', '익은 열매', '익은 비율', '수확 시기']))
            if gstage == stage:
                st.success(f"판정 일치 · 개수 오차 {n - gt['n']:+d}개 · 익은 비율 오차 {100 * (ratio - gt['ratio']):+.1f}%p")
            else:
                st.error(f"판정 불일치 · 개수 오차 {n - gt['n']:+d}개 · 익은 비율 오차 {100 * (ratio - gt['ratio']):+.1f}%p")
        st.caption(f'신뢰도 기준 {conf:.2f} · 추론 {ms:.0f} ms')
    rows.append(dict(사진=f.name, 전체=n, 익음=b, 안익음=n - b, 익은비율=round(100 * ratio, 1), 판정=stage,
                     정답전체=gt['n'] if gt else None, 정답익은비율=round(100 * gt['ratio'], 1) if gt else None))

if len(rows) > 1:
    st.divider()
    st.subheader('여러 장 요약')
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
