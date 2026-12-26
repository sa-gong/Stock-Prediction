#!/usr/bin/env python
# coding: utf-8

import numpy as np
import streamlit as st
from datetime import date
import yfinance as yf
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
from plotly import graph_objs as go
from plotly.subplots import make_subplots

# 학습 시작일 선택 버튼 (초장기 / 장기 / 중기 / 최근 사이클 비교)
start_options = {
    '1998년부터 (닷컴·리만 포함 초장기)': '1998-01-01',
    '2016년부터 (장기 10년+)': '2016-01-01',
    '2021년부터 (중기 5년+)': '2021-01-01',
    '2023년부터 (최근 AI·반도체 사이클)': '2023-01-01'
}
selected_period = st.radio('학습 기간(시작일) 선택:', list(start_options.keys()), horizontal=True)
Start_date = start_options[selected_period]
today = date.today().strftime("%Y-%m-%d")

st.title('Stock App (한·미 주가 예측)')

# 1. 드롭다운 목록 정의 (맨 위 종목이 기본 선택됨)
company_to_symbol = {
    '삼성전자': '005930.KS',
    'SK하이닉스': '000660.KS',
    '삼성전기': '009150.KS',
    '한미반도체': '042700.KS',
    'LS일렉트릭': '010120.KS',
    '두산에너빌리티': '034020.KS',
    '파두': '440110.KQ',
    '에스티아이': '039440.KQ',
    '티에스이': '131290.KQ',
    'Nvidia': 'NVDA',
    'Micron': 'MU',
    'SanDisk': 'SNDK',
    'Google': 'GOOG',
    'Apple': 'AAPL',
    'Microsoft': 'MSFT',
}

# 2. 드롭다운 + 직접 입력창 동시에 제공
selected_company = st.selectbox('종목 선택 (드롭다운)', list(company_to_symbol.keys()))
custom_ticker = st.text_input('직접 입력 (선택 사항 - 예: 005380.KS, TSLA)', '')

if custom_ticker.strip():
    selected_stock = custom_ticker.strip().upper()
else:
    selected_stock = company_to_symbol[selected_company]

n_years = st.slider('예측 기간 (년):', 1, 4)
period = n_years * 365

# 3. 주가 데이터 불러오기 (캐싱 적용으로 로딩 속도 개선 - 1시간 유지)
@st.cache_data(ttl=3600)
def load_data(ticker, start_date, end_date):
    data = yf.download(ticker, start_date, end_date, auto_adjust=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.reset_index(inplace=True)
    data = data[data['Close'] > 0].dropna(subset=['Close'])
    return data

# 호출 1: 메인 종목 데이터
data = load_data(selected_stock, Start_date, today)

# 데이터가 없을 경우 안내 메시지 출력 후 중단
if data.empty:
    st.error(f"'{selected_stock}' 종목의 데이터를 불러올 수 없습니다. 티커 코드를 확인해 주세요. (코스피: .KS / 코스닥: .KQ)")
    st.stop()

# ------------------------------------------------------------------
# 핵심 지표 요약 카드 (현재가, 등락률, 52주 최고/최저가, PER)
# ------------------------------------------------------------------
is_kr = selected_stock.endswith(('.KS', '.KQ'))
fmt = lambda v: f"{v:,.0f}원" if is_kr else f"${v:,.2f}"

# 현재가 및 전일 대비 등락률 계산
current_price = float(data['Close'].iloc[-1])
prev_price = float(data['Close'].iloc[-2]) if len(data) >= 2 else current_price
price_diff = current_price - prev_price
pct_change = (price_diff / prev_price * 100) if prev_price else 0.0

# 52주 최고/최저가 및 PER (yfinance Ticker.info)
ticker_info = {}
try:
    ticker_info = yf.Ticker(selected_stock).info
except Exception:
    pass

high_52w = ticker_info.get('fiftyTwoWeekHigh')
low_52w = ticker_info.get('fiftyTwoWeekLow')
per_val = ticker_info.get('trailingPE') or ticker_info.get('forwardPE')

# 모바일/PC에서 깔끔하게 보이는 4열 카드
st.subheader(f'핵심 지표 ({selected_stock})')
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="현재가 (최근 종가)",
        value=fmt(current_price),
        delta=f"{price_diff:+,.0f}원 ({pct_change:+.2f}%)" if is_kr else f"{price_diff:+,.2f}$ ({pct_change:+.2f}%)"
    )

with col2:
    if high_52w:
        from_high = (current_price - high_52w) / high_52w * 100
        st.metric(label="52주 최고가", value=fmt(high_52w), delta=f"고점 대비 {from_high:.1f}%")
    else:
        st.metric(label="52주 최고가", value="-")

with col3:
    if low_52w:
        from_low = (current_price - low_52w) / low_52w * 100
        st.metric(label="52주 최저가", value=fmt(low_52w), delta=f"저점 대비 {from_low:+.1f}%")
    else:
        st.metric(label="52주 최저가", value="-")

with col4:
    st.metric(
        label="PER (Trailing/Fwd)",
        value=f"{per_val:.2f}배" if isinstance(per_val, (int, float)) else "-"
    )
# ------------------------------------------------------------------

# Raw data 표시
st.subheader(f'Raw data ({selected_stock})')
st.write(data.tail())

# 이동평균선 및 거래량 20일선 계산
data['MA20'] = data['Close'].rolling(window=20).mean()    # 한국 단기(1개월)
data['MA50'] = data['Close'].rolling(window=50).mean()    # 미국 중기(수급)
data['MA120'] = data['Close'].rolling(window=120).mean()  # 한국 장기(6개월)
data['MA200'] = data['Close'].rolling(window=200).mean()  # 미국 장기(1년)
data['Vol_MA20'] = data['Volume'].rolling(window=20).mean()

# RSI(14일) 계산 (와일더 평활 이동평균 - 트레이딩뷰/증권사 표준 방식)
delta = data['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(com=13, min_periods=14).mean()
avg_loss = loss.ewm(com=13, min_periods=14).mean()
rs = avg_gain / avg_loss
data['RSI14'] = 100 - (100 / (1 + rs))

# 볼린저 밴드 계산 (20일선 기준 ±2 표준편차)
data['BB_STD'] = data['Close'].rolling(window=20).std()
data['BB_Upper'] = data['MA20'] + (data['BB_STD'] * 2)
data['BB_Lower'] = data['MA20'] - (data['BB_STD'] * 2)

# MACD 계산 (12일 EMA - 26일 EMA, 시그널 9일 EMA)
data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = data['EMA12'] - data['EMA26']
data['MACD_Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()
data['MACD_Hist'] = data['MACD'] - data['MACD_Signal']

def plot_raw_data():
    # 체크박스 3개를 나란히 배치 (모바일/PC 모두 깔끔)
    cb1, cb2, cb3 = st.columns(3)
    with cb1:
        use_log = st.checkbox("주가 차트 로그 스케일(Log)로 보기", value=False)
    with cb2:
        show_bb = st.checkbox("볼린저 밴드 표시 (20일, ±2σ)", value=False)
    with cb3:
        zoom_vol = st.checkbox("거래량 하단(1/3) 확대", value=False)

    # 4단 차트 생성 (주가 45%, 거래량 17%, RSI 18%, MACD 20%)
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.45, 0.17, 0.18, 0.20],
        subplot_titles=(
            "주가 및 이동평균선 (20·50·120·200일)",
            "거래량 및 20일 평균선",
            "RSI (14일) - 과매수(70) / 과매도(30)",
            "MACD (12·26·9) - 추세 전환 및 모멘텀"
        )
    )

    # [1단: 위쪽] 종가 및 주가 이동평균선
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="종가(Close)", line=dict(color='#1f77b4', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MA20'], name="20일선", line=dict(color='#ff7f0e', width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MA50'], name="50일선", line=dict(color='#2ca02c', width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MA120'], name="120일선", line=dict(color='#d62728', width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MA200'], name="200일선", line=dict(color='#9467bd', width=1.5)), row=1, col=1)

    # 볼린저 밴드 (체크 시에만 상단/하단 선 + 반투명 음영 표시)
    if show_bb:
        fig.add_trace(go.Scatter(
            x=data['Date'], y=data['BB_Upper'], name="BB 상단",
            line=dict(color='rgba(150, 150, 150, 0.8)', width=1, dash='dot')
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=data['Date'], y=data['BB_Lower'], name="BB 하단",
            line=dict(color='rgba(150, 150, 150, 0.8)', width=1, dash='dot'),
            fill='tonexty', fillcolor='rgba(150, 150, 150, 0.15)'
        ), row=1, col=1)

    # [2단: 거래량] 막대그래프 (미국식: 상승=녹색 / 하락=빨강) + 하늘색 20일 평균선
    colors = ['#26a69a' if close >= open_ else '#ef5350' for close, open_ in zip(data['Close'], data['Open'])]
    fig.add_trace(go.Bar(x=data['Date'], y=data['Volume'], name="거래량", marker_color=colors, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Vol_MA20'], name="거래량 20일선", line=dict(color='#00e5ff', width=1.8)), row=2, col=1)

    # [3단: RSI (14일)] 선 및 과매수(70)/과매도(30) 기준선
    fig.add_trace(go.Scatter(x=data['Date'], y=data['RSI14'], name="RSI(14)", line=dict(color='#ab47bc', width=1.6)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ef5350", line_width=1.2, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#26a69a", line_width=1.2, row=3, col=1)

    # [4단: MACD (12, 26, 9)] 히스토그램 + MACD선 + 시그널선
    hist_colors = ['#26a69a' if val >= 0 else '#ef5350' for val in data['MACD_Hist']]
    fig.add_trace(go.Bar(x=data['Date'], y=data['MACD_Hist'], name="MACD Hist", marker_color=hist_colors, showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MACD'], name="MACD(12,26)", line=dict(color='#00bcd4', width=1.5)), row=4, col=1)
    fig.add_trace(go.Scatter(x=data['Date'], y=data['MACD_Signal'], name="Signal(9)", line=dict(color='#ff9800', width=1.4)), row=4, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1, row=4, col=1)

    fig.update_layout(
        height=980,
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=False,
        xaxis3_rangeslider_visible=False,
        xaxis4_rangeslider_visible=True,  # 하단 기간 조절 슬라이더를 맨 아래(4단)로 이동
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1)
    )
    fig.update_yaxes(
        title_text="주가 (Log)" if use_log else "주가",
        type="log" if use_log else "linear",
        row=1, col=1
    )

    # 체크 시 현재 종목 최대 거래량의 하단 1/3 구간만 확대, 해제 시 전체 자동 맞춤
    if zoom_vol:
        vol_max = float(data['Volume'].max())
        fig.update_yaxes(title_text="거래량 (하단 1/3 확대)", range=[0, vol_max / 3], row=2, col=1)
    else:
        fig.update_yaxes(title_text="거래량", autorange=True, row=2, col=1)

    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)

    st.plotly_chart(fig)

plot_raw_data()

# --- MDD (최대 낙폭) 계산 및 시각화 ---
st.subheader('MDD (최대 낙폭: 전고점 대비 하락률)')

# 누적 최고가 및 낙폭(%) 계산
data['Cum_Max'] = data['Close'].cummax()
data['Drawdown'] = (data['Close'] / data['Cum_Max'] - 1) * 100

max_mdd = data['Drawdown'].min()
max_mdd_date = data.loc[data['Drawdown'].idxmin(), 'Date'].strftime('%Y-%m-%d')
curr_dd = data['Drawdown'].iloc[-1]

# 핵심 수치 카드 표시
mdd_col1, mdd_col2 = st.columns(2)
mdd_col1.metric("기간 내 최대 낙폭 (MDD)", f"{max_mdd:.2f}%", f"최저점: {max_mdd_date}")
mdd_col2.metric("현재 전고점 대비", f"{curr_dd:.2f}%")

# MDD 그래프 (0% 기준선 아래로 붉은색 음영)
fig_mdd = go.Figure()
fig_mdd.add_trace(go.Scatter(
    x=data['Date'],
    y=data['Drawdown'],
    mode='lines',
    name='Drawdown (%)',
    line=dict(color='#ef5350', width=1.4),
    fill='tozeroy',
    fillcolor='rgba(239, 83, 80, 0.25)'
))
fig_mdd.update_layout(
    height=300,
    yaxis_title="하락률 (%)",
    hovermode="x unified",
    margin=dict(t=20, b=20)
)
fig_mdd.update_yaxes(range=[min(max_mdd * 1.1, -5), 2])  # 0% 선이 잘 보이도록 여백 설정
st.plotly_chart(fig_mdd, use_container_width=True)

# --- OBV (On-Balance Volume: 매집/분산 누적 거래량) ---
st.subheader('OBV (누적 거래량: 세력 매집/이탈 추세)')

# OBV 계산 (상승일 +거래량, 하락일 -거래량, 보합 0)
obv_direction = np.sign(data['Close'].diff()).fillna(0)
data['OBV'] = (obv_direction * data['Volume']).cumsum()
data['OBV_MA20'] = data['OBV'].rolling(window=20).mean()

fig_obv = go.Figure()
fig_obv.add_trace(go.Scatter(
    x=data['Date'], y=data['OBV'],
    mode='lines', name='OBV',
    line=dict(color='#00e5ff', width=1.6)
))
fig_obv.add_trace(go.Scatter(
    x=data['Date'], y=data['OBV_MA20'],
    mode='lines', name='OBV 20일선',
    line=dict(color='#ff9800', width=1.3, dash='dot')
))
fig_obv.update_layout(
    height=300,
    yaxis_title="누적 거래량 (OBV)",
    hovermode="x unified",
    margin=dict(t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig_obv, use_container_width=True)

# 4. Prophet 예측 모델 학습 (로그 변환으로 복리/비율 기준 학습)
df_train = pd.DataFrame({
    "ds": pd.to_datetime(data['Date'].values.ravel()),
    "y": np.log(pd.to_numeric(data['Close'].values.ravel(), errors='coerce'))  # 로그 변환
}).dropna()

m = Prophet()
m.fit(df_train)

future = m.make_future_dataframe(periods=period)
forecast = m.predict(future)

# 예측값과 실제값을 다시 원래 주가 단위로 복원
for col in ['yhat', 'yhat_lower', 'yhat_upper']:
    forecast[col] = np.exp(forecast[col])
m.history['y'] = np.exp(m.history['y'])

st.subheader('Forecast data')
st.write(forecast.tail())

def plot_forecast_data():
    st.write(f'Forecast plot for {n_years} years')
    use_log_forecast = st.checkbox("예측 추세선 로그 스케일(Log)로 보기", value=False)
    fig1 = plot_plotly(m, forecast)
    
    new_data = []
    for trace in fig1.data:
        # 1. 실제 주가 점(검은색)을 주황색으로 변경
        if trace.name == 'Actual':
            trace.marker.color = '#ff9800'
            trace.marker.size = 3
            new_data.append(trace)
        # 2. 로그 스케일 선택 시: 'Predicted'(중앙 예측선)만 남기고 나머지(상하단 범위 음영)는 전부 제외
        elif use_log_forecast:
            if trace.name == 'Predicted':
                new_data.append(trace)
        # 3. 일반(선형) 스케일일 때는 모두 포함
        else:
            new_data.append(trace)
            
    # 필터링된 트레이스만 그래프에 다시 적용
    fig1.data = tuple(new_data)
            
    # 체크박스 상태에 따라 Y축을 log / linear 자동 전환
    fig1.update_yaxes(
        type="log" if use_log_forecast else "linear",
        title_text="주가 (Log)" if use_log_forecast else "주가"
    )
            
    st.plotly_chart(fig1)

plot_forecast_data()

st.write("Forecast components")
fig2 = m.plot_components(forecast)
st.write(fig2)

# 5. 종목 정보 사전 정의
stock_info = {
    '005930.KS': {
        'name': '삼성전자 (Samsung Electronics)',
        'description': '글로벌 메모리 반도체(DRAM, NAND, HBM) 및 스마트폰·가전 기업입니다.'
    },
    '000660.KS': {
        'name': 'SK하이닉스 (SK hynix)',
        'description': 'HBM 및 DRAM·NAND 플래시 중심의 글로벌 메모리 반도체 기업입니다.'
    },
    '009150.KS': {
        'name': '삼성전기 (Samsung Electro-Mechanics)',
        'description': 'MLCC, 반도체 패키지기판(FC-BGA), 카메라 모듈 등 전자부품 전문 기업입니다.'
    },
    '042700.KS': {
        'name': '한미반도체 (HANMI Semiconductor)',
        'description': 'HBM 제조용 TC 본더 등 글로벌 반도체 후공정 핵심 장비 기업입니다.'
    },
    '010120.KS': {
        'name': 'LS일렉트릭 (LS ELECTRIC)',
        'description': '전력기기, 초고압 변압기, 배전반 및 자동화 솔루션을 공급하는 전력 인프라 기업입니다.'
    },
    '034020.KS': {
        'name': '두산에너빌리티 (Doosan Enerbility)',
        'description': '원자력(SMR 포함), 가스터빈, 신재생에너지 발전 설비 전문 기업입니다.'
    },
    '440110.KQ': {
        'name': '파두 (FADU)',
        'description': '데이터센터용 SSD 컨트롤러 및 반도체 팹리스 기업입니다.'
    },
    '039440.KQ': {
        'name': '에스티아이 (STI)',
        'description': '반도체·디스플레이용 화학약품 중앙공급장치(CCSS) 및 장비 기업입니다.'
    },
    '131290.KQ': {
        'name': '티에스이 (TSE)',
        'description': '반도체 검사용 프로브카드, 인터페이스 보드, 소켓 전문 기업입니다.'
    },
    'NVDA': {
        'name': 'NVIDIA Corporation',
        'description': 'AI 및 데이터센터용 GPU, 반도체 플랫폼을 설계하는 글로벌 기업입니다.'
    },
    'MU': {
        'name': 'Micron Technology',
        'description': 'DRAM, NAND, HBM 등 메모리 및 스토리지 솔루션을 공급하는 미국 반도체 기업입니다.'
    },
    'SNDK': {
        'name': 'SanDisk Corporation',
        'description': 'NAND 플래시 기반 스토리지 및 SSD 솔루션을 제공하는 기업입니다.'
    },
    'GOOG': {
        'name': 'Alphabet Inc. (Google)',
        'description': 'Alphabet Inc. is a multinational conglomerate that owns Google, YouTube, and more.'
    },
    'AAPL': {
        'name': 'Apple Inc.',
        'description': 'Apple Inc. is an American technology company known for its products like iPhone and Mac.'
    },
    'MSFT': {
        'name': 'Microsoft Corporation',
        'description': 'Microsoft Corporation is a technology company known for its Windows operating system.'
    }
}

# 6. 직접 입력한 종목도 KeyError 없이 안전하게 출력
info = stock_info.get(selected_stock, {
    'name': selected_stock,
    'description': '직접 입력한 종목입니다. (별도 설명 미등록)'
})

st.subheader('Stock Information')
st.write(f"Name: {info['name']}")
st.write(f"Symbol: {selected_stock}")
st.write(f"Description: {info['description']}")

# ------------------------------------------------------------------
# 7. 두 종목 수익률(%) 비교 차트 (상대 강도)
# ------------------------------------------------------------------
st.divider()
st.subheader("두 종목 수익률(%) 비교")

# 비교할 종목 선택 (드롭다운 + 직접 입력 동시 지원)
comp_col1, comp_col2 = st.columns(2)
stock_keys = list(company_to_symbol.keys())

with comp_col1:
    comp_a_name = st.selectbox(
        "비교 종목 A (드롭다운)",
        stock_keys,
        index=stock_keys.index(selected_company) if selected_company in stock_keys else 0,
        key="comp_a"
    )
    custom_a = st.text_input("종목 A 직접 입력 (선택)", "", key="custom_a", placeholder="예: AMD, 005380.KS")

with comp_col2:
    default_b = stock_keys.index('SK하이닉스') if comp_a_name != 'SK하이닉스' and 'SK하이닉스' in stock_keys else stock_keys.index('Micron')
    comp_b_name = st.selectbox(
        "비교 종목 B (드롭다운)",
        stock_keys,
        index=default_b,
        key="comp_b"
    )
    custom_b = st.text_input("종목 B 직접 입력 (선택)", "", key="custom_b", placeholder="예: TSLA, 285A.T")

# 직접 입력한 값이 있으면 그 티커를 우선 사용, 비어 있으면 드롭다운 선택값 사용
if custom_a.strip():
    ticker_a = custom_a.strip().upper()
    comp_a_name = ticker_a
else:
    ticker_a = company_to_symbol[comp_a_name]

if custom_b.strip():
    ticker_b = custom_b.strip().upper()
    comp_b_name = ticker_b
else:
    ticker_b = company_to_symbol[comp_b_name]

# 호출 2·3: 비교 종목 데이터 불러오기 (캐싱 적용)
df_a = load_data(ticker_a, Start_date, today)
df_b = load_data(ticker_b, Start_date, today)

if not df_a.empty and not df_b.empty:
    # 날짜 기준으로 합치기 (한·미 휴장일이 달라서 공통 거래일만 맞추는 inner join)
    merged = pd.merge(
        df_a[['Date', 'Close']].rename(columns={'Close': 'Close_A'}),
        df_b[['Date', 'Close']].rename(columns={'Close': 'Close_B'}),
        on='Date',
        how='inner'
    )

    if not merged.empty:
        # 시작일 종가를 0% 기준으로 누적 수익률(%) 계산
        merged['Return_A'] = (merged['Close_A'] / merged['Close_A'].iloc[0] - 1) * 100
        merged['Return_B'] = (merged['Close_B'] / merged['Close_B'].iloc[0] - 1) * 100

        # 최종 수익률 요약 카드
        final_a = merged['Return_A'].iloc[-1]
        final_b = merged['Return_B'].iloc[-1]
        diff_ab = final_a - final_b

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(f"{comp_a_name} 누적 수익률", f"{final_a:+.1f}%")
        with m2:
            st.metric(f"{comp_b_name} 누적 수익률", f"{final_b:+.1f}%")
        with m3:
            leader = comp_a_name if diff_ab >= 0 else comp_b_name
            st.metric("수익률 우위", leader, f"{abs(diff_ab):.1f}%p 차이")

        # 비교 그래프 그리기
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Scatter(
            x=merged['Date'], y=merged['Return_A'],
            name=f"{comp_a_name} ({final_a:+.1f}%)",
            line=dict(color='#26a69a', width=2)
        ))
        fig_comp.add_trace(go.Scatter(
            x=merged['Date'], y=merged['Return_B'],
            name=f"{comp_b_name} ({final_b:+.1f}%)",
            line=dict(color='#ff7f0e', width=2)
        ))
        fig_comp.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)

        fig_comp.update_layout(
            title_text=f"{comp_a_name} vs {comp_b_name} 수익률(%) 비교 ({Start_date} ~ 현재)",
            yaxis_title="누적 수익률 (%)",
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_comp)

        # --- 두 종목 MDD(최대 낙폭) 비교 차트 ---
        merged['DD_A'] = (merged['Close_A'] / merged['Close_A'].cummax() - 1) * 100
        merged['DD_B'] = (merged['Close_B'] / merged['Close_B'].cummax() - 1) * 100

        fig_mdd_cmp = go.Figure()
        fig_mdd_cmp.add_trace(go.Scatter(
            x=merged['Date'], y=merged['DD_A'],
            mode='lines', name=f'{comp_a_name} MDD',
            line=dict(color='#ff9800', width=1.5)
        ))
        fig_mdd_cmp.add_trace(go.Scatter(
            x=merged['Date'], y=merged['DD_B'],
            mode='lines', name=f'{comp_b_name} MDD',
            line=dict(color='#00bcd4', width=1.5)
        ))
        fig_mdd_cmp.update_layout(
            title_text=f"{comp_a_name} vs {comp_b_name} 최대 낙폭(MDD) 비교",
            height=320,
            yaxis_title="하락률 (%)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_mdd_cmp, use_container_width=True)
    else:
        st.warning("두 종목의 공통 거래일 데이터가 없습니다.")
else:
    st.warning("비교할 종목 데이터를 불러올 수 없습니다.")
# ------------------------------------------------------------------

# 사용 안내
st.subheader('Instructions')
st.write("1. 드롭다운에서 한국/미국 종목을 선택하거나, 직접 입력칸에 티커를 입력하세요.")
st.write("2. 슬라이더를 조절해 향후 1~4년의 예상 주가 추세를 확인할 수 있습니다.")
st.write("3. 한국 주식 직접 입력 시 코스피는 '.KS', 코스닥은 '.KQ'를 붙여야 합니다.")
