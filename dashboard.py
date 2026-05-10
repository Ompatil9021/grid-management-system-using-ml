# ════════════════════════════════════════════════════════════════
#  ELECTRICITY DEMAND & GENERATION OPTIMIZATION DASHBOARD
#  Model: XGBoost (MAPE = 0.93%)
#  Data: Spain National Grid 2015-2018
# ════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import json
import os
from xgboost import XGBRegressor

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title = "Electricity Intelligence Dashboard",
    page_icon  = "⚡",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── Paths ─────────────────────────────────────────────────────────
BASE    = r'D:\electricity_project'
DATA    = os.path.join(BASE, 'data')
MODELS  = os.path.join(BASE, 'models')
OUTPUTS = os.path.join(BASE, 'outputs')

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0F1117; }
    .stMetric {
        background-color: #1A1D27;
        border: 1px solid #2E3250;
        border-radius: 10px;
        padding: 15px;
    }
    .stMetric label { color: #8890B5 !important; }
    .stMetric .metric-value { color: #E4E6F1 !important; }
    h1, h2, h3 { color: #E4E6F1; }
    .stSelectbox label { color: #C8CADF; }
    div[data-testid="stSidebar"] {
        background-color: #1A1D27;
        border-right: 1px solid #2E3250;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# LOAD DATA AND MODEL
# ══════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    """Load and preprocess the full dataset"""
    energy  = pd.read_csv(os.path.join(DATA, 'energy_dataset.csv'))
    weather = pd.read_csv(os.path.join(DATA, 'weather_features.csv'))

    # Fix timestamps
    energy['time']    = pd.to_datetime(energy['time'], utc=True)
    energy['time']    = energy['time'].dt.tz_localize(None)
    energy            = energy.sort_values('time').reset_index(drop=True)

    weather['dt_iso'] = pd.to_datetime(weather['dt_iso'], utc=True)
    weather['dt_iso'] = weather['dt_iso'].dt.tz_localize(None)

    # Madrid weather only + Kelvin to Celsius
    wm = weather[weather['city_name'] == 'Madrid'].copy()
    wm = wm.sort_values('dt_iso').reset_index(drop=True)
    wm['temp_c'] = wm['temp'] - 273.15

    weather_clean = wm[['dt_iso','temp_c','humidity',
                         'wind_speed','clouds_all']].copy()
    weather_clean = weather_clean.rename(columns={'dt_iso':'time'})

    # Merge
    df = pd.merge(energy, weather_clean, on='time', how='inner')

    # Time features
    df['hour']       = df['time'].dt.hour
    df['dayofweek']  = df['time'].dt.dayofweek
    df['month']      = df['time'].dt.month
    df['year']       = df['time'].dt.year
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

    def get_season(m):
        if m in [12,1,2]:  return 'Winter'
        if m in [3,4,5]:   return 'Spring'
        if m in [6,7,8]:   return 'Summer'
        return 'Autumn'
    df['season'] = df['month'].apply(get_season)

    # Drop useless columns
    drop_cols = [
        'generation fossil oil shale','generation fossil peat',
        'generation marine','generation geothermal',
        'generation fossil coal-derived gas',
        'generation wind offshore','generation other',
        'generation other renewable','generation waste',
        'generation hydro pumped storage aggregated',
        'forecast wind offshore eday ahead',
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Fill missing
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].ffill().bfill()

    # Lag features
    df = df.sort_values('time').reset_index(drop=True)
    df['demand_lag_1']         = df['total load actual'].shift(1)
    df['demand_lag_24']        = df['total load actual'].shift(24)
    df['demand_lag_48']        = df['total load actual'].shift(48)
    df['demand_lag_168']       = df['total load actual'].shift(168)
    df['demand_roll_mean_24']  = df['total load actual'].shift(1).rolling(24).mean()
    df['demand_roll_std_24']   = df['total load actual'].shift(1).rolling(24).std()
    df['demand_roll_mean_168'] = df['total load actual'].shift(1).rolling(168).mean()
    df['hour_weekend']         = df['hour'] * df['is_weekend']
    df['hour_month']           = df['hour'] * df['month']

    lag_cols = ['demand_lag_1','demand_lag_24','demand_lag_48',
                'demand_lag_168','demand_roll_mean_24',
                'demand_roll_std_24','demand_roll_mean_168']
    df = df.dropna(subset=lag_cols).reset_index(drop=True)

    season_dummies = pd.get_dummies(
        df['season'], prefix='season').astype(int)
    df = pd.concat([df, season_dummies], axis=1)
    df = df.drop(columns=['season'])

    return df

@st.cache_resource
def load_model_and_scalers():
    """Load trained XGBoost model and scalers"""
    scaler_X = joblib.load(os.path.join(MODELS, 'scaler_X.pkl'))
    scaler_y = joblib.load(os.path.join(MODELS, 'scaler_y.pkl'))

    with open(os.path.join(MODELS, 'feature_cols.json')) as f:
        feature_cols = json.load(f)

    xgb = XGBRegressor()
    xgb.load_model(os.path.join(MODELS, 'xgb_model.json'))

    return xgb, scaler_X, scaler_y, feature_cols

def make_predictions(df, xgb, scaler_X, scaler_y, feature_cols):
    """Generate predictions for all rows"""
    X = df[feature_cols]
    X_scaled = scaler_X.transform(X)
    y_pred_scaled = xgb.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(
        y_pred_scaled.reshape(-1,1)).flatten()
    return y_pred

# ── Load everything ───────────────────────────────────────────────
with st.spinner("Loading data and model..."):
    df   = load_data()
    xgb, scaler_X, scaler_y, feature_cols = load_model_and_scalers()
    df['predicted'] = make_predictions(
        df, xgb, scaler_X, scaler_y, feature_cols)
    df['error']     = df['total load actual'] - df['predicted']
    df['error_pct'] = np.abs(df['error'] / df['total load actual'] * 100)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
st.sidebar.image("https://img.icons8.com/fluency/96/lightning-bolt.png",
                 width=60)
st.sidebar.title("⚡ Controls")
st.sidebar.markdown("---")

selected_year = st.sidebar.selectbox(
    "Select Year",
    options=sorted(df['year'].unique()),
    index=3
)

selected_month = st.sidebar.selectbox(
    "Select Month",
    options=list(range(1,13)),
    format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun',
                            'Jul','Aug','Sep','Oct','Nov','Dec'][x-1],
    index=0
)

show_days = st.sidebar.slider(
    "Days to display in forecast chart",
    min_value=1, max_value=30, value=7
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Info")
st.sidebar.markdown("**Algorithm:** XGBoost")
st.sidebar.markdown("**Test MAPE:** 0.9303%")
st.sidebar.markdown("**Test RMSE:** 370.58 MW")
st.sidebar.markdown("**Test MAE:** 269.05 MW")
st.sidebar.markdown("**Training:** 2015–2016")
st.sidebar.markdown("**Testing:** 2018")
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** Spain National Grid")
st.sidebar.markdown("**Period:** 2015–2018")
st.sidebar.markdown("**Records:** 36,099 hourly")

# ── Filter data ───────────────────────────────────────────────────
df_year  = df[df['year'] == selected_year].copy()
df_month = df[(df['year'] == selected_year) &
              (df['month'] == selected_month)].copy()
df_days  = df_year.head(show_days * 24).copy()

# ══════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════
st.title("⚡ Electricity Demand & Generation Intelligence Dashboard")
st.markdown(
    f"**Spain National Grid · {selected_year} · "
    f"Powered by XGBoost (MAPE = 0.93%)**"
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 1 — KPI METRICS
# ══════════════════════════════════════════════════════════════════
st.subheader("📊 Key Metrics")

col1, col2, col3, col4, col5 = st.columns(5)

avg_demand   = df_year['total load actual'].mean()
peak_demand  = df_year['total load actual'].max()
avg_solar    = df_year['generation solar'].mean()
avg_wind     = df_year['generation wind onshore'].mean()
ren_pct      = ((df_year['generation solar'] +
                 df_year['generation wind onshore']) /
                df_year['total load actual'] * 100).mean()
model_mape   = df_year['error_pct'].mean()

col1.metric(
    label = "Avg Demand",
    value = f"{avg_demand:,.0f} MW",
    delta = f"Peak: {peak_demand:,.0f} MW"
)
col2.metric(
    label = "Avg Solar Generation",
    value = f"{avg_solar:,.0f} MW",
    delta = f"{avg_solar/avg_demand*100:.1f}% of demand"
)
col3.metric(
    label = "Avg Wind Generation",
    value = f"{avg_wind:,.0f} MW",
    delta = f"{avg_wind/avg_demand*100:.1f}% of demand"
)
col4.metric(
    label = "Renewable Share",
    value = f"{ren_pct:.1f}%",
    delta = "Solar + Wind"
)
col5.metric(
    label = "Model MAPE",
    value = f"{model_mape:.2f}%",
    delta = "XGBoost accuracy"
)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 2 — DEMAND FORECAST CHART
# ══════════════════════════════════════════════════════════════════
st.subheader(f"📈 Demand Forecast — First {show_days} Days of {selected_year}")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x    = df_days['time'],
    y    = df_days['total load actual'],
    name = 'Actual Demand',
    line = dict(color='#3ECFB2', width=2),
    mode = 'lines'
))
fig1.add_trace(go.Scatter(
    x    = df_days['time'],
    y    = df_days['predicted'],
    name = 'XGBoost Forecast',
    line = dict(color='#F5A623', width=1.5, dash='dash'),
    mode = 'lines'
))
fig1.add_trace(go.Scatter(
    x         = pd.concat([df_days['time'],
                           df_days['time'].iloc[::-1]]),
    y         = pd.concat([df_days['predicted'],
                           df_days['total load actual'].iloc[::-1]]),
    fill      = 'toself',
    fillcolor = 'rgba(124,111,247,0.1)',
    line      = dict(color='rgba(255,255,255,0)'),
    name      = 'Error Band',
    showlegend= True
))
fig1.update_layout(
    template   = 'plotly_dark',
    paper_bgcolor = '#0F1117',
    plot_bgcolor  = '#1A1D27',
    height     = 380,
    legend     = dict(orientation='h', y=1.02),
    xaxis_title= 'Date',
    yaxis_title= 'Demand (MW)',
    hovermode  = 'x unified'
)
st.plotly_chart(fig1, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# SECTION 3 — GENERATION MIX + RENEWABLE ANALYSIS
# ══════════════════════════════════════════════════════════════════
st.subheader("🔋 Generation Mix Analysis")

col_left, col_right = st.columns(2)

# Generation mix pie chart
with col_left:
    gen_cols = {
        'Solar':   'generation solar',
        'Wind':    'generation wind onshore',
        'Nuclear': 'generation nuclear',
        'Gas':     'generation fossil gas',
        'Hydro':   'generation hydro run-of-river and poundage',
        'Coal':    'generation fossil hard coal',
        'Biomass': 'generation biomass',
    }
    gen_cols = {k:v for k,v in gen_cols.items() if v in df_year.columns}
    gen_vals = [df_year[v].mean() for v in gen_cols.values()]
    gen_names = list(gen_cols.keys())

    fig2 = go.Figure(go.Pie(
        labels    = gen_names,
        values    = gen_vals,
        hole      = 0.45,
        marker    = dict(colors=['#F5A623','#3ECFB2','#7C6FF7',
                                 '#F06060','#4A90D9','#888780',
                                 '#5CBD6B']),
    ))
    fig2.update_layout(
        title         = f'Average Generation Mix — {selected_year}',
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        height        = 380,
        legend        = dict(orientation='v')
    )
    st.plotly_chart(fig2, use_container_width=True)

# Monthly renewable penetration
with col_right:
    monthly_ren = df_year.groupby('month').apply(
        lambda x: (x['generation solar'] +
                   x['generation wind onshore']).mean() /
                   x['total load actual'].mean() * 100
    ).reset_index()
    monthly_ren.columns = ['month', 'renewable_pct']
    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    monthly_ren['month_name'] = monthly_ren['month'].apply(
        lambda x: month_names[x-1])

    fig3 = go.Figure(go.Bar(
        x     = monthly_ren['month_name'],
        y     = monthly_ren['renewable_pct'],
        marker_color = '#5CBD6B',
        text  = monthly_ren['renewable_pct'].round(1).astype(str) + '%',
        textposition = 'outside'
    ))
    fig3.update_layout(
        title         = f'Monthly Renewable Penetration — {selected_year}',
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        plot_bgcolor  = '#1A1D27',
        height        = 380,
        yaxis_title   = 'Renewable Share (%)',
        xaxis_title   = 'Month'
    )
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 4 — MODEL COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════
st.subheader("🤖 Model Comparison — Research Results")

model_results = pd.DataFrame({
    'Model':    ['Linear Regression', 'XGBoost',
                 'LSTM', 'CNN-LSTM'],
    'RMSE (MW)':[469.82, 370.58, 569.61, 1597.35],
    'MAE (MW)': [354.04, 269.05, 445.19, 1293.21],
    'MAPE (%)': [1.2100, 0.9303, 1.5792, 4.2546],
    'Rank':     ['2nd', '🏆 1st', '3rd', '4th']
})

fig4 = make_subplots(
    rows=1, cols=2,
    subplot_titles=('MAPE Comparison (%) ↓ Lower is Better',
                    'RMSE Comparison (MW) ↓ Lower is Better')
)
colors = ['#F06060','#F5A623','#4A90D9','#7C6FF7']

fig4.add_trace(go.Bar(
    x    = model_results['Model'],
    y    = model_results['MAPE (%)'],
    marker_color = colors,
    text = model_results['MAPE (%)'].astype(str) + '%',
    textposition = 'outside',
    name = 'MAPE'
), row=1, col=1)

fig4.add_trace(go.Bar(
    x    = model_results['Model'],
    y    = model_results['RMSE (MW)'],
    marker_color = colors,
    text = model_results['RMSE (MW)'].astype(str),
    textposition = 'outside',
    name = 'RMSE',
    showlegend = False
), row=1, col=2)

fig4.update_layout(
    template      = 'plotly_dark',
    paper_bgcolor = '#0F1117',
    plot_bgcolor  = '#1A1D27',
    height        = 350,
    showlegend    = False
)
st.plotly_chart(fig4, use_container_width=True)

st.dataframe(
    model_results,
    use_container_width = True,
    hide_index          = True
)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 5 — SHAP FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════
st.subheader("🔍 SHAP Feature Importance — What Drives Predictions")

shap_data = pd.DataFrame({
    'Feature': [
        'total load forecast',
        'demand_lag_1',
        'hour',
        'generation hydro pumped storage consumption',
        'generation hydro water reservoir',
        'generation solar',
        'generation fossil gas',
        'demand_roll_mean_24',
        'generation wind onshore',
        'forecast solar day ahead'
    ],
    'SHAP Value': [
        0.13906, 0.03198, 0.00584, 0.00330,
        0.00227, 0.00140, 0.00110, 0.00085,
        0.00082, 0.00081
    ]
}).sort_values('SHAP Value', ascending=True)

fig5 = go.Figure(go.Bar(
    x            = shap_data['SHAP Value'],
    y            = shap_data['Feature'],
    orientation  = 'h',
    marker_color = ['#F5A623' if i >= 8 else '#7C6FF7'
                    for i in range(len(shap_data))],
    text         = shap_data['SHAP Value'].round(5).astype(str),
    textposition = 'outside'
))
fig5.update_layout(
    template      = 'plotly_dark',
    paper_bgcolor = '#0F1117',
    plot_bgcolor  = '#1A1D27',
    height        = 400,
    xaxis_title   = 'Mean |SHAP Value|',
    margin        = dict(l=250)
)
st.plotly_chart(fig5, use_container_width=True)

st.info(
    "**Key Finding:** `total_load_forecast` is the dominant "
    "predictor (SHAP=0.139), followed by `demand_lag_1` (0.032) "
    "and `hour` (0.006). This confirms that temporal patterns "
    "and professional forecasts are the primary demand drivers."
)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 6 — TEMPERATURE VS DEMAND
# ══════════════════════════════════════════════════════════════════
st.subheader("🌡️ Temperature vs Demand Correlation")

col_a, col_b = st.columns(2)

with col_a:
    sample = df_year.sample(min(2000, len(df_year)),
                            random_state=42)
    fig6 = px.scatter(
        sample,
        x         = 'temp_c',
        y         = 'total load actual',
        color     = 'hour',
        color_continuous_scale = 'Viridis',
        opacity   = 0.5,
        labels    = {'temp_c': 'Temperature (°C)',
                     'total load actual': 'Demand (MW)',
                     'hour': 'Hour'},
        title     = f'Temperature vs Demand — {selected_year}'
    )
    fig6.update_layout(
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        plot_bgcolor  = '#1A1D27',
        height        = 380
    )
    st.plotly_chart(fig6, use_container_width=True)

with col_b:
    hourly_avg = df_year.groupby('hour').agg(
        actual    = ('total load actual', 'mean'),
        predicted = ('predicted', 'mean')
    ).reset_index()

    fig7 = go.Figure()
    fig7.add_trace(go.Scatter(
        x    = hourly_avg['hour'],
        y    = hourly_avg['actual'],
        name = 'Actual',
        line = dict(color='#3ECFB2', width=3),
        mode = 'lines+markers',
        marker = dict(size=6)
    ))
    fig7.add_trace(go.Scatter(
        x    = hourly_avg['hour'],
        y    = hourly_avg['predicted'],
        name = 'XGBoost',
        line = dict(color='#F5A623', width=2,
                    dash='dash'),
        mode = 'lines+markers',
        marker = dict(size=5)
    ))
    fig7.update_layout(
        title         = f'Average Hourly Profile — {selected_year}',
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        plot_bgcolor  = '#1A1D27',
        height        = 380,
        xaxis_title   = 'Hour of Day',
        yaxis_title   = 'Avg Demand (MW)',
        xaxis         = dict(tickmode='linear', dtick=2)
    )
    st.plotly_chart(fig7, use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════
# SECTION 7 — PREDICTION ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════════
st.subheader("📉 Prediction Error Analysis")

col_e1, col_e2 = st.columns(2)

with col_e1:
    fig8 = go.Figure()
    fig8.add_trace(go.Histogram(
        x        = df_year['error'],
        nbinsx   = 80,
        marker_color = '#7C6FF7',
        opacity  = 0.8,
        name     = 'Prediction Error'
    ))
    fig8.add_vline(x=0, line_dash='dash',
                   line_color='#F5A623',
                   annotation_text='Zero error')
    fig8.update_layout(
        title         = 'Prediction Error Distribution',
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        plot_bgcolor  = '#1A1D27',
        height        = 320,
        xaxis_title   = 'Error (MW)',
        yaxis_title   = 'Count'
    )
    st.plotly_chart(fig8, use_container_width=True)

with col_e2:
    monthly_err = df_year.groupby('month')['error_pct'].mean()
    fig9 = go.Figure(go.Bar(
        x            = [month_names[m-1] for m in monthly_err.index],
        y            = monthly_err.values,
        marker_color = ['#5CBD6B' if v < 1 else
                        '#F5A623' if v < 2 else
                        '#F06060' for v in monthly_err.values],
        text         = monthly_err.round(2).astype(str) + '%',
        textposition = 'outside'
    ))
    fig9.update_layout(
        title         = 'Monthly Avg MAPE',
        template      = 'plotly_dark',
        paper_bgcolor = '#0F1117',
        plot_bgcolor  = '#1A1D27',
        height        = 320,
        yaxis_title   = 'MAPE (%)',
        xaxis_title   = 'Month'
    )
    st.plotly_chart(fig9, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div style='text-align:center; color:#8890B5; font-size:13px'>
    ⚡ Electricity Demand & Generation Optimization |
    ML Project | XGBoost Model | Spain Grid Data 2015–2018 |
    Built with Streamlit + Plotly
    </div>
    """,
    unsafe_allow_html=True
)