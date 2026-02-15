import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ===============================
# Load assets
# ===============================
reg_model = joblib.load("model/yield_model.pkl")
cls_model = joblib.load("model/yield_class_model.pkl")
encoders = joblib.load("model/encoders.pkl")
fi_df = pd.read_csv("model/feature_importance.csv")
data = pd.read_csv("crop_yield_final.csv")

# ===============================
# Page config
# ===============================
st.set_page_config(
    page_title="SmartCrop AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# PREMIUM ULTRA DARK CSS
# ===============================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background: radial-gradient(circle at top, #0b0f14, #000000 75%);
    color: #eaeaea;
}

/* Headings */
h1, h2, h3 {
    color: #f5c97a;
    font-weight: 700;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(145deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01));
    backdrop-filter: blur(18px);
    border-radius: 30px;
    padding: 22px;
    border: 1px solid rgba(255,215,120,0.15);
    box-shadow: 0 30px 60px rgba(0,0,0,0.9);
    transition: all 0.35s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-10px) scale(1.03);
    box-shadow: 0 40px 90px rgba(0,0,0,1), 0 0 40px rgba(245,201,122,0.4);
}
div[data-testid="metric-container"] label {
    color: #9aa39a !important;
    letter-spacing: 1px;
}
div[data-testid="metric-container"] div[data-testid="metric-value"] {
    font-size: 2.6rem;
    font-weight: 800;
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(5,8,12,0.95), rgba(0,0,0,0.98));
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,215,120,0.25);
}

/* Inputs */
input, textarea {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 18px !important;
    border: 1px solid rgba(255,215,120,0.25) !important;
    color: white !important;
}
input:focus {
    box-shadow: 0 0 0 2px rgba(245,201,122,0.4) !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #f5c97a, #b8860b);
    color: black;
    border-radius: 50px;
    padding: 0.8rem 2.4rem;
    font-weight: 800;
    letter-spacing: 1px;
    border: none;
    transition: all 0.3s ease;
}
.stButton button:hover {
    transform: scale(1.07);
    box-shadow: 0 0 40px rgba(245,201,122,0.7);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 60px;
    padding: 0.4rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #f5c97a, #b8860b);
    color: black !important;
    border-radius: 40px;
    font-weight: 800;
}

/* Footer */
.footer {
    text-align: center;
    margin-top: 4rem;
    color: #777;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# HERO HEADER
# ===============================
st.markdown("""
<div style="text-align:center; padding:2.5rem 0;">
    <div style="font-size:4rem; font-weight:900;
        background: linear-gradient(135deg, #f5c97a, #ffffff);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;">
        🌾 SmartCrop AI
    </div>
    <div style="color:#9aa39a; letter-spacing:3px; font-size:1.1rem;">
        INTELLIGENT AGRICULTURE · PREMIUM EDITION
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ===============================
# SIDEBAR INPUTS
# ===============================
st.sidebar.markdown("## 🚜 FARM INPUTS")

state = st.sidebar.selectbox("🗺️ State", encoders["State"].classes_)
district = st.sidebar.selectbox("📍 District", encoders["District"].classes_)
crop = st.sidebar.selectbox("🌽 Crop", encoders["Crop"].classes_)

season = st.sidebar.selectbox("☀️ Season", ["Kharif", "Rabi", "Summer", "Whole Year"])
year = st.sidebar.slider("📆 Year", 2000, 2025, 2022)

rainfall = st.sidebar.number_input("🌧️ Rainfall (mm)", min_value=0.0, value=800.0)
fertilizer = st.sidebar.number_input("🧪 Fertilizer (kg)", min_value=0.0, value=200000.0)
pesticide = st.sidebar.number_input("🐛 Pesticide (kg)", min_value=0.0, value=5000.0)

season_map = {"Kharif": 0, "Rabi": 1, "Summer": 2, "Whole Year": 3}

run = st.sidebar.button("🚀 PREDICT YIELD", use_container_width=True)

# ===============================
# TABS
# ===============================
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 PREDICTION", "📈 TRENDS", "🏆 BEST CROP", "🧠 MODEL INSIGHT"]
)

# ===============================
# PREDICTION TAB
# ===============================
with tab1:
    if run:
        input_df = pd.DataFrame({
            "Year": [year],
            "State": [encoders["State"].transform([state])[0]],
            "District": [encoders["District"].transform([district])[0]],
            "Crop": [encoders["Crop"].transform([crop])[0]],
            "Season": [season_map[season]],
            "Rainfall(mm)": [rainfall],
            "Fertilizer": [fertilizer],
            "Pesticide": [pesticide]
        })

        y_pred = reg_model.predict(input_df)[0]
        y_cls = cls_model.predict(input_df)[0]
        label = ["Low", "Medium", "High"][y_cls]
        confidence = min(95, 70 + y_pred * 5)

        c1, c2, c3 = st.columns(3)
        c1.metric("🌾 YIELD (ton/ha)", f"{y_pred:.2f}")
        c2.metric("📊 CATEGORY", label)
        c3.metric("🧠 AI CONFIDENCE", f"{confidence:.1f}%")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "AI CONFIDENCE INDEX"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "#f5c97a"}}
        ))
        fig.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

        if label == "Low":
            st.error("⚠️ LOW YIELD EXPECTED")
        elif label == "Medium":
            st.warning("⚠️ MODERATE YIELD EXPECTED")
        else:
            st.success("✅ HIGH YIELD EXPECTED")

    else:
        st.info("👈 Enter details and click **PREDICT YIELD**")

# ===============================
# TREND TAB
# ===============================
with tab2:
    trend = data[(data["State"] == state) & (data["District"] == district) & (data["Crop"] == crop)]
    if len(trend):
        trend_agg = trend.groupby("Year")["Yield(ton/ha)"].mean().reset_index()
        fig = px.line(trend_agg, x="Year", y="Yield(ton/ha)", markers=True)
        fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available")

# ===============================
# BEST CROP TAB
# ===============================
with tab3:
    region = data[(data["State"] == state) & (data["District"] == district)]
    if len(region):
        best = region.groupby("Crop")["Yield(ton/ha)"].mean().sort_values(ascending=False).reset_index()
        fig = px.bar(best.head(10), x="Yield(ton/ha)", y="Crop", orientation="h")
        fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No crop data")

# ===============================
# MODEL INSIGHT TAB
# ===============================
with tab4:
    fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h")
    fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fi_df, use_container_width=True)

# ===============================
# FOOTER
# ===============================
st.markdown("""
<div class="footer">
    🌾 <b>SmartCrop AI</b><br>
    © 2025 · Precision Farming Intelligence
</div>
""", unsafe_allow_html=True)
