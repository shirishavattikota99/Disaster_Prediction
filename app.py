import pickle
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disaster Prediction",
    page_icon="🌪️",
    layout="wide",
)

# ── Load model & preprocessor ──────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    return model, preprocessor

model, preprocessor = load_artifacts()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ℹ️ About")
    st.markdown("""
**Model:** Decision Tree Classifier

**Tuning:** GridSearchCV 

**Best Parameters:**
- Criterion : Entropy
- Max Depth : 5
- Min Samples Split : 2
- Min Samples Leaf : 2

---
**Model Performance:**
- Train Accuracy : 82.14%
- Test Accuracy  : 80.73%
- Test F1 Score  : 0.7678
- Train-Test Gap : 1.41% ✅ Good Fit

---
**Key Decision Thresholds:**

🏗️ Infra Damage Index
- < 0.47 → Not Major
- > 0.80 → Major

💰 Economic Loss (USD)
- < $4.9M  → Not Major
- > $8.86M → Major
    """)

    st.markdown("---")
    st.markdown("### 🧪 Quick Test Values")
    st.markdown("""
**For 🚨 Major Disaster:**
- Economic Loss : `9000000`
- Damage Index  : `0.90`

**For ✅ Not Major:**
- Economic Loss : `500000`
- Damage Index  : `0.30`
    """)

# ── Title ──────────────────────────────────────────────────────────────────
st.title("🌪️ Major Disaster Prediction Using Decision Tree Classifier with Hyperparameter Tuning")
# ── Input form ─────────────────────────────────────────────────────────────
st.subheader("📋 Enter Disaster Event Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🔥 Disaster Type**")
    disaster_type = st.selectbox(
        "disaster_type",
        ["Drought", "Earthquake", "Flood",
         "Hurricane", "Landslide", "Volcanic Eruption", "Wildfire"],
        label_visibility="collapsed",
    )

    st.markdown("**🌍 Location**")
    location = st.selectbox(
        "location",
        ["Chile", "India", "Indonesia", "Italy",
         "Japan", "Philippines", "Turkey", "USA"],
        label_visibility="collapsed",
    )

    st.markdown("**🤝 Aid Provided**")
    aid_provided = st.selectbox(
        "aid_provided", ["Yes", "No"],
        label_visibility="collapsed",
    )

with col2:
    st.markdown("**🧭 Latitude**")
    latitude = st.number_input(
        "latitude", min_value=-43.13, max_value=48.45,
        value=20.00, step=0.01, format="%.2f",
        label_visibility="collapsed",
    )

    st.markdown("**🧭 Longitude**")
    longitude = st.number_input(
        "longitude", min_value=-102.13, max_value=145.90,
        value=80.00, step=0.01, format="%.2f",
        label_visibility="collapsed",
    )

    st.markdown("**⏱️ Response Time (hours)**")
    response_time_hours = st.number_input(
        "response_time", min_value=1.0, max_value=72.0,
        value=24.0, step=0.5, format="%.1f",
        label_visibility="collapsed",
    )

with col3:
    # ── Text box for Economic Loss ─────────────────────────────────────────
    st.markdown("**💰 Economic Loss (USD)**")
    st.caption("Type any amount directly, e.g. 9000000")
    economic_loss_str = st.text_input(
        "economic_loss", value="500000",
        placeholder="e.g. 9000000",
        label_visibility="collapsed",
    )

    try:
        estimated_economic_loss_usd = float(economic_loss_str.replace(",", "").strip())
        if estimated_economic_loss_usd < 0:
            st.warning("⚠️ Enter a positive value.")
            estimated_economic_loss_usd = 0.0
        elif estimated_economic_loss_usd > 21868934.78:
            st.warning("⚠️ Capped at $21,868,934.")
            estimated_economic_loss_usd = 21868934.78
        else:
            if estimated_economic_loss_usd > 8859589:
                st.error(f"🔴 HIGH — ${estimated_economic_loss_usd:,.0f}")
            elif estimated_economic_loss_usd > 4932089:
                st.warning(f"🟡 MEDIUM — ${estimated_economic_loss_usd:,.0f}")
            else:
                st.success(f"🟢 LOW — ${estimated_economic_loss_usd:,.0f}")
    except ValueError:
        st.error("❌ Enter a valid number (e.g. 9000000)")
        estimated_economic_loss_usd = 0.0

    # ── Slider for Infrastructure Damage Index ─────────────────────────────
    st.markdown("**🏗️ Infrastructure Damage Index**")
    st.caption("0 = No damage  |  1 = Total destruction")
    infrastructure_damage_index = st.slider(
        "infra_damage", min_value=0.06, max_value=1.0,
        value=0.50, step=0.01,
        label_visibility="collapsed",
    )
    if infrastructure_damage_index > 0.80:
        st.error(f"🔴 HIGH — {infrastructure_damage_index:.2f}")
    elif infrastructure_damage_index > 0.47:
        st.warning(f"🟡 MEDIUM — {infrastructure_damage_index:.2f}")
    else:
        st.success(f"🟢 LOW — {infrastructure_damage_index:.2f}")

st.markdown("---")

# ── Predict button ─────────────────────────────────────────────────────────
predict_clicked = st.button("🔍  Predict", type="primary", use_container_width=True)

if predict_clicked:

    input_df = pd.DataFrame([{
        "disaster_type"               : disaster_type,
        "location"                    : location,
        "aid_provided"                : aid_provided,
        "latitude"                    : latitude,
        "longitude"                   : longitude,
        "estimated_economic_loss_usd" : estimated_economic_loss_usd,
        "response_time_hours"         : response_time_hours,
        "infrastructure_damage_index" : infrastructure_damage_index,
    }])

    input_processed = preprocessor.transform(input_df)
    prediction      = model.predict(input_processed)[0]
    probability     = model.predict_proba(input_processed)[0]
    prob_major      = round(float(probability[1]) * 100, 2)
    prob_not_major  = round(float(probability[0]) * 100, 2)

    st.markdown("---")
    st.subheader("🎯 Prediction Result")

    # ── Result banner ──────────────────────────────────────────────────────
    if prediction == 1:
        st.error("### 🚨 MAJOR DISASTER — This event is classified as a Major Disaster.")
    else:
        st.success("### ✅ NOT A MAJOR DISASTER — This event is a Minor / Non-Major Disaster.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # CHARTS  (light background)
    # ══════════════════════════════════════════════════════════════════════
    chart_col1, chart_col2 = st.columns(2)

    # ── Chart 1 : Probability Bar Chart ───────────────────────────────────
    with chart_col1:
        st.markdown("#### 📊 Prediction Probability")

        bar_colors = ["#27ae60", "#e74c3c"]   # green = Not Major, red = Major
        opacity    = [0.45, 0.45]
        opacity[prediction] = 1.0             # highlight the predicted class

        fig_bar = go.Figure()

        fig_bar.add_trace(go.Bar(
            x=["✅ Not Major Disaster", "🚨 Major Disaster"],
            y=[prob_not_major, prob_major],
            marker=dict(
                color=bar_colors,
                opacity=opacity,
                line=dict(color=["#1e8449", "#c0392b"], width=2),
            ),
            text=[f"<b>{prob_not_major}%</b>", f"<b>{prob_major}%</b>"],
            textposition="outside",
            textfont=dict(size=16, color=["#1e8449", "#c0392b"]),
            width=0.45,
            hovertemplate="<b>%{x}</b><br>Probability: %{y:.2f}%<extra></extra>",
        ))

        # 50% decision threshold line
        fig_bar.add_hline(
            y=50,
            line_dash="dash",
            line_color="#888888",
            line_width=1.5,
            annotation_text="Decision Threshold (50%)",
            annotation_position="top right",
            annotation_font=dict(color="#555555", size=11),
        )

        fig_bar.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#f8f9fa",
            font=dict(color="#333333", size=13),
            xaxis=dict(
                tickfont=dict(size=13, color="#333333"),
                showgrid=False,
                zeroline=False,
                showline=True,
                linecolor="#cccccc",
            ),
            yaxis=dict(
                title="Probability (%)",
                range=[0, 120],
                tickfont=dict(color="#666666"),
                gridcolor="#eeeeee",
                zeroline=False,
                showline=True,
                linecolor="#cccccc",
            ),
            margin=dict(t=20, b=30, l=60, r=20),
            height=380,
            showlegend=False,
        )

        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Chart 2 : Gauge Chart ─────────────────────────────────────────────────
    with chart_col2:
        st.markdown("#### 🎯 Risk Gauge — Major Disaster Probability")
 
        # Needle colour based on probability
        if prob_major > 70:
            needle_color = "#c0392b"
        elif prob_major > 50:
            needle_color = "#e67e22"
        elif prob_major > 30:
            needle_color = "#f1c40f"
        else:
            needle_color = "#27ae60"
 
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_major,
            number={
                "suffix": "%",
                "font": {"size": 40, "color": needle_color},
            },
            delta={
                "reference": 50,
                "increasing": {"color": "#e74c3c"},
                "decreasing": {"color": "#27ae60"},
                "font": {"size": 13},
            },
            title={
                "text": "Probability of Major Disaster",
                "font": {"size": 14, "color": "#555555"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#aaaaaa",
                    "tickfont": {"color": "#666666", "size": 11},
                    "nticks": 11,
                },
                "bar": {
                    "color": needle_color,
                    "thickness": 0.25,
                },
                "bgcolor": "#ffffff",
                "borderwidth": 1,
                "bordercolor": "#dddddd",
                # Colour zones — light pastel fills
                "steps": [
                    {"range": [0,  30], "color": "#d5f5e3"},   # light green
                    {"range": [30, 50], "color": "#fef9e7"},   # light yellow
                    {"range": [50, 70], "color": "#fdebd0"},   # light orange
                    {"range": [70,100], "color": "#fadbd8"},   # light red
                ],
                "threshold": {
                    "line": {"color": "#555555", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        ))
 
        fig_gauge.update_layout(
            paper_bgcolor="#f8f9fa",
            font=dict(color="#333333"),
            margin=dict(t=60, b=20, l=40, r=40),
            height=380,
        )
 
        # Zone legend below gauge
        st.plotly_chart(fig_gauge, use_container_width=True)
        leg_c1, leg_c2, leg_c3, leg_c4 = st.columns(4)
        leg_c1.markdown("<div style='background:#d5f5e3;border-radius:6px;padding:4px 8px;text-align:center;font-size:12px;color:#1e8449'>🟢 Low<br>0–30%</div>",    unsafe_allow_html=True)
        leg_c2.markdown("<div style='background:#fef9e7;border-radius:6px;padding:4px 8px;text-align:center;font-size:12px;color:#b7950b'>🟡 Caution<br>30–50%</div>", unsafe_allow_html=True)
        leg_c3.markdown("<div style='background:#fdebd0;border-radius:6px;padding:4px 8px;text-align:center;font-size:12px;color:#ca6f1e'>🟠 High<br>50–70%</div>",    unsafe_allow_html=True)
        leg_c4.markdown("<div style='background:#fadbd8;border-radius:6px;padding:4px 8px;text-align:center;font-size:12px;color:#c0392b'>🔴 Critical<br>70–100%</div>", unsafe_allow_html=True)
    # ── Summary metrics ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📋 Risk Summary")

    econ_risk  = ("🔴 HIGH"   if estimated_economic_loss_usd > 8859589
             else "🟡 MEDIUM" if estimated_economic_loss_usd > 4932089
             else "🟢 LOW")
    infra_risk = ("🔴 HIGH"   if infrastructure_damage_index > 0.80
             else "🟡 MEDIUM" if infrastructure_damage_index > 0.47
             else "🟢 LOW")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("💰 Economic Loss Risk",    econ_risk,  f"${estimated_economic_loss_usd:,.0f}")
    m2.metric("🏗️ Infrastructure Risk",  infra_risk, f"{infrastructure_damage_index:.2f}")
    m3.metric("🚨 Major Disaster Prob.",  f"{prob_major}%")
    m4.metric("✅ Not Major Prob.",       f"{prob_not_major}%")
