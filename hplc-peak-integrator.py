import streamlit as st
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.integrate import trapezoid
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="HPLC Peak Integrator", layout="wide")

st.title("🧪 HPLC Peak Integrator & Calibration Tool")
st.markdown("Automated peak detection, Area Under Curve (AUC) integration, and standard calibration curve fitting.")

# --- SIDEBAR: Parameters & Setup ---
st.sidebar.header("1. Detection Parameters")
prominence = st.sidebar.slider("Peak Prominence (mAU)", 0.01, 1.0, 0.1, step=0.01)
distance = st.sidebar.slider("Min Distance between peaks (pts)", 5, 100, 20)

st.sidebar.header("2. Mock Data Generator")
use_mock_data = st.sidebar.checkbox("Use Mock HPLC Data", value=True)

# --- STEP 1: Load or Generate Data ---
@st.cache_data
def generate_mock_hplc():
    time = np.linspace(0, 10, 1000)
    # Generate 3 Gaussian peaks (Retention times: 2.0, 5.0, 7.5 min)
    peak1 = 0.8 * np.exp(-((time - 2.0) ** 2) / (2 * 0.15 ** 2))
    peak2 = 1.5 * np.exp(-((time - 5.0) ** 2) / (2 * 0.25 ** 2))
    peak3 = 0.5 * np.exp(-((time - 7.5) ** 2) / (2 * 0.20 ** 2))
    noise = np.random.normal(0, 0.01, len(time))
    baseline = 0.02 * time + 0.05
    absorbance = peak1 + peak2 + peak3 + baseline + noise
    return pd.DataFrame({"Time (min)": time, "Absorbance (mAU)": absorbance})

if use_mock_data:
    df = generate_mock_hplc()
else:
    uploaded_file = st.file_uploader("Upload HPLC CSV (Time, Absorbance)", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV file or check 'Use Mock HPLC Data' in the sidebar.")
        st.stop()

x = df.iloc[:, 0].values  # Time
y = df.iloc[:, 1].values  # Absorbance

# --- STEP 2: Scipy Peak Detection & Integration ---
peaks, properties = signal.find_peaks(y, prominence=prominence, distance=distance)

peak_data = []
for i, p in enumerate(peaks):
    # Determine local boundaries around peak for trapezoidal integration
    left_base = properties["left_bases"][i]
    right_base = properties["right_bases"][i]
    
    time_slice = x[left_base:right_base]
    abs_slice = y[left_base:right_base]
    
    # Baseline correction for local peak area
    baseline_slice = np.linspace(abs_slice[0], abs_slice[-1], len(abs_slice))
    net_abs = np.maximum(0, abs_slice - baseline_slice)
    
    # AUC calculation using SciPy
    auc = trapezoid(net_abs, time_slice)
    
    peak_data.append({
        "Peak #": i + 1,
        "Retention Time (min)": round(x[p], 3),
        "Height (mAU)": round(y[p], 4),
        "Area (mAU·min)": round(auc, 4),
        "Left Index": left_base,
        "Right Index": right_base
    })

results_df = pd.DataFrame(peak_data)

# --- STEP 3: Plotly Visualization ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chromatogram Analysis")
    fig = go.Figure()

    # Signal Line
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Absorbance", line=dict(color="#1f77b4")))

    # Detected Peak Markers
    if len(peaks) > 0:
        fig.add_trace(go.Scatter(
            x=x[peaks], y=y[peaks],
            mode="markers+text",
            name="Detected Peaks",
            marker=dict(size=10, color="red", symbol="x"),
            text=[f"P{i+1}" for i in range(len(peaks))],
            textposition="top center"
        ))

        # Highlight Peak Areas
        for row in peak_data:
            l, r = row["Left Index"], row["Right Index"]
            fig.add_trace(go.Scatter(
                x=x[l:r], y=y[l:r],
                fill='tozeroy',
                mode='none',
                name=f"Peak {row['Peak #']} Area",
                showlegend=False
            ))

    fig.update_layout(
        xaxis_title="Time (min)",
        yaxis_title="Absorbance (mAU)",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Integration Results")
    if not results_df.empty:
        st.dataframe(results_df[["Peak #", "Retention Time (min)", "Height (mAU)", "Area (mAU·min)"]], hide_index=True)
    else:
        st.warning("No peaks detected. Lower the prominence threshold in the sidebar.")

# --- STEP 4: Standard Calibration Curve Builder ---
st.markdown("---")
st.subheader("📈 Standard Calibration Curve")

cal_col1, cal_col2 = st.columns(2)

with cal_col1:
    st.write("Input Standard Calibration Data:")
    default_cal = pd.DataFrame({
        "Concentration (mg/L)": [10.0, 25.0, 50.0, 100.0, 200.0],
        "Peak Area (mAU·min)": [0.08, 0.21, 0.43, 0.85, 1.71]
    })
    cal_data = st.data_editor(default_cal, num_rows="dynamic")

with cal_col2:
    conc = cal_data["Concentration (mg/L)"].values.reshape(-1, 1)
    area = cal_data["Peak Area (mAU·min)"].values
    
    if len(conc) >= 2:
        model = LinearRegression()
        model.fit(conc, area)
        r_sq = model.score(conc, area)
        slope = model.coef_[0]
        intercept = model.intercept_
        
        st.metric("Linear Fit equation", f"Area = {slope:.4f} × Conc + {intercept:.4f}")
        st.metric("R² Score", f"{r_sq:.4f}")
        
        # Plot calibration curve
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=conc.flatten(), y=area, mode="markers", name="Standards", marker=dict(size=8, color="blue")))
        
        fit_x = np.linspace(conc.min(), conc.max(), 50)
        fit_y = model.predict(fit_x.reshape(-1, 1))
        fig_cal.add_trace(go.Scatter(x=fit_x, y=fit_y, mode="lines", name="Linear Fit", line=dict(color="red", dash="dash")))
        
        fig_cal.update_layout(xaxis_title="Concentration (mg/L)", yaxis_title="Peak Area (mAU·min)", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_cal, use_container_width=True)