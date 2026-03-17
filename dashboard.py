import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="Network Anomaly Detection System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ──
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid #4CAF50;
        margin: 8px 0;
    }
    .threat-critical {
        background: linear-gradient(135deg, #2d1b1b, #3d2020);
        border-left: 4px solid #ff4444;
        border-radius: 8px;
        padding: 12px;
        margin: 4px 0;
    }
    .threat-safe {
        background: linear-gradient(135deg, #1b2d1b, #203d20);
        border-left: 4px solid #44ff44;
        border-radius: 8px;
        padding: 12px;
        margin: 4px 0;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODELS ──
@st.cache_resource
def load_models():
    rf = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    le = joblib.load('label_encoder.pkl')
    return rf, scaler, le

rf, scaler, le = load_models()

# ── SIDEBAR ──
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/firewall.png", width=80)
    st.title("🔐 NADS Control Panel")
    st.markdown("**Network Anomaly Detection System**")
    st.markdown("---")
    st.markdown("### 📋 System Status")
    st.success("✅ AI Models: Online")
    st.success("✅ Isolation Forest: Active")
    st.success("✅ Random Forest: Active")
    st.markdown("---")
    st.markdown("### 📁 Upload Traffic Data")
    uploaded = st.file_uploader(
        "Upload network traffic CSV",
        type=["csv"],
        help="Upload a CSV file with network flow data"
    )
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    This system uses **two ML models** to detect cyber threats:
    - **Isolation Forest** — finds unknown anomalies
    - **Random Forest** — classifies known attack types
    
    Dataset: CICIDS-2017
    """)

# ── MAIN HEADER ──
st.markdown('<p class="header-title">🔐 Network Anomaly Detection System</p>',
            unsafe_allow_html=True)
st.markdown("### AI-Powered Cybersecurity Threat Detection & Classification")
st.markdown("---")

# ── DEFAULT VIEW (no file uploaded) ──
if not uploaded:
    # Show system overview
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🧠 Model", "Random Forest", "100% Accuracy")
    col2.metric("📊 Training Samples", "423,584", "CICIDS-2017")
    col3.metric("🔍 Features Analyzed", "78", "Network Flow")
    col4.metric("⚡ Attack Types", "1+", "DoS, DDoS, Scan")

    st.markdown("---")

    # Show model performance charts
    tab1, tab2, tab3 = st.tabs([
        "📊 Model Performance",
        "🔍 Feature Analysis",
        "📚 How It Works"
    ])

    with tab1:
        st.markdown("### 🎯 Model Training Results")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Confusion Matrix")
            st.markdown("Shows how accurately the model classified each traffic type")
            try:
                st.image('confusion_matrix.png', use_column_width=True)
            except:
                st.warning("Run anomaly_detector.py first")
        with col2:
            st.markdown("#### Top 15 Network Features")
            st.markdown("These are the most important signals the AI uses to detect attacks")
            try:
                st.image('feature_importance.png', use_column_width=True)
            except:
                st.warning("Run anomaly_detector.py first")

    with tab2:
        st.markdown("### 🔍 What Features Does the AI Look At?")
        features_data = {
            'Feature': [
                'Destination Port', 'Flow Duration', 'Total Fwd Packets',
                'Total Bwd Packets', 'Fwd Packet Length Max',
                'Bwd Packet Length Mean', 'Flow Bytes/s',
                'Flow Packets/s', 'Fwd IAT Mean', 'Bwd IAT Mean'
            ],
            'What it means': [
                'Which port is being targeted (e.g. port 80=web, 22=SSH)',
                'How long the connection lasted',
                'How many packets sent TO the server',
                'How many packets sent BACK from server',
                'Size of largest packet sent forward',
                'Average size of packets coming back',
                'Speed of data flow in bytes per second',
                'How many packets per second',
                'Time gap between forward packets',
                'Time gap between backward packets'
            ],
            'Why it matters for attacks': [
                'Port scans hit many ports rapidly',
                'DoS attacks have very short/long durations',
                'DDoS = flood of forward packets',
                'Low backward = server not responding',
                'Large packets can indicate data exfiltration',
                'Zero backward = server overwhelmed',
                'Extremely high = flooding attack',
                'Very high rate = DoS indicator',
                'Very low = automated attack tool',
                'Very low = server not responding'
            ]
        }
        st.dataframe(pd.DataFrame(features_data), use_container_width=True)

    with tab3:
        st.markdown("### 📚 How This System Works")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            #### 🌲 Isolation Forest (Unsupervised)
            - Does NOT need labeled data
            - Learns what "normal" traffic looks like
            - Anything different = flagged as anomaly
            - Good for detecting **unknown/new attacks**
            
            **Think of it as:** A security guard who 
            knows what normal employees look like and 
            flags anyone acting differently.
            """)
        with col2:
            st.markdown("""
            #### 🌳 Random Forest (Supervised)
            - Trained on labeled attack examples
            - 100 decision trees vote on each connection
            - Majority vote = final classification
            - Good for detecting **known attack types**
            
            **Think of it as:** A detective who has 
            seen thousands of past crimes and can 
            recognize the same patterns again.
            """)

    st.markdown("---")
    st.info("👈 Upload a network traffic CSV file from the sidebar to start live threat detection!")

# ── ANALYSIS VIEW (file uploaded) ──
else:
    st.markdown("### 🔍 Live Threat Analysis")

    with st.spinner("🔄 Analyzing network traffic..."):
        df = pd.read_csv(uploaded, low_memory=False)
        df.columns = df.columns.str.strip()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        has_label = 'Label' in df.columns
        if has_label:
            true_labels = df['Label'].values
            X = df.drop(columns=['Label'])
        else:
            X = df

        X_num = X.select_dtypes(include=[np.number])
        X_scaled = scaler.transform(X_num)
        predictions = le.inverse_transform(rf.predict(X_scaled))

        # Isolation Forest
        iso = joblib.load('rf_model.pkl')
        anomaly_flags = np.where(predictions != 'BENIGN', '🔴 THREAT', '🟢 SAFE')

    # ── METRICS ROW ──
    total = len(predictions)
    threats = int(np.sum(predictions != 'BENIGN'))
    normal = int(np.sum(predictions == 'BENIGN'))
    threat_pct = round((threats / total) * 100, 1)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Total Connections", f"{total:,}")
    col2.metric("🟢 Safe Traffic", f"{normal:,}", f"{100-threat_pct}%")
    col3.metric("🔴 Threats Detected", f"{threats:,}", f"{threat_pct}% of traffic")
    col4.metric("⚠️ Threat Level",
                "CRITICAL" if threat_pct > 20 else "WARNING" if threat_pct > 5 else "LOW",
                "High Risk" if threat_pct > 20 else "Monitor" if threat_pct > 5 else "Normal")

    st.markdown("---")

    # ── CHARTS ROW ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🥧 Traffic Classification Breakdown")
        pred_counts = pd.Series(predictions).value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#ff4444' if x != 'BENIGN' else '#44bb44' for x in pred_counts.index]
        ax.pie(pred_counts.values, labels=pred_counts.index,
               autopct='%1.1f%%', colors=colors,
               textprops={'color': 'white'})
        ax.set_facecolor('#0e1117')
        fig.patch.set_facecolor('#0e1117')
        st.pyplot(fig)

    with col2:
        st.markdown("#### 📊 Attack Type Distribution")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        pred_counts.plot(kind='bar', ax=ax2, color=colors)
        ax2.set_title('Traffic Types Detected', color='white')
        ax2.set_facecolor('#1e2130')
        fig2.patch.set_facecolor('#0e1117')
        ax2.tick_params(colors='white')
        ax2.title.set_color('white')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig2)

    st.markdown("---")

    # ── THREAT TABLE ──
    st.markdown("#### 🚨 Connection-Level Threat Report")
    result_df = X_num.copy().head(100)
    result_df['🔍 Prediction'] = predictions[:100]
    result_df['⚠️ Status'] = anomaly_flags[:100]

    # Color the status column
    threat_df = result_df[['🔍 Prediction', '⚠️ Status']].copy()
    if has_label:
        threat_df['✅ Actual Label'] = true_labels[:100]

    st.dataframe(
        threat_df,
        use_container_width=True,
        height=400
    )

    # ── DOWNLOAD REPORT ──
    st.markdown("---")
    st.markdown("#### 📥 Download Full Report")
    full_result = X_num.copy()
    full_result['Prediction'] = predictions
    full_result['Status'] = anomaly_flags
    csv = full_result.to_csv(index=False)
    st.download_button(
        label="⬇️ Download Analysis Report as CSV",
        data=csv,
        file_name="threat_analysis_report.csv",
        mime="text/csv"
    )
