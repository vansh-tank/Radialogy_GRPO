#!/usr/bin/env python3
"""
app.py — Two-Stage Radiology AI Clinical Workstation
================================================================================
Architecture:
  [Chest X-Ray Image] ──► [Stage 1: CNN Classifier] ──► [Findings Profile]
                                                              │
                                                              ▼
  [Doctor Chat & Report] ◄── [Stage 2: Qwen LLM with <think>] ◄─┘
================================================================================
"""

import os
import io
import time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import streamlit as st

# Import the core two-stage engine
from two_stage_pipeline import TwoStageRadiologyPipeline, CRITICAL_PATHOLOGIES

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="RadAI — Two-Stage Clinical Radiology Workstation",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Medical UI Styles
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    .pipeline-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 8px;
    }
    .badge-stage1 {
        background: rgba(14, 165, 233, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .badge-stage2 {
        background: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(192, 132, 252, 0.3);
    }
    
    .clinical-card {
        background: #131b2e;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.5);
    }
    
    .think-box {
        background: #0f172a;
        border-left: 4px solid #a855f7;
        padding: 14px 18px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        color: #cbd5e1;
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    
    .alert-banner {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 8px;
        padding: 12px 16px;
        color: #fca5a5;
        font-weight: 500;
        margin-bottom: 1rem;
    }
    
    .report-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #38bdf8;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 6px;
        margin-top: 10px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Initialize Pipeline in Session State
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing CNN Classifier & Qwen Reasoning Engine...")
def get_pipeline():
    return TwoStageRadiologyPipeline()

pipeline = get_pipeline()

# Sample Presets Configuration
SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_data")
PRESET_CASES = {
    "Case 1: Acute Heart Failure (Cardiomegaly + Edema + Effusion)": {
        "file": os.path.join(SAMPLE_DIR, "case_2_cardiomegaly_edema.png"),
        "indication": "68-year-old male with acute worsening dyspnea, orthopnea, and bilateral lower extremity pitting edema.",
        "hints": ["Cardiomegaly", "Edema", "Pleural Effusion"]
    },
    "Case 2: Post-Procedure Apical Pneumothorax": {
        "file": os.path.join(SAMPLE_DIR, "case_4_pneumothorax.png"),
        "indication": "45-year-old female with sudden right-sided pleuritic chest pain and desaturation following central venous line placement.",
        "hints": ["Pneumothorax"]
    },
    "Case 3: Community-Acquired Lobar Pneumonia": {
        "file": os.path.join(SAMPLE_DIR, "case_3_lobar_pneumonia.png"),
        "indication": "54-year-old male presenting with high fever, productive cough with purulent sputum, and right pleuritic pain for 4 days.",
        "hints": ["Consolidation", "Pneumonia"]
    },
    "Case 4: Normal Pre-operative Clearance": {
        "file": os.path.join(SAMPLE_DIR, "case_1_normal.png"),
        "indication": "35-year-old female undergoing pre-operative evaluation for elective orthopedic knee arthroscopy. No cardiopulmonary symptoms.",
        "hints": ["No Finding"]
    }
}

# ------------------------------------------------------------------------------
# Sidebar: Input & Case Selection
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🫁 RadAI Workstation")
    st.markdown("""
    **Two-Stage Radiology Architecture:**
    1. **Stage 1 (Vision):** CNN Classifier predicts pathologies & saliency.
    2. **Stage 2 (Reasoning):** Qwen LLM interprets findings with `<think>` CoT.
    """)
    st.divider()

    st.markdown("#### 1. Select or Upload Radiograph")
    input_source = st.radio("Input Source:", ["Preset Clinical Cases", "Upload Custom Radiograph"])

    active_image = None
    default_indication = "Routine examination."
    active_hints = None

    if input_source == "Preset Clinical Cases":
        selected_case_name = st.selectbox("Choose Preset Case:", list(PRESET_CASES.keys()))
        case_info = PRESET_CASES[selected_case_name]
        if os.path.exists(case_info["file"]):
            active_image = Image.open(case_info["file"])
        default_indication = case_info["indication"]
        active_hints = case_info["hints"]
    else:
        uploaded_file = st.file_uploader("Upload Chest Radiograph (PNG, JPG, DICOM):", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            active_image = Image.open(uploaded_file)
            default_indication = "Chest radiograph evaluation for acute thoracic symptoms."

    st.markdown("#### 2. Clinical Indication")
    indication_text = st.text_area("Patient History & Symptoms:", value=default_indication, height=110)

    confidence_threshold = st.slider("Diagnostic Positivity Threshold:", min_value=0.30, max_value=0.80, value=0.50, step=0.05)

    run_pipeline_btn = st.button("🚀 Run Two-Stage Pipeline", type="primary", use_container_width=True)

# ------------------------------------------------------------------------------
# Main Dashboard Header
# ------------------------------------------------------------------------------
st.markdown("""
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.5rem;">
    <div>
        <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700; color: #f8fafc;">
            Chest X-Ray Reasoning Workstation
        </h1>
        <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 0.95rem;">
            Coupled CNN Classifier & Clinical Reasoning LLM for Automated Radiograph Diagnosis
        </p>
    </div>
    <div>
        <span class="pipeline-badge badge-stage1">Stage 1: CNN Vision</span>
        <span class="pipeline-badge badge-stage2">Stage 2: Qwen Reasoning LLM</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Processing Pipeline Execution
# ------------------------------------------------------------------------------
if "pipeline_result" not in st.session_state or run_pipeline_btn:
    if active_image is not None:
        with st.spinner("Executing Stage 1 (CNN Classification) & Stage 2 (Clinical Reasoning)..."):
            time.sleep(0.4) # smooth UX
            result = pipeline.process_case(
                image_input=active_image,
                indication=indication_text,
                preset_hints=active_hints
            )
            st.session_state["pipeline_result"] = result
            st.session_state["chat_history"] = []
    else:
        st.info("👈 Please select a preset case or upload a chest radiograph from the sidebar to begin.")
        st.stop()

result = st.session_state.get("pipeline_result")
if not result:
    st.stop()

# ------------------------------------------------------------------------------
# Urgent Clinical Alerts
# ------------------------------------------------------------------------------
if result["critical_alerts"]:
    for alert in result["critical_alerts"]:
        st.markdown(f"""
        <div class="alert-banner">
            🚨 <strong>CRITICAL FINDING:</strong> {alert}
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Two Column Layout: Stage 1 (Vision) & Stage 2 (Reasoning LLM)
# ------------------------------------------------------------------------------
col_stage1, col_stage2 = st.columns([1.1, 1.3], gap="large")

# ==============================================================================
# LEFT COLUMN: STAGE 1 (CNN VISION CLASSIFIER)
# ==============================================================================
with col_stage1:
    st.markdown("""
    <div style="display: flex; align-items: center; margin-bottom: 0.75rem;">
        <span class="pipeline-badge badge-stage1">Stage 1</span>
        <h3 style="margin: 0; font-size: 1.25rem;">Vision Classifier & Saliency</h3>
    </div>
    """, unsafe_allow_html=True)

    # Image tabs: Original vs Saliency Heatmap
    tab_orig, tab_saliency = st.tabs(["📸 Original Radiograph", "🔥 Attention Heatmap (Grad-CAM)"])
    
    with tab_orig:
        st.image(result["image"], caption="Input Chest Radiograph", use_container_width=True)

    with tab_saliency:
        # Overlay saliency heatmap on grayscale image
        img_arr = np.array(result["image"].convert("L"), dtype=np.float32)
        h, w = img_arr.shape
        sal_resized = np.array(Image.fromarray(result["saliency_map"]).resize((w, h), resample=Image.BILINEAR))
        
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="#0b0f19")
        ax.imshow(img_arr, cmap="gray")
        ax.imshow(sal_resized, cmap="jet", alpha=0.45)
        ax.axis("off")
        buf = io.BytesIO()
        plt.tight_layout(pad=0)
        plt.savefig(buf, format="png", bbox_inches="tight", facecolor="#0b0f19")
        buf.seek(0)
        st.image(buf, caption=f"Anatomical Attention Focal Zone: {result['top_pathology']}", use_container_width=True)
        plt.close(fig)

    # Multi-label probability meters
    st.markdown("<div class='clinical-card'>", unsafe_allow_html=True)
    st.markdown("#### CheXpert Pathology Probabilities")
    
    for path, prob in result["sorted_findings"][:7]:
        pct = int(prob * 100)
        bar_color = "#ef4444" if prob >= confidence_threshold and path in CRITICAL_PATHOLOGIES else ("#38bdf8" if prob >= confidence_threshold else "#64748b")
        
        col_lbl, col_pct = st.columns([3, 1])
        with col_lbl:
            badge_icon = "⚠️" if prob >= confidence_threshold and path in CRITICAL_PATHOLOGIES else ("✅" if prob < confidence_threshold else "🔍")
            st.markdown(f"**{badge_icon} {path}**")
        with col_pct:
            st.markdown(f"<span style='color: {bar_color}; font-weight: 700;'>{pct}%</span>", unsafe_allow_html=True)
            
        st.progress(prob)

    st.markdown("</div>", unsafe_allow_html=True)

    # Generated text profile passed from Stage 1 to Stage 2
    with st.expander("📄 View Stage-1 Structured Text Profile passed to LLM"):
        st.code(result["findings_profile"], language="text")


# ==============================================================================
# RIGHT COLUMN: STAGE 2 (REASONING LLM & REPORT)
# ==============================================================================
with col_stage2:
    st.markdown("""
    <div style="display: flex; align-items: center; margin-bottom: 0.75rem;">
        <span class="pipeline-badge badge-stage2">Stage 2</span>
        <h3 style="margin: 0; font-size: 1.25rem;">Qwen Clinical Reasoning LLM</h3>
    </div>
    """, unsafe_allow_html=True)

    # Expandable Diagnostic Chain-of-Thought (<think>)
    st.markdown("#### 🧠 Diagnostic Reasoning Chain (`<think>`)")
    st.markdown(f"""
    <div class="think-box">
        {result['clinical_reasoning'].replace(chr(10), '<br>')}
    </div>
    """, unsafe_allow_html=True)

    # Official Radiology Report
    st.markdown("<div class='clinical-card'>", unsafe_allow_html=True)
    st.markdown("### 📋 Final Structured Radiology Report")
    
    st.markdown("<div class='report-title'>CLINICAL INDICATION</div>", unsafe_allow_html=True)
    st.write(indication_text)

    st.markdown("<div class='report-title'>FINDINGS</div>", unsafe_allow_html=True)
    st.write(result["findings"])

    st.markdown("<div class='report-title'>IMPRESSION</div>", unsafe_allow_html=True)
    st.write(result["impression"])
    
    st.markdown("</div>", unsafe_allow_html=True)

    # Copy / Download Report
    st.download_button(
        label="📥 Download Clinical Report (Markdown)",
        data=result["full_report"],
        file_name="radiology_report.md",
        mime="text/markdown",
        use_container_width=True
    )

# ------------------------------------------------------------------------------
# Bottom Section: Interactive Physician Chat (Ask LLM about the findings)
# ------------------------------------------------------------------------------
st.divider()
st.markdown("### 💬 Interactive Physician Q&A (Multi-turn Chat)")
st.caption("Ask clinical questions, explore differential diagnoses, or request follow-up recommendations based on the findings.")

chat_container = st.container()

# Pre-populated quick prompt buttons
col_q1, col_q2, col_q3 = st.columns(3)
with col_q1:
    if st.button("❓ Why did you suspect this diagnosis?", use_container_width=True):
        st.session_state["chat_history"].append({"role": "user", "text": "Why did you suspect this diagnosis based on the imaging?"})
        reply = pipeline.stage2.answer_doctor_query("why", result)
        st.session_state["chat_history"].append({"role": "assistant", "text": reply})

with col_q2:
    if st.button("🔍 Are there signs of pneumothorax / tension?", use_container_width=True):
        st.session_state["chat_history"].append({"role": "user", "text": "Are there signs of pneumothorax or tension physiology?"})
        reply = pipeline.stage2.answer_doctor_query("pneumothorax tension", result)
        st.session_state["chat_history"].append({"role": "assistant", "text": reply})

with col_q3:
    if st.button("🩺 What follow-up imaging is recommended?", use_container_width=True):
        st.session_state["chat_history"].append({"role": "user", "text": "What follow-up imaging or clinical actions do you recommend?"})
        reply = pipeline.stage2.answer_doctor_query("follow up recommendation CT", result)
        st.session_state["chat_history"].append({"role": "assistant", "text": reply})

# Display conversation
for msg in st.session_state.get("chat_history", []):
    if msg["role"] == "user":
        st.chat_message("user").write(msg["text"])
    else:
        st.chat_message("assistant").write(msg["text"])

# Free-form input
user_query = st.chat_input("Type your question to the radiology reasoning model...")
if user_query:
    st.session_state["chat_history"].append({"role": "user", "text": user_query})
    reply = pipeline.stage2.answer_doctor_query(user_query, result)
    st.session_state["chat_history"].append({"role": "assistant", "text": reply})
    st.rerun()
