import os
import gdown
import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import preprocess_input
from PIL import Image
from fpdf import FPDF
import tempfile
import datetime

st.set_page_config(
    page_title="PneumoAI - Clinical Diagnostic System",
    page_icon="🫁",
    layout="wide"
)

MODEL_PATH = "resnet50_optimized.keras"
FILE_ID = "17WwxhrteXg-WTSWWNvkh7GZ7K_1wpnl2"

@st.cache_resource
def load_pneumonia_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading Optimized ResNet50 model from cloud storage..."):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    model = load_model(MODEL_PATH)
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer("conv5_block3_out").output, model.output]
    )
    return model, grad_model

def compute_gradcam(img_array, grad_model, prob):
    base_img = img_array.astype("uint8")

    # ১. যদি Normal (< 45%) হয়, তবে কোনো রঙ ছাড়াই একদম পরিষ্কার X-Ray দেখাবে
    if prob < 0.45:
        return base_img.copy(), 0.0

    # ২. Positive / Borderline হলে সঠিক Class-Discriminative Grad-CAM বের করা
    inp = np.expand_dims(preprocess_input(img_array.copy()), axis=0)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(inp)
        loss = preds[:, 0]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(tf.multiply(weights, conv_out[0]), axis=-1).numpy()

    cam = np.maximum(cam, 0)
    heatmap = cv2.resize(cam / (np.max(cam) + 1e-8), (224, 224), interpolation=cv2.INTER_CUBIC)
    heatmap = np.maximum(heatmap, 0)
    heatmap = cv2.GaussianBlur(heatmap, (11, 11), 0)

    # ৩. ফুসফুসের বাইরের বর্ডার/কর্নার/ডায়াফ্রাম নয়েজ বাদ দেওয়ার অ্যানাটমিক্যাল মাস্ক
    lung_mask = np.zeros((224, 224), dtype=np.float32)
    lung_mask[24:172, 28:194] = 1.0
    lung_mask = cv2.GaussianBlur(lung_mask, (29, 29), 0)
    heatmap = heatmap * lung_mask

    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)

    # ৪. Gamma sharpening: দুর্বল সাইড-নয়েজ মুছে মূল ইনফেকশন জায়গাটিকে স্পষ্ট করে
    heatmap = np.power(heatmap, 1.7)

    # ৫. শুধুমাত্র মূল ইনফেকশন অংশেই (threshold > 0.48) রঙ বসানো, সুস্থ ফুসফুস পরিষ্কার রাখা
    threshold = 0.48
    active_mask = heatmap > threshold
    affected_pct = float(np.mean(active_mask) * 100)

    hmap_uint8 = np.uint8(255 * heatmap)
    jet = cv2.cvtColor(cv2.applyColorMap(hmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

    alpha = np.clip((heatmap - threshold) / (1.0 - threshold), 0.0, 1.0) * 0.65
    alpha = alpha[:, :, np.newaxis]
    overlay = (base_img * (1.0 - alpha) + jet * alpha).astype("uint8")

    return overlay, affected_pct

def get_severity_label(prob, affected_pct):
    if prob < 0.45:
        return "None (Healthy Lung Field)"
    elif affected_pct < 10.0:
        return "Focal / Mild Consolidation"
    elif affected_pct < 22.0:
        return "Moderate Lobar Involvement"
    else:
        return "Extensive / Severe Consolidation"

def generate_pdf_report(p_name, p_id, p_age, prob, tier, severity, recommendation, affected_pct, orig_pil, cam_np):
    pdf = FPDF()
    pdf.add_page()
    
    # Header Banner
    pdf.set_fill_color(24, 58, 90)
    pdf.rect(0, 0, 210, 28, 'F')
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 12, "PneumoAI Clinical Radiology & Explainable AI Report", ln=True, align="C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | Model: Optimized ResNet50 (AUC: 0.9705)", ln=True, align="C")
    pdf.ln(12)

    # 1. Patient Information
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Patient Information", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(95, 7, f"Patient Name: {p_name}", border=1)
    pdf.cell(95, 7, f"Patient ID: {p_id}", border=1, ln=True)
    pdf.cell(95, 7, f"Age / Sex: {p_age}", border=1)
    pdf.cell(95, 7, "Modality: Chest X-Ray (PA/AP View)", border=1, ln=True)
    pdf.ln(6)

    # 2. AI Diagnostic Summary
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. AI Diagnostic & Calibration Summary", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(95, 7, f"Pneumonia Probability: {prob*100:.2f}%", border=1)
    pdf.cell(95, 7, f"Clinical Triage Tier: {tier}", border=1, ln=True)
    pdf.cell(95, 7, f"Highlighted Lung Region: {affected_pct:.1f}%", border=1)
    pdf.cell(95, 7, f"Radiological Extent: {severity}", border=1, ln=True)
    pdf.cell(190, 7, "XAI Localization Method: Thresholded Grad-CAM (conv5_block3_out)", border=1, ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 11)
    pdf.multi_cell(0, 7, f"Clinical Action Note: {recommendation}", border=1)
    pdf.ln(6)

    # 3. Visual Localization
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "3. Radiograph & Grad-CAM Visual Localization", ln=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f1, tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f2:
        orig_pil.resize((224, 224)).save(f1.name)
        Image.fromarray(cam_np).save(f2.name)
        y_pos = pdf.get_y()
        pdf.image(f1.name, x=20, y=y_pos, w=75)
        pdf.image(f2.name, x=115, y=y_pos, w=75)
    
    pdf.ln(80)
    pdf.set_font("Arial", "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5, "Disclaimer: AI-assisted clinical decision-support tool. Must be verified by a certified radiologist.")
    return bytes(pdf.output())

# App UI
st.title("🫁 PneumoAI: Explainable Pneumonia Detection & Clinical Triage")
st.markdown("**Team:** Khan Abid Pias, Al Arafat Ovi & Saiful Islam Shova | **Supervisor:** Ratul Mandal")

with st.sidebar:
    st.header("📋 Patient Details")
    p_name = st.text_input("Patient Name", "Rahim Uddin")
    p_id = st.text_input("Patient ID", "PX-2026-084")
    p_age = st.text_input("Age / Sex", "42Y / Male")
    st.markdown("---")
    st.info("**Model & XAI Specs:**\n- Architecture: Optimized ResNet50\n- Confident Accuracy: 93.65%\n- Calibration ECE: 0.0541\n- XAI: Thresholded Grad-CAM")

uploaded_file = st.file_uploader("Upload Chest X-Ray Image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    model, grad_model = load_pneumonia_model()
    orig_pil = Image.open(uploaded_file).convert("RGB")
    resized_pil = orig_pil.resize((224, 224))
    img_arr = np.array(resized_pil, dtype=np.float32)
    
    inp = np.expand_dims(preprocess_input(img_arr.copy()), axis=0)
    prob = float(model.predict(inp, verbose=0)[0][0])
    overlay, affected_pct = compute_gradcam(img_arr, grad_model, prob)
    severity = get_severity_label(prob, affected_pct)
    
    if prob > 0.85:
        tier = "HIGH RISK (>85%)"
        color = "red"
        rec = "Strong radiological indicators of Pneumonia detected. Immediate medical consultation recommended."
    elif prob >= 0.45:
        tier = "UNCERTAIN / BORDERLINE (45%-85%)"
        color = "orange"
        rec = "Borderline confidence score. Flagged for mandatory secondary review by a senior radiologist."
    else:
        tier = "LOW RISK / NORMAL (<45%)"
        color = "green"
        rec = "No significant pneumonic consolidation detected. Correlate clinically if symptoms persist."

    col1, col2, col3 = st.columns([1, 1, 1.25])
    with col1:
        st.image(resized_pil, caption="Original Chest X-Ray", use_container_width=True)
    with col2:
        cap = "Clean Radiograph (No Lesion Detected)" if prob < 0.45 else "Grad-CAM Infection Localization"
        st.image(overlay, caption=cap, use_container_width=True)
    with col3:
        st.subheader("Diagnostic Assessment")
        m1, m2 = st.columns(2)
        m1.metric("Pneumonia Probability", f"{prob*100:.2f}%")
        m2.metric("Highlighted Lung Area", f"{affected_pct:.1f}%")
        
        if color == "red":
            st.error(f"**Triage Status:** {tier}")
        elif color == "orange":
            st.warning(f"**Triage Status:** {tier}")
        else:
            st.success(f"**Triage Status:** {tier}")
            
        st.write(f"**Radiological Extent:** {severity}")
        st.write(f"**Clinical Action Note:** {rec}")
        
        pdf_bytes = generate_pdf_report(p_name, p_id, p_age, prob, tier, severity, rec, affected_pct, orig_pil, overlay)
        st.download_button(
            "📄 Download Clinical PDF Report",
            data=pdf_bytes,
            file_name=f"PneumoAI_Report_{p_id}.pdf",
            mime="application/pdf"
        )
