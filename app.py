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

st.set_page_config(page_title="PneumoAI - Clinical Diagnostic System", page_icon="🫁", layout="wide")

MODEL_PATH = "resnet50_optimized.keras"
FILE_ID = "17WwxhrteXg-WTSWWNvkh7GZ7K_1wpnl2"

@st.cache_resource
def load_pneumonia_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading Optimized ResNet50 model from cloud storage..."):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    model = load_model(MODEL_PATH)
    grad_model = Model(inputs=model.inputs, outputs=[model.get_layer("conv5_block3_out").output, model.output])
    return model, grad_model

def compute_gradcam(img_array, grad_model):
    inp = np.expand_dims(preprocess_input(img_array.copy()), axis=0)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(inp)
        p = tf.clip_by_value(preds[:, 0], 1e-6, 1.0 - 1e-6)
        loss = tf.math.log(p / (1.0 - p))
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(tf.multiply(weights, conv_out[0]), axis=-1)
    cam = np.maximum(cam, 0)
    heatmap = cv2.resize(cam / (np.max(cam) + 1e-8), (224, 224))
    affected_pct = float(np.mean(heatmap > 0.5) * 100)
    hmap_uint8 = np.uint8(255 * heatmap)
    jet = cv2.cvtColor(cv2.applyColorMap(hmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_array.astype("uint8"), 0.58, jet, 0.42, 0)
    return overlay, affected_pct

def generate_pdf_report(p_name, p_id, p_age, prob, tier, recommendation, affected_pct, orig_pil, cam_np):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(24, 58, 90)
    pdf.rect(0, 0, 210, 28, 'F')
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 12, "PneumoAI Clinical Radiology & Explainable AI Report", ln=True, align="C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | Model: Optimized ResNet50 (AUC: 0.9705)", ln=True, align="C")
    pdf.ln(12)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Patient Information", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(95, 7, f"Patient Name: {p_name}", border=1)
    pdf.cell(95, 7, f"Patient ID: {p_id}", border=1, ln=True)
    pdf.cell(95, 7, f"Age / Sex: {p_age}", border=1)
    pdf.cell(95, 7, "Modality: Chest X-Ray (PA/AP View)", border=1, ln=True)
    pdf.ln(6)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. AI Diagnostic & Calibration Summary", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(95, 7, f"Pneumonia Probability: {prob*100:.2f}%", border=1)
    pdf.cell(95, 7, f"Clinical Triage Tier: {tier}", border=1, ln=True)
    pdf.cell(95, 7, f"Highlighted Lung Region: {affected_pct:.1f}%", border=1)
    pdf.cell(95, 7, "XAI Method: Grad-CAM (conv5_block3_out)", border=1, ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 11)
    pdf.multi_cell(0, 7, f"Clinical Action Note: {recommendation}", border=1)
    pdf.ln(6)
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

st.title("🫁 PneumoAI: Explainable Pneumonia Detection & Clinical Triage")
st.markdown("**Team:** Khan Abid Pias, Al Arafat Ovi & Saiful Islam Shova | **Supervisor:** Ratul Mandal")

with st.sidebar:
    st.header("📋 Patient Details")
    p_name = st.text_input("Patient Name", "Rahim Uddin")
    p_id = st.text_input("Patient ID", "PX-2026-084")
    p_age = st.text_input("Age / Sex", "42Y / Male")
    st.markdown("---")
    st.info("**Model Specs:**\n- Optimized ResNet50\n- Baseline Accuracy: 90.54%\n- Calibration ECE: 0.0541")

uploaded_file = st.file_uploader("Upload Chest X-Ray Image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    model, grad_model = load_pneumonia_model()
    orig_pil = Image.open(uploaded_file).convert("RGB")
    resized_pil = orig_pil.resize((224, 224))
    img_arr = np.array(resized_pil, dtype=np.float32)
    inp = np.expand_dims(preprocess_input(img_arr.copy()), axis=0)
    prob = float(model.predict(inp, verbose=0)[0][0])
    overlay, affected_pct = compute_gradcam(img_arr, grad_model)
    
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

    col1, col2, col3 = st.columns([1, 1, 1.2])
    with col1:
        st.image(resized_pil, caption="Original Chest X-Ray", use_container_width=True)
    with col2:
        st.image(overlay, caption="Grad-CAM Attention Heatmap", use_container_width=True)
    with col3:
        st.subheader("Diagnostic Assessment")
        st.metric("Pneumonia Probability", f"{prob*100:.2f}%")
        st.metric("Activated Lung Area", f"{affected_pct:.1f}%")
        if color == "red":
            st.error(f"**Triage Status:** {tier}")
        elif color == "orange":
            st.warning(f"**Triage Status:** {tier}")
        else:
            st.success(f"**Triage Status:** {tier}")
        st.write(f"**Clinical Note:** {rec}")
        pdf_bytes = generate_pdf_report(p_name, p_id, p_age, prob, tier, rec, affected_pct, orig_pil, overlay)
        st.download_button("📄 Download Clinical PDF Report", data=pdf_bytes, file_name=f"PneumoAI_Report_{p_id}.pdf", mime="application/pdf")
