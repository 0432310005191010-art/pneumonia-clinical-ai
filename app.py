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
        with st.spinner("Downloading Optimized ResNet50 model..."):
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
    model = load_model(MODEL_PATH)
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer("conv5_block3_out").output, model.output]
    )
    return model, grad_model

def create_anatomical_lung_mask():
    """বাম ও ডান ফুসফুসের ভেতরের সঠিক অংশের জন্য মাস্ক (কাঁধ, গলা ও বাইরের বর্ডার বাদ দিয়ে)"""
    mask = np.zeros((224, 224), dtype=np.float32)
    cv2.ellipse(mask, center=(73, 114), axes=(30, 54), angle=0, startAngle=0, endAngle=360, color=1.0, thickness=-1)
    cv2.ellipse(mask, center=(151, 114), axes=(30, 54), angle=0, startAngle=0, endAngle=360, color=1.0, thickness=-1)
    mask = cv2.GaussianBlur(mask, (25, 25), 0)
    if np.max(mask) > 0:
        mask = mask / np.max(mask)
    return mask

def compute_gradcam(img_array, grad_model, prob):
    base_img = img_array.astype("uint8")

    # Low Risk / Normal (< 45%) হলে কোনো রঙ ছাড়াই পরিষ্কার X-Ray দেখাবে
    if prob < 0.45:
        return base_img.copy(), 0.0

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

    lung_mask = create_anatomical_lung_mask()
    heatmap = heatmap * lung_mask

    if np.max(heatmap) > 0:
        heatmap = heatmap / np.max(heatmap)

    heatmap = np.power(heatmap, 1.35)
    threshold = 0.38
    binary_mask = (heatmap > threshold).astype(np.uint8)

    # প্রধান একটি মাত্র ইনফেকশন অঞ্চল (Dominant Lesion) রাখা এবং ছোট গৌণ দাগ বাদ দেওয়া
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels > 1:
        best_label = 1
        best_score = -1.0
        for lbl in range(1, num_labels):
            region_mask = (labels == lbl)
            # অঞ্চলের তীব্রতা ও আকারের ভিত্তিতে প্রধান ইনফেকশন নির্ণয়
            score = float(np.sum(heatmap[region_mask]))
            if score > best_score:
                best_score = score
                best_label = lbl
        primary_mask = (labels == best_label).astype(np.float32)
        primary_mask = cv2.GaussianBlur(primary_mask, (15, 15), 0)
        heatmap = heatmap * primary_mask
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)

    active_mask = heatmap > threshold
    affected_pct = float(np.mean(active_mask) * 100)

    hmap_uint8 = np.uint8(255 * heatmap)
    jet = cv2.cvtColor(cv2.applyColorMap(hmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

    alpha = np.clip((heatmap - threshold) / (1.0 - threshold), 0.0, 1.0) * 0.68
    alpha = alpha[:, :, np.newaxis]
    overlay = (base_img * (1.0 - alpha) + jet * alpha).astype("uint8")

    return overlay, affected_pct

def get_severity_label(prob, affected_pct):
    if prob < 0.45:
        return "None (Healthy Lung Field)"
    elif affected_pct < 8.0:
        return "Focal / Mild Consolidation"
    elif affected_pct < 18.0:
        return "Moderate Lobar Involvement"
    else:
        return "Extensive / Severe Consolidation"

def generate_pdf_report(p_name, p_id, p_age, prob, tier, severity, recommendation, affected_pct, orig_pil, cam_np):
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
    pdf.set_font("Arial", "", 10.5)
    pdf.cell(95, 7, f"Patient Name: {p_name}", border=1)
    pdf.cell(95, 7, f"Patient ID: {p_id}", border=1, ln=True)
    pdf.cell(95, 7, f"Age / Sex: {p_age}", border=1)
    pdf.cell(95, 7, "Modality: Chest X-Ray (PA/AP View)", border=1, ln=True)
    pdf.ln(6)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. AI Diagnostic & Calibration Summary", ln=True)
    pdf.set_font("Arial", "", 10.5)
    pdf.cell(95, 7, f"Pneumonia Probability: {prob*100:.2f}%", border=1)
    pdf.cell(95, 7, f"Triage Tier: {tier}", border=1, ln=True)
    pdf.cell(95, 7, f"Highlighted Lung Region: {affected_pct:.1f}%", border=1)
    pdf.cell(95, 7, f"Radiological Extent: {severity}", border=1, ln=True)
    pdf.cell(190, 7, "XAI Localization Method: Anatomically Masked Grad-CAM (conv5_block3_out)", border=1, ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 10.5)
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
    st.info("**Model & XAI Specs:**\n- Architecture: Optimized ResNet50\n- Confident Accuracy: 93.65%\n- Calibration ECE: 0.0541\n- XAI: Anatomically Masked Grad-CAM")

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
        tier = "BORDERLINE (45%-85%)"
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
