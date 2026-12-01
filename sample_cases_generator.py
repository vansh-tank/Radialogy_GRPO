#!/usr/bin/env python3
"""
sample_cases_generator.py
Generates realistic anatomical Chest X-Ray sample images with specific clinical pathologies
so that the two-stage pipeline can be run and tested immediately on local disk.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")
os.makedirs(SAMPLE_DIR, exist_ok=True)

def create_base_cxr(width=512, height=512):
    """Generates base anatomical silhouette of thorax: chest wall, ribs, mediastinum, diaphragm."""
    # Thoracic cavity background (dark)
    img = np.zeros((height, width), dtype=np.float32) + 25.0
    
    # Soft tissue shoulders and neck gradient
    y, x = np.ogrid[:height, :width]
    
    # Mediastinum / Spine central column (white/dense)
    spine = np.exp(-((x - width / 2) ** 2) / (2 * (28 ** 2))) * 120.0
    img += spine
    
    # Left and Right Lung Fields (darker radiolucent areas)
    # Right lung (anatomical right = viewer's left)
    r_center_x, r_center_y = width * 0.32, height * 0.44
    r_lung = np.exp(-(((x - r_center_x) / 75) ** 2 + ((y - r_center_y) / 125) ** 2))
    # Left lung (anatomical left = viewer's right)
    l_center_x, l_center_y = width * 0.68, height * 0.44
    l_lung = np.exp(-(((x - l_center_x) / 75) ** 2 + ((y - l_center_y) / 120) ** 2))
    
    # Subtractive lung radiolucency (dark air in lungs)
    lung_mask = (r_lung + l_lung)
    img = img - lung_mask * 15.0
    
    # Diaphragm domes (dome shaped curves)
    r_diaphragm = 1.0 / (1.0 + np.exp((y - (height * 0.68 - ((x - r_center_x) ** 2) / 250)) / 10.0))
    l_diaphragm = 1.0 / (1.0 + np.exp((y - (height * 0.70 - ((x - l_center_x) ** 2) / 250)) / 10.0))
    img += (1.0 - r_diaphragm) * 80.0
    img += (1.0 - l_diaphragm) * 75.0
    
    # Rib contours (horizontal curved bands)
    for rib_y in range(int(height * 0.22), int(height * 0.65), 38):
        rib = np.exp(-((y - (rib_y + np.sin((x - width/2)/60) * 12)) ** 2) / 16.0) * 22.0
        img += rib
        
    return img

def save_case(img_arr, filename, title=""):
    img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_arr).filter(ImageFilter.GaussianBlur(radius=1.2))
    path = os.path.join(SAMPLE_DIR, filename)
    pil_img.save(path)
    print(f"Generated sample image: {path} ({title})")
    return path

def generate_all_samples():
    y, x = np.ogrid[:512, :512]
    
    # 1. Normal Screening Radiograph
    base_normal = create_base_cxr()
    # Normal cardiac silhouette (CTR ~ 0.44)
    heart_normal = np.exp(-(((x - 280) / 45) ** 2 + ((y - 310) / 55) ** 2)) * 140.0
    normal_img = base_normal + heart_normal
    save_case(normal_img, "case_1_normal.png", "Normal Healthy Screening")
    
    # 2. Acute Heart Failure (Cardiomegaly + Pulmonary Edema + Bilateral Effusions)
    base_chf = create_base_cxr()
    # Enlarged heart (CTR > 0.60)
    heart_large = np.exp(-(((x - 300) / 78) ** 2 + ((y - 325) / 70) ** 2)) * 160.0
    # Perihilar batwing haze (edema)
    edema_r = np.exp(-(((x - 200) / 50) ** 2 + ((y - 250) / 50) ** 2)) * 65.0
    edema_l = np.exp(-(((x - 320) / 50) ** 2 + ((y - 250) / 50) ** 2)) * 65.0
    # Bilateral costophrenic angle blunting (effusion)
    effusion_r = np.exp(-(((x - 120) / 45) ** 2 + ((y - 370) / 35) ** 2)) * 90.0
    effusion_l = np.exp(-(((x - 395) / 45) ** 2 + ((y - 380) / 35) ** 2)) * 90.0
    chf_img = base_chf + heart_large + edema_r + edema_l + effusion_r + effusion_l
    save_case(chf_img, "case_2_cardiomegaly_edema.png", "Cardiomegaly & Acute Edema")
    
    # 3. Lobar Pneumonia (Dense Right Lower Lobe Consolidation)
    base_pneumonia = create_base_cxr()
    heart = np.exp(-(((x - 280) / 45) ** 2 + ((y - 310) / 55) ** 2)) * 130.0
    # Focal alveolar consolidation in RLL
    consolidation = np.exp(-(((x - 180) / 52) ** 2 + ((y - 315) / 45) ** 2)) * 115.0
    pneumonia_img = base_pneumonia + heart + consolidation
    save_case(pneumonia_img, "case_3_lobar_pneumonia.png", "Right Lower Lobe Pneumonia")
    
    # 4. Apical Pneumothorax
    base_ptx = create_base_cxr()
    heart = np.exp(-(((x - 280) / 45) ** 2 + ((y - 310) / 55) ** 2)) * 130.0
    # Right apex air hyperlucency (very dark apex with sharp visceral pleural line)
    ptx_hyperlucency = - np.exp(-(((x - 150) / 40) ** 2 + ((y - 140) / 40) ** 2)) * 30.0
    # Pleural edge line
    pleural_line = np.exp(-(((x - (190 + (y - 160)*0.2)) / 3) ** 2)) * ((y > 100) & (y < 220)) * 60.0
    ptx_img = base_ptx + heart + ptx_hyperlucency + pleural_line
    save_case(ptx_img, "case_4_pneumothorax.png", "Right Apical Pneumothorax")

if __name__ == "__main__":
    generate_all_samples()
