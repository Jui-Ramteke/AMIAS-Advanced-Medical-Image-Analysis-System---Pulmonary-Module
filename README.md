# 🛡️ AMIAS: Clinical Decision Support System (Pulmonary Module)

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00.svg?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-FF4B4B.svg?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**AMIAS (Advanced Medical Image Analysis System)** is an industry-grade AI radiology assistant. This repository contains the **Pulmonary Module**, explicitly designed to detect Pneumonia from Chest X-Rays using fine-tuned Deep Learning architecture.

Unlike standard classification scripts, AMIAS is engineered as a true **Clinical Decision Support System (CDSS)**. It integrates strictly with healthcare compliance standards, featuring Explainable AI, Automated DICOM Anonymization, and secure Clinical Pathway reporting.

---

## 📸 System Interface

*Below are snapshots of the AMIAS diagnostic dashboard in action:*

### 1. Diagnostic Center & Explainable AI
*(Showcasing the Grad-CAM Heatmap pinpointing radiographic opacities)*
![AMIAS Diagnostic Center](assets/o1.png)

### 2. Clinical Assessment & Automated Reporting
*(Showcasing confidence distribution and PDF generation capabilities)*
![AMIAS Analytics and Reporting](assets/o2.png)

---

## ✨ Enterprise-Grade Features

* **🧠 Neural Inference Engine:** Fine-tuned **MobileNetV2** architecture optimized for medical screening, prioritizing high sensitivity (Recall) to minimize false negatives.
* **🔍 Explainable AI (Grad-CAM):** Eliminates the "Black Box" problem by generating Gradient-weighted Class Activation Mappings, allowing physicians to visually verify the AI's diagnostic focus.
* **🔒 HIPAA-Compliant Data Pipeline:** Automatically scans, strips, and anonymizes Protected Health Information (PHI) from raw **DICOM** metadata before the image reaches the inference engine.
* **📄 Automated Clinical Reporting:** Generates downloadable, timestamped PDF reports featuring the X-ray, the Grad-CAM overlay, and legally compliant "Suggested Clinical Pathways."
* **🔄 Radiologist Data Flywheel:** A built-in Human-in-the-Loop (HITL) feedback system that securely logs physician agreement/disagreement into a database for future model retraining.

---

## 🛠️ Technical Architecture

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Backbone** | `MobileNetV2` | Transfer learning base, frozen weights, customized top layers. |
| **Framework** | `TensorFlow 2.21` & `Keras 3`| Model building, training, and Grad-CAM gradient taping. |
| **Computer Vision** | `OpenCV` & `PIL` | CLAHE preprocessing and spatial heatmap rendering. |
| **Medical Standard** | `PyDicom` | Enterprise handling of `.dcm` files and metadata manipulation. |
| **Frontend UI** | `Streamlit` | High-performance, reactive Python web framework. |
| **Reporting** | `ReportLab` | Dynamic, in-memory PDF generation. |

---

## 🚀 Local Installation & Deployment

To run the AMIAS CDSS on your local machine:

**1. Clone the repository**
```bash
git clone [https://github.com/Jui-Ramteke/AMIAS-Advanced-Medical-Image-Analysis-System---Pulmonary-Module.git](https://github.com/Jui-Ramteke/AMIAS-Advanced-Medical-Image-Analysis-System---Pulmonary-Module.git)
cd AMIAS-Advanced-Medical-Image-Analysis-System---Pulmonary-Module