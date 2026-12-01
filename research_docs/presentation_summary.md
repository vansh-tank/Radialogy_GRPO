# Project Summary: AI Radiology Assistant (Rad-GRPO)

**Goal:** Build an accurate, explainable AI system that reads Chest X-rays, thinks like a radiologist, writes structured medical reports, and compares two training methods for a conference research paper.

---

## 1. Research & Literature Survey (Done)
- Reviewed key medical AI and Vision-Language papers (CheXzero, BioViL, MedCLIP, LLaVA-Med, Med-PaLM M, RadFM, CheXagent, MAIRA-2, DeepSeek-R1/GRPO).
- Identified **6 major research gaps** (such as model hallucinations, skipping systematic anatomical checks, and lack of step-by-step clinical reasoning).
- Designed the conference paper outline and bibliography.

---

## 2. Method 1: Two-Stage Pipeline (Complete & Tested)
Instead of guessing a report directly from pixels, Method 1 splits the job into two clear steps:

1. **Stage 1 — Vision Classifier (`DenseNet-121`):**
   - Scans the X-ray image and predicts probabilities for **14 chest conditions** (e.g., Cardiomegaly, Edema, Pneumonia, Pneumothorax).
   - Creates a **Grad-CAM heatmap** showing *where* in the lungs or heart the AI is looking.
2. **Stage 2 — Reasoning LLM (`Qwen2.5-3B` trained with GRPO):**
   - Reads the patient's symptoms + Stage 1 findings.
   - Writes step-by-step medical reasoning inside `<think>...</think>` tags, then generates a formal **FINDINGS** and **IMPRESSION** report.
   - Trained using **GRPO (Group Relative Policy Optimization)** on MIMIC-CXR reports so it gets rewarded for accurate diagnoses and penalized for making things up.

### What We Built for Method 1:
- **Colab Training Notebook & Saved Weights:** Trained model adapter saved locally (`qwen_radiology_grpo/`).
- **Interactive Doctor App (`app.py`):** Web dashboard where you can upload an X-ray, view Grad-CAM heatmaps, see urgent alerts, read the AI's `<think>` reasoning, and ask follow-up questions in a chat.
- **Test Case Generator (`sample_cases_generator.py`):** Generates sample X-rays (Normal, Heart Failure/Edema, Pneumonia, Pneumothorax) for quick demos.

### Method 1 Evaluation Results (So Far):
- **Reasoning Format Adherence (`<think>` tags):** **100.0%** (average 81.6 words of reasoning)
- **Disease Detection Recall:** **93.3%** (rarely misses real conditions)
- **Clinical F1 Score:** **0.638** (Precision: **58.3%**)
- **Hallucination Rate:** **15.8%**

---

## 3. Method 2: End-to-End Multimodal VLM (Ready to Run)
- **Why Method 2?** Method 1 depends on a separate CNN classifier, which can miss subtle visual details outside its 14 fixed labels. Method 2 removes that bottleneck.
- **How It Works:** Feeds the **raw X-ray image + patient history directly** into a single Vision-Language Model (`Qwen2-VL-2B-Instruct` with 4-bit QLoRA).
- **Training Setup:** Built a self-contained Google Colab notebook (`notebooks/Multimodal_VLM_CXR_GRPO_Training_Colab.ipynb`) using Multimodal GRPO ($G=4$ candidate answers per image) with rewards for:
  - Proper `<think>` reasoning and report structure
  - Correct disease detection & heavy hallucination penalties
  - Urgent emergency alerts (e.g., Pneumothorax, Edema)
  - Alignment with reference reports (ROUGE-L)
- Configured to run cleanly on a free Colab T4 GPU with **no Google Drive setup required**.

---

## 4. Project Organization (Done)
Cleaned up the workspace into a clear structure:
- Root folder: Runnable scripts (`app.py`, `two_stage_pipeline.py`, `evaluate_grpo.py`, etc.) and `README.md`.
- `notebooks/`: Colab training notebooks for Method 1 and Method 2.
- `research_docs/`: Literature reviews, paper outline, and gap analysis.
- `evaluation_results/` & `qwen_radiology_grpo/`: Saved model weights and benchmark tables.

---

## 5. Remaining Steps for the Paper
1. **Run Method 1 Ablation:** Compare the untuned base LLM vs. our GRPO-trained LLM (`python evaluate_grpo.py --compare_base --num_samples 50`).
2. **Train & Evaluate Method 2:** Run the Part 2 Colab notebook and measure the same clinical metrics.
3. **Final Comparison Table:** Compare Method 1 vs. Method 2 on Clinical F1, Hallucination Rate, Reasoning Quality, and Speed for the final conference paper.
