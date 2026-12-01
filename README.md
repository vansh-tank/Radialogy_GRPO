# 🫁 Rad-GRPO: Chest X-Ray Clinical Reasoning & Report Generation

A research repository and clinical AI workstation investigating **Group Relative Policy Optimization (GRPO)** for automated chest radiograph interpretation, clinical `<think>` diagnostic reasoning trajectories, and ACR-standard structured reporting.

This project implements and compares two primary methodologies:
1. **Method 1 (Two-Stage Modular Architecture)**: `Image` ──► `CNN (DenseNet-121 / CheXpert)` ──► `Findings Profile` ──► `GRPO-Aligned LLM Reasoner (Qwen2.5-3B)`.
2. **Method 2 (End-to-End Multimodal VLM)**: `Image Pixels + Indication` ──► `Native Multimodal VLM (Qwen2.5-VL-3B)` with Multimodal GRPO.

---

## 📁 Repository Directory Structure

```
Radiolagy/
├── app.py                         # Interactive Streamlit Clinical Workstation UI
├── two_stage_pipeline.py          # Core inference engine (CNN + GradCAM + GRPO Reasoner)
├── pipeline_cxr_to_report.py      # Standalone CLI Chest X-Ray to Report pipeline
├── evaluate_grpo.py               # Quantitative clinical & lexical evaluation benchmark suite
├── sample_cases_generator.py      # Anatomical synthetic radiograph generator
├── chexpert_classifier.py         # TorchXRayVision DenseNet-121 classifier module
├── ideas.md                       # Project progress log, research milestones & plans
│
├── notebooks/                     # Colab RL Training Notebooks
│   ├── MIMIC_CXR_GRPO_Training_Colab.ipynb            # Part 1: Text-conditioned GRPO Reasoner
│   └── Multimodal_VLM_CXR_GRPO_Training_Colab.ipynb   # Part 2: End-to-End Multimodal VLM GRPO
│
├── research_docs/                 # Conference Paper & Scientific Survey Materials
│   ├── vlm_cxr_grpo_research_review_and_gaps.md       # Comprehensive 6-gap literature review
│   ├── literature_review.md                           # Foundational radiology ML literature
│   ├── paper_structure.md                             # Manuscript outline & target conference plan
│   ├── GPU_Setup_Guide.md                             # Cloud / local CUDA configuration guide
│   ├── project_tracker.csv                            # Milestone task tracker
│   └── ANTIGRAVITY.md                                 # Technical design documentation
│
├── qwen_radiology_grpo/           # Part 1 Trained GRPO LoRA Adapter Checkpoint (Checkpoint-150)
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   └── tokenizer files
│
├── evaluation_results/            # Part 1 Benchmark Outputs & LaTeX Tables
│   ├── qwen2.5_3b_grpo_paper_summary.md
│   ├── qwen2.5_3b_grpo_records.csv
│   └── qwen2.5_3b_grpo_evaluation_full.json
│
├── sample_data/                   # Curated diagnostic chest radiographs (PNG)
│   ├── case_1_normal.png
│   ├── case_2_cardiomegaly_edema.png
│   ├── case_3_lobar_pneumonia.png
│   └── case_4_pneumothorax.png
│
├── data/                          # Dataset Storage
│   └── mimic/                     # MIMIC-CXR record lists and text reports zip archive
│
└── legacy/                        # Coursework archives & legacy reference files
    ├── Mini_Project/              # Previous semester coursework
    ├── radiology/                 # Legacy repository copy
    ├── CVIP_Mini_Project.zip      # Coursework archive
    └── ML_paper_files.zip         # Raw downloaded dataset zip archive
```

---

## 🚀 Quickstart & Usage

### 1. Launch the Interactive Clinical Workstation
Start the full web application featuring image drag-and-drop, Grad-CAM attention heatmaps, probability gauges, `<think>` clinical chain-of-thought, and physician Q&A chat:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run CLI Pipeline on an Image
Process any Chest X-ray image and generate a structured report:
```bash
python pipeline_cxr_to_report.py --image sample_data/case_2_cardiomegaly_edema.png --indication "Acute dyspnea and leg swelling"
```

### 3. Run Quantitative Evaluation & Benchmarking
Evaluate the GRPO model on test cases to compute Clinical F1, Precision, Recall, Hallucination Rate, and ROUGE-L:
```bash
# Evaluate GRPO model:
python evaluate_grpo.py --model_path ./qwen_radiology_grpo --num_samples 50

# Run baseline ablation comparison (Base Qwen vs GRPO LoRA):
python evaluate_grpo.py --compare_base --num_samples 50
```

### 4. Train with Reinforcement Learning (Google Colab)
- **Part 1 (Two-Stage GRPO Reasoner)**: Open [`notebooks/MIMIC_CXR_GRPO_Training_Colab.ipynb`](notebooks/MIMIC_CXR_GRPO_Training_Colab.ipynb) on Colab.
- **Part 2 (End-to-End Multimodal VLM GRPO)**: Open [`notebooks/Multimodal_VLM_CXR_GRPO_Training_Colab.ipynb`](notebooks/Multimodal_VLM_CXR_GRPO_Training_Colab.ipynb) on Colab.

