# ANTIGRAVITY — Radiology X-Ray Research Project

> **Goal**: Publish a conference-quality research paper on AI-assisted X-ray classification and automated radiology report generation.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Objectives](#2-research-objectives)
3. [System Architecture](#3-system-architecture)
4. [Phase 1 — Literature Review & Background Research](#4-phase-1--literature-review--background-research)
5. [Phase 2 — X-Ray Classifier](#5-phase-2--x-ray-classifier)
6. [Phase 3 — LLM-Based Report Generation & Interpretation](#6-phase-3--llm-based-report-generation--interpretation)
7. [Phase 4 — Doctor-Proxy Chatbot](#7-phase-4--doctor-proxy-chatbot)
8. [Phase 5 — Evaluation & Benchmarking](#8-phase-5--evaluation--benchmarking)
9. [Phase 6 — Research Paper & Conference Submission](#9-phase-6--research-paper--conference-submission)
10. [Datasets & Resources](#10-datasets--resources)
11. [Tech Stack](#11-tech-stack)
12. [Running Context & Decision Log](#12-running-context--decision-log)

---

## 1. Project Overview

This project aims to build an end-to-end AI pipeline for chest X-ray analysis that:

1. **Classifies** X-ray images to detect pathologies (e.g., pneumonia, cardiomegaly, pleural effusion, etc.)
2. **Generates** structured radiology reports from classification results using a fine-tuned LLM
3. **Interprets** findings through a conversational chatbot interface that acts as a proxy for a radiologist

The ultimate deliverable is a **conference-ready research paper** with rigorous evaluation, proper citations, and expert validation.

---

## 2. Research Objectives

| # | Objective | Emphasis |
|---|-----------|----------|
| 1 | Build a high-accuracy multi-label X-ray classifier | Baseline + improvement over SOTA |
| 2 | Design an LLM pipeline for report generation from classifier output | **Primary focus** |
| 3 | Develop an interactive chatbot for result interpretation | Accuracy & clinical safety |
| 4 | Benchmark against existing approaches with proper citations | Academic rigor |
| 5 | Present and publish at a conference | Expert evaluation |

> **Key emphasis**: Report generation and result interpretation are the primary research contributions. The classifier is a supporting component.

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      INPUT: Chest X-Ray Image               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              PHASE 1: X-Ray Classifier                      │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐ │
│  │ Preprocessing│→ │ CNN Backbone  │→ │ Multi-Label Head   │ │
│  │ (resize,     │  │ (DenseNet /  │  │ (pathology         │ │
│  │  normalize)  │  │  ResNet /    │  │  predictions +     │ │
│  │              │  │  EfficientNet│  │  confidence scores)│ │
│  └─────────────┘  └──────────────┘  └────────────────────┘ │
└─────────────────────┬───────────────────────────────────────┘
                      │ Structured JSON output
                      │ (findings, locations, severity)
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              PHASE 2: Report Generation (LLM)               │
│  ┌──────────────────┐  ┌──────────────────────────────────┐ │
│  │ Prompt Engineering│→ │ Fine-tuned LLM                   │ │
│  │ (structured       │  │ (generates FINDINGS, IMPRESSION, │ │
│  │  classifier output│  │  RECOMMENDATIONS sections)       │ │
│  │  + clinical ctx)  │  └──────────────────────────────────┘ │
│  └──────────────────┘                                       │
└─────────────────────┬───────────────────────────────────────┘
                      │ Structured radiology report
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              PHASE 3: Doctor-Proxy Chatbot                  │
│  ┌──────────────────────────────────────────────────────────┐│
│  │ Conversational interface for:                            ││
│  │  • Explaining findings in plain language                 ││
│  │  • Answering follow-up questions                         ││
│  │  • Suggesting next steps                                 ││
│  └──────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Phase 1 — Literature Review & Background Research

### 4.1 Research Areas to Cover

- [ ] **X-ray classification models**: CheXNet, CheXpert baseline models, TorchXRayVision
- [ ] **Medical report generation**: R2Gen, R2GenCMN, MedCLIP, BiomedCLIP
- [ ] **Vision-Language models in radiology**: LLaVA-Med, Med-PaLM M, RadFM
- [ ] **Evaluation metrics for radiology reports**: BLEU, ROUGE, CheXbert F1, RadGraph F1, clinical efficacy metrics
- [ ] **Chatbot / QA in medical imaging**: Medical VQA approaches, safety guardrails
- [ ] **Professional radiology reporting standards**: ACR guidelines, structured reporting templates

### 4.2 Key Papers to Review

| Paper | Topic | Status |
|-------|-------|--------|
| CheXNet (Rajpurkar et al., 2017) | DenseNet-121 for chest X-ray classification | ⬜ |
| CheXpert (Irvin et al., 2019) | Large-scale chest X-ray dataset + uncertainty labels | ⬜ |
| R2Gen (Chen et al., 2020) | Memory-driven transformer for report generation | ⬜ |
| R2GenCMN (Chen et al., 2022) | Cross-modal memory networks for report generation | ⬜ |
| LLaVA-Med (Li et al., 2023) | Visual instruction tuning for biomedicine | ⬜ |
| Med-PaLM M (Tu et al., 2024) | Multimodal medical foundation model | ⬜ |
| BiomedCLIP (Zhang et al., 2023) | Domain-specific CLIP for biomedical images | ⬜ |
| RadFM (Wu et al., 2023) | Radiology foundation model | ⬜ |

> **Action**: For each paper, document — approach, dataset, metrics, limitations, and what we can improve.

### 4.3 Professional Practice Research

- [ ] How radiologists write reports in practice (structure, terminology)
- [ ] Standard report sections: **Indication → Technique → Comparison → Findings → Impression**
- [ ] Common pathologies and their radiographic appearances
- [ ] Clinical decision support workflows in hospitals

---

## 5. Phase 2 — X-Ray Classifier

> **Strategy**: Benchmark CNN, Vision Transformer, and hybrid architectures for multi-label chest X-ray classification. The classifier is a supporting component — its structured JSON output feeds directly into the PEFT fine-tuned LLM for report generation.

### 5.1 Core Design

| Component | Decision | Rationale |
|-----------|----------|-----------|
| **Task type** | Multi-label classification | A single X-ray can show multiple pathologies |
| **Input** | 224×224 or 384×384 resized grayscale → 3-channel | Standard for pretrained backbones |
| **Pre-training** | ImageNet → medical domain fine-tuning | Transfer learning is standard in medical imaging |
| **Output** | Per-pathology probability + confidence scores (structured JSON) | Feeds directly into PEFT LLM for report generation |
| **Loss** | Binary Cross-Entropy with label smoothing | Standard for multi-label; handles class imbalance with pos_weight |

### 5.2 Architecture Comparison Plan

We will benchmark architectures across three families:

#### A. CNN-Based (Proven Baselines)

| Model | Params | Why Include | Notes |
|-------|--------|-------------|-------|
| **DenseNet-121** | 8M | CheXNet baseline — direct comparison to literature | Most-cited chest X-ray model |
| **EfficientNet-B4** | 19M | Better accuracy/compute tradeoff than DenseNet | Strong on medical benchmarks |
| **ConvNeXt-Tiny** | 28M | Modernized CNN, competes with ViTs | Pure convolution, no attention |
| **ResNet-50** | 25M | Classic baseline, widely used in medical imaging | For completeness |

#### B. Vision Transformer (ViT) Family

| Model | Params | Why Include | Notes |
|-------|--------|-------------|-------|
| **ViT-B/16** | 86M | Standard Vision Transformer — global attention over image patches | Strong with sufficient data, needs careful tuning |
| **Swin-Transformer-Tiny** | 28M | Shifted window attention — better for localized features | Hierarchical, efficient, good for detection tasks |
| **DeiT-Small** | 22M | Data-efficient ViT — works well with smaller datasets | Knowledge distillation from CNN teacher |
| **BEiT-Base** | 86M | Self-supervised pre-trained ViT (masked image modeling) | May transfer better to medical domain |

#### C. Medical-Domain Pretrained Models

| Model | Params | Why Include | Notes |
|-------|--------|-------------|-------|
| **TorchXRayVision (DenseNet)** | 8M | Pre-trained specifically on chest X-rays (multiple datasets) | Strongest domain-specific baseline |
| **BiomedCLIP (ViT-B/16)** | 86M | CLIP-style model trained on PubMed image-text pairs | Can provide both classification + embedding for RAG |
| **MedCLIP** | 86M | Medical CLIP variant, contrastive learning on CXR-report pairs | Bridges classifier ↔ report generation |
| **RAD-DINO** | 22M | Self-supervised ViT trained on radiology images | Recent, strong transfer for X-ray tasks |

### 5.3 Experimental Design

**Phase A — Baselines (quick)**:
1. DenseNet-121 (CheXNet replication) — establishes literature baseline
2. TorchXRayVision — strongest off-the-shelf domain model

**Phase B — CNN vs ViT Shootout**:
3. EfficientNet-B4 vs Swin-Tiny vs DeiT-Small — best-in-class from each family at ~20-30M params
4. ConvNeXt-Tiny — CNN modernized to compete with ViTs

**Phase C — Large / Pretrained**:
5. ViT-B/16 + BiomedCLIP — do larger ViTs + medical pretraining close the gap?

**Phase D — Ensemble (final model)**:
6. Ensemble top CNN + top ViT via weighted averaging or stacking — expected to be best overall

> **Publishable angle**: "CNN vs Vision Transformer for chest X-ray classification — does global attention help for radiographic pathology detection?" This is a live debate in medical imaging literature.

### 5.4 Training Strategy

```yaml
# Common Training Config
optimizer: AdamW
learning_rate: 1e-4 (backbone), 1e-3 (classification head)
scheduler: cosine annealing with warm restarts
weight_decay: 0.01
epochs: 30 (early stopping patience: 5)
batch_size: 32 (CNN) / 16 (ViT — larger memory)
augmentation:
  - RandomHorizontalFlip (p=0.5)
  - RandomRotation (±10°)
  - ColorJitter (brightness, contrast)
  - RandomAffine (translate ±5%)
  - CutMix / MixUp (for ViTs)
validation: Stratified 5-fold cross-validation
class_imbalance: pos_weight per class (computed from label frequency)
```

### 5.5 Interpretability & Explainability

| Architecture | Visualization Method |
|-------------|---------------------|
| CNNs (DenseNet, EfficientNet, ConvNeXt, ResNet) | **Grad-CAM** — highlights image regions driving predictions |
| ViTs (ViT, Swin, DeiT, BEiT) | **Attention rollout** — visualizes which patches the model attends to |
| All models | **SHAP** — feature attribution for structured output |

> Interpretability is critical for clinical trust and makes the paper much stronger. Include side-by-side Grad-CAM vs attention map comparisons.

### 5.6 Target Pathologies

Based on CheXpert / NIH ChestX-ray14 label sets:

1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Edema
5. Pleural Effusion
6. Pneumonia
7. Pneumothorax
8. No Finding (normal)
9. *(Additional pathologies TBD based on dataset)*

### 5.7 Classifier → LLM Interface

The classifier outputs a structured JSON that feeds into the PEFT fine-tuned report generation model:

```json
{
  "patient_id": "CXR-001",
  "findings": [
    {"pathology": "Cardiomegaly", "probability": 0.89, "severity": "moderate"},
    {"pathology": "Pleural Effusion", "probability": 0.72, "severity": "mild", "laterality": "left"},
    {"pathology": "Atelectasis", "probability": 0.34, "severity": "minimal"}
  ],
  "normal_probability": 0.08,
  "model_used": "EfficientNet-B4",
  "attention_map_path": "gradcam_CXR-001.png"
}
```

### 5.8 Milestones

- [ ] Select and preprocess dataset(s) (CheXpert / MIMIC-CXR)
- [ ] Implement Phase A baselines (DenseNet-121, TorchXRayVision)
- [ ] Implement Phase B CNN vs ViT comparison (EfficientNet-B4, Swin-Tiny, DeiT-Small, ConvNeXt-Tiny)
- [ ] Implement Phase C large/pretrained models (ViT-B/16, BiomedCLIP)
- [ ] Train all models with stratified 5-fold cross-validation
- [ ] Generate per-class AUC-ROC, sensitivity, specificity, F1
- [ ] Grad-CAM (CNN) + attention rollout (ViT) visualizations
- [ ] Build Phase D ensemble (top CNN + top ViT)
- [ ] Export structured JSON predictions for LLM input
- [ ] Compile architecture comparison table for paper

---

## 6. Phase 3 — LLM-Based Report Generation & Interpretation

> ⚠️ **This is the primary research contribution — maximum effort here.**
>
> **Strategy**: Use PEFT (QLoRA) to fine-tune 7B–14B open-weight models on radiology reports from MIMIC-CXR. This balances quality, reproducibility, and compute efficiency — all critical for a strong conference paper.

### 6.1 Experimental Comparison Plan (3-Tier)

The paper will present a structured comparison across three tiers:

| Tier | Approach | Purpose | Model(s) |
|------|----------|---------|----------|
| **Tier 1 — Baseline** | Prompt engineering with API | Upper-bound reference | Gemini 2.5 Pro / GPT-4o |
| **Tier 2 — Primary** | PEFT (QLoRA) fine-tuned 7B | **Main contribution** — efficient, reproducible, deployable | Qwen2.5-7B, BioMistral-7B, Llama 3.1-8B |
| **Tier 3 — Stretch** | PEFT (QLoRA) fine-tuned 14B | Quality ceiling for open models | Qwen2.5-14B |

All tiers will also be tested **with and without RAG augmentation** (retrieving similar past reports), yielding a 6-cell comparison matrix.

### 6.2 Candidate Models (Ranked by Priority)

1. **Qwen2.5-7B-Instruct** — Best performance-per-parameter, strong structured output, excellent instruction following
2. **BioMistral-7B** — Pre-trained on PubMed/medical text, requires less domain adaptation
3. **Llama 3.1-8B-Instruct** — Meta's strongest 8B, proven PEFT track record
4. **Mistral-7B-v0.3** — Reliable fine-tuning baseline, good at structured text generation
5. **Qwen2.5-14B-Instruct** *(stretch)* — Highest quality ceiling, tighter VRAM fit

### 6.3 PEFT Training Configuration

```yaml
# QLoRA Configuration
method: QLoRA
quantization: 4-bit NormalFloat (nf4)
lora_rank: 32              # (r=64 for 14B if VRAM allows)
lora_alpha: 64             # 2x rank
lora_dropout: 0.05
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
trainable_params: ~0.5-1%  # (~50M for 7B, ~100M for 14B)

# Training Hyperparameters
learning_rate: 2e-4
scheduler: cosine with warmup
warmup_ratio: 0.03
batch_size: 4 (gradient accumulation: 4 → effective 16)
epochs: 3-5
max_seq_length: 2048
optimizer: paged_adamw_8bit

# Compute Estimates
7B_model:
  training_vram: ~18-24 GB
  inference_vram: ~6 GB (4-bit)
  training_time: ~4-8 hours (A100 40GB)
14B_model:
  training_vram: ~32-40 GB
  inference_vram: ~10 GB (4-bit)
  training_time: ~10-16 hours (A100 40GB/80GB)
```

### 6.4 RAG Augmentation Pipeline

- **Embedding model**: BiomedCLIP or PubMedBERT for medical text embeddings
- **Vector store**: FAISS or ChromaDB over MIMIC-CXR training reports
- **Retrieval strategy**: Given classifier output → retrieve top-k similar past reports → inject as context
- **Benefit**: Compensates for model size limitations, reduces hallucination, improves clinical vocabulary consistency

### 6.5 Report Structure Target

```
RADIOLOGY REPORT
================

INDICATION:     [Clinical context / reason for exam]
TECHNIQUE:      [Imaging modality and positioning]
COMPARISON:     [Prior studies if available]

FINDINGS:
  - Heart:      [Normal/Abnormal — details]
  - Lungs:      [Normal/Abnormal — details per region]
  - Pleura:     [Normal/Abnormal — details]
  - Mediastinum: [Normal/Abnormal — details]
  - Bones:      [Normal/Abnormal — details]

IMPRESSION:
  1. [Primary finding with clinical significance]
  2. [Secondary findings]
  3. [Recommendations for follow-up]
```

### 6.6 Milestones

- [ ] Collect and analyze real radiology reports for style/structure
- [ ] Set up PEFT training pipeline (Hugging Face `transformers` + `peft` + `bitsandbytes`)
- [ ] Implement Tier 1 — prompt engineering baseline with Gemini API
- [ ] Fine-tune Tier 2 — QLoRA on Qwen2.5-7B with MIMIC-CXR reports
- [ ] Fine-tune Tier 2 — QLoRA on BioMistral-7B (second candidate)
- [ ] Implement RAG pipeline and test with/without on both tiers
- [ ] Fine-tune Tier 3 — QLoRA on Qwen2.5-14B (stretch goal)
- [ ] Evaluate all variants with automated metrics (BLEU, ROUGE-L, CheXbert F1, RadGraph F1)
- [ ] Conduct human evaluation with domain experts
- [ ] Document 6-cell comparison matrix (3 tiers × with/without RAG)

---

## 7. Phase 4 — Doctor-Proxy Chatbot

### 7.1 Capabilities

- Accept an X-ray image and classifier results as context
- Answer patient questions about findings in **plain language**
- Provide clinical context (what the finding means, common causes)
- Suggest recommended follow-up actions
- **Safety guardrails**: Always recommend consulting a real physician

### 7.2 Technical Design

- [ ] Define conversation flow and safety boundaries
- [ ] Build context injection pipeline (classifier output + generated report → chat context)
- [ ] Implement using the best-performing PEFT model from Phase 3 (7B/14B) with constrained conversation scope
- [ ] Add guardrails: uncertainty detection, out-of-scope deflection, safety disclaimers
- [ ] Build simple UI for demonstration

> **Note**: The chatbot will reuse the same PEFT fine-tuned model from report generation, with an additional conversational system prompt. This avoids training a separate model and demonstrates the versatility of the fine-tuned 7B/14B model.

### 7.3 Milestones

- [ ] Design chatbot prompt architecture
- [ ] Implement basic Q&A with X-ray context
- [ ] Add safety guardrails and disclaimer system
- [ ] Test with sample cases
- [ ] Demo interface for conference presentation

---

## 8. Phase 5 — Evaluation & Benchmarking

### 8.1 Classifier Evaluation

| Metric | Description |
|--------|-------------|
| AUC-ROC (per class) | Primary metric for multi-label classification |
| Sensitivity / Specificity | Clinical relevance |
| F1 Score | Balanced precision-recall |
| Comparison vs. published baselines | CheXNet, CheXpert leaderboard |

### 8.2 Report Generation Evaluation

| Metric | Description |
|--------|-------------|
| BLEU-1/2/3/4 | N-gram overlap with reference reports |
| ROUGE-L | Longest common subsequence |
| METEOR | Semantic similarity |
| CheXbert F1 | Clinical accuracy of generated findings |
| RadGraph F1 | Entity and relation extraction accuracy |
| **Human evaluation** | Expert radiologist review (accuracy, completeness, clinical utility) |

### 8.3 Chatbot Evaluation

| Metric | Description |
|--------|-------------|
| Response accuracy | Verified against ground truth reports |
| Safety compliance | % of responses with appropriate disclaimers |
| User satisfaction | Expert and layperson evaluation |

### 8.4 Milestones

- [ ] Define evaluation protocol
- [ ] Run automated evaluations on all components
- [ ] Arrange expert review sessions (teachers / radiologists)
- [ ] Compile comparative results tables
- [ ] Statistical significance testing

---

## 9. Phase 6 — Research Paper & Conference Submission

### 9.1 Paper Structure (Target)

1. **Abstract** — Problem, method, key results
2. **Introduction** — Motivation, research gap, contributions
3. **Related Work** — Comprehensive literature review with citations
4. **Methodology** — Classifier architecture, LLM pipeline, chatbot design
5. **Experimental Setup** — Datasets, preprocessing, training details, hyperparameters
6. **Results & Discussion** — Quantitative + qualitative analysis
7. **Ablation Studies** — What each component contributes
8. **Limitations & Future Work**
9. **Conclusion**
10. **References**

### 9.2 Target Conferences (to research)

- [ ] Identify relevant medical AI / radiology conferences
- [ ] Check submission deadlines and formatting requirements
- [ ] Select 2–3 target venues (primary + backup)

### 9.3 Milestones

- [ ] Complete all experiments and evaluations
- [ ] Draft paper sections iteratively (not all at once)
- [ ] Internal review with mentors / teachers
- [ ] Revise based on feedback
- [ ] Format according to conference template
- [ ] Submit

---

## 10. Datasets & Resources

### 10.1 Candidate Datasets

| Dataset | Size | Labels | Report Text | Status |
|---------|------|--------|-------------|--------|
| NIH ChestX-ray14 | 112,120 images | 14 pathologies | ❌ | ⬜ Evaluate |
| CheXpert | 224,316 images | 14 pathologies | ❌ | ⬜ Evaluate |
| MIMIC-CXR | 377,110 images | 14 pathologies | ✅ (Free text) | ⬜ Evaluate |
| IU X-Ray | 7,470 images | — | ✅ (Structured) | ⬜ Evaluate |
| PadChest | 160,000 images | 174 labels | ✅ (Spanish) | ⬜ Evaluate |

> **Note**: MIMIC-CXR is ideal because it has both images AND paired radiology reports — critical for report generation training.

### 10.2 Compute Resources ✅ CONFIRMED

| Platform | GPU | VRAM | Best For |
|----------|-----|------|----------|
| **Google Colab** | T4 | 16 GB | Lightweight prototyping, quick tests |
| **Lightning AI** | L4 | 24 GB | Classifier training, small PEFT runs |
| **Lightning AI** | L40S | 48 GB | PEFT 7B fine-tuning (primary) |
| **Lightning AI** | A100 | 40/80 GB | PEFT 7B + 14B fine-tuning |
| **Lightning AI** | H100 | 80 GB | PEFT 14B, fastest training, stretch goals |

**Recommended GPU per task:**
- Classifier training (all models): L4 or L40S
- PEFT 7B (QLoRA): L40S or A100 40GB
- PEFT 14B (QLoRA): A100 80GB or H100
- Quick inference / testing: Colab T4
- RAG pipeline setup: Colab T4 or L4

- [x] GPU access confirmed — Lightning AI (H100, A100, L40S, L4) + Google Colab (T4)
- [ ] Estimate training time and cost per phase

---

## 11. Tech Stack

| Component | Technology |
|-----------|-----------|
| **Classifier** | PyTorch, torchvision, TorchXRayVision |
| **PEFT Fine-tuning** | HuggingFace `transformers`, `peft`, `bitsandbytes`, `trl` (SFTTrainer) |
| **Base Models** | Qwen2.5-7B/14B, BioMistral-7B, Llama 3.1-8B (via HuggingFace Hub) |
| **Quantization** | QLoRA (4-bit NormalFloat via `bitsandbytes`) |
| **RAG Pipeline** | FAISS / ChromaDB + PubMedBERT embeddings |
| **Baseline API** | Gemini 2.5 Pro API (Tier 1 comparison) |
| **Report Generation** | Custom pipeline (classifier JSON → PEFT model → structured report) |
| **Chatbot** | Same PEFT model with conversational system prompt |
| **Evaluation** | scikit-learn, nltk (BLEU/ROUGE), CheXbert, RadGraph |
| **Visualization** | Matplotlib, Grad-CAM, Plotly |
| **Documentation** | Markdown (this file), LaTeX (paper) |
| **Version Control** | Git |
| **Compute** | ✅ **Lightning AI** (H100 80GB, A100 40/80GB, L40S 48GB, L4 24GB) — primary; ✅ **Google Colab** (T4 16GB) — prototyping & tests |
| **Model Storage** | HuggingFace Hub (checkpointing, resume training, model sharing) |
| **Notebooks** | Jupyter / Google Colab |

---

## 12. Running Context & Decision Log

> This section is a living document. Update it as we progress through conversations.

### Decisions Made

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-04-22 | Project initialized | Created ANTIGRAVITY.md from ideas.md |
| 2026-04-22 | Adopted PEFT (QLoRA) strategy for 7B/14B models | Better quality than SLMs (<3B), still efficient and publishable. PEFT trains <1% of params, feasible on Colab A100. |
| 2026-04-22 | 3-tier experimental design | API baseline vs PEFT 7B vs PEFT 14B (each ± RAG) → 6-cell comparison matrix for paper |
| 2026-04-22 | Qwen2.5-7B as primary candidate | Best performance-per-parameter in current open model landscape |
| 2026-04-23 | Phase 1 Literature Review completed | 12 papers reviewed (8 original + 4 additional: MedCLIP, TorchXRayVision, CheXbert, RadGraph). 5 research gaps identified. Deliverable: literature_review.md |
| 2026-05-06 | GPU access confirmed | Lightning AI: H100 (80GB), A100 (40/80GB), L40S (48GB), L4 (24GB). Google Colab: T4 (16GB). Compute is NOT a blocker. |
| 2026-05-06 | Conference selection deferred to last | Will be decided after all experiments are done — results should inform the best venue choice. |
| 2026-09-29 | GRPO Clinical Reasoning model trained | Qwen2.5-3B fine-tuned via GRPOTrainer with 4 clinical reward functions (format, reasoning depth, clinical consistency, ROUGE-L) producing <think> diagnostic CoT. |
| 2026-09-29 | Evaluation Suite implemented | Created evaluate_grpo.py calculating BLEU-1/2/4, ROUGE-1/2/L, Clinical F1, Hallucination Rate, and reasoning metrics against MIMIC-CXR test set. |
| 2026-09-29 | End-to-End Pipeline implemented | Created pipeline_cxr_to_report.py integrating multi-label classifier findings with the GRPO LLM to produce structured reports and critical alerts. |

### Ideas & Notes

- Report generation is the **primary novelty** — classifier is a means to an end
- Chatbot adds practical value but should not dilute the paper's focus
- Need to identify a clear **research gap** in existing report generation approaches
- Consider: Can we improve clinical accuracy of generated reports using RAG over medical textbooks?
- **PEFT angle**: "Achieving competitive radiology report generation with parameter-efficient fine-tuning of 7B models" — strong publishable framing
- **Deployment story**: PEFT 7B at 4-bit runs on a ~$200 consumer GPU → practical for hospitals (privacy, cost, latency) — reviewers love this argument
- **Ablation opportunity**: LoRA rank sweep (r=8/16/32/64) + with/without RAG + model size (7B vs 14B) = rich results section
- Reuse the same PEFT model for both report generation AND chatbot to demonstrate versatility

### Open Questions

- [ ] ⏳ **Conference target selection — DEFERRED TO LAST** (will be decided after all experiments and results are complete, so the best venue can be chosen based on findings)
- [ ] Access to MIMIC-CXR dataset? (Requires PhysioNet credentialed access)
- [x] ~~Available GPU compute budget?~~ **RESOLVED** — Lightning AI (H100, A100, L40S, L4) + Colab T4. Full compute stack confirmed.
- [ ] Expert reviewers available for human evaluation?
- [ ] Single paper or split into classifier + report generation?
- [ ] BioMistral-7B vs Qwen2.5-7B — which to prioritize as primary? (Need to benchmark both)
- [ ] LoRA rank selection — r=32 default, but should we include r=64 ablation for 14B?

---

*Last updated: 2026-05-06*
