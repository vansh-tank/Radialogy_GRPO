# Research Paper Structure

> **Working Title**: *Efficient Radiology Report Generation via Parameter-Efficient Fine-Tuning of Open-Weight Language Models with Retrieval Augmentation*
>
> **Target**: Conference paper (8–12 pages, double-column, LaTeX)

---

## Abstract (~250 words)

- **Context**: Automated radiology report generation can reduce radiologist workload and improve diagnostic consistency
- **Problem**: Existing approaches are either (1) proprietary/unreproducible, (2) require massive compute, or (3) lack clinical evaluation rigor
- **Method**: Modular pipeline — multi-label chest X-ray classifier (CNN vs ViT comparison) → structured JSON → PEFT fine-tuned 7B/14B open-weight LLM (QLoRA) with optional RAG augmentation → structured radiology report
- **Key Results**: *(To be filled after Phase 5)*
  - Classifier: Best architecture + AUC-ROC across pathologies
  - Report generation: 6-cell comparison matrix (3 tiers × ±RAG) with CheXbert F1, RadGraph F1
  - Deployment: PEFT 7B at 4-bit inference on consumer GPU
- **Conclusion**: One-line takeaway on efficiency vs quality tradeoff

> **Source**: Tasks 6.1, all evaluation results from Phase 5

---

## 1. Introduction (~1.5 pages)

### 1.1 Motivation
- Chest X-rays are the most common medical imaging modality (~2 billion/year globally)
- Radiology report writing is time-consuming, repetitive, and prone to variability
- AI-assisted report generation could improve consistency, reduce turnaround time, and assist in underserved regions

### 1.2 Problem Statement
- End-to-end models (R2Gen, R2GenCMN) generate generic, clinically inaccurate text
- Foundation models (Med-PaLM M, RadFM) require impractical compute resources
- No systematic study of PEFT fine-tuned open-weight models for radiology reports
- Evaluation in literature is incomplete — most papers use only BLEU/ROUGE

### 1.3 Research Gap (5 gaps from literature review)
1. No systematic CNN vs ViT vs medical-pretrained comparison for CXR
2. PEFT for radiology report generation is underexplored
3. RAG augmentation impact on clinical accuracy lacks evaluation
4. Modular pipeline vs end-to-end not rigorously compared
5. Comprehensive multi-level evaluation is rare

### 1.4 Contributions
1. Systematic architecture comparison across 3 families for CXR classification
2. First rigorous evaluation of QLoRA fine-tuned 7B/14B models for radiology reports
3. Quantified impact of RAG on clinical metrics (CheXbert F1, RadGraph F1)
4. Modular, interpretable pipeline with structured intermediate representations
5. Comprehensive 4-level evaluation (linguistic + CheXbert F1 + RadGraph F1 + human)
6. Practical deployment pathway: hospital-ready on ~$200 consumer GPU

### 1.5 Paper Organization
Brief roadmap of remaining sections

> **Source**: Tasks 6.2, literature_review.md Section 4

---

## 2. Related Work (~2 pages)

### 2.1 Chest X-Ray Classification
- CheXNet (Rajpurkar 2017) — DenseNet-121 baseline
- CheXpert (Irvin 2019) — uncertainty labels, dataset design
- TorchXRayVision (Cohen 2022) — multi-dataset pretrained models
- CNN vs ViT debate in medical imaging

### 2.2 Radiology Report Generation
- **Pre-LLM era**: R2Gen (Chen 2020), R2GenCMN (Chen 2021) — memory-driven Transformers
- **VLM era**: LLaVA-Med (Li 2023), Med-PaLM M (Tu 2023), RadFM (Wu 2023)
- **PEFT approaches**: QLoRA fine-tuning landscape, gap in radiology-specific evaluation

### 2.3 Vision-Language Models in Radiology
- Contrastive: BiomedCLIP (Zhang 2023), MedCLIP (Wang 2022)
- Generative: LLaVA-Med, Med-PaLM M
- Role in RAG pipelines

### 2.4 Evaluation of Generated Reports
- Linguistic: BLEU, ROUGE-L, METEOR — limitations
- Clinical: CheXbert F1 (Smit 2020), RadGraph F1 (Jain 2021), RadCliQ
- Human evaluation protocols
- Why multi-level evaluation matters

> **Source**: Tasks 6.3, literature_review.md Sections 1–2

---

## 3. Methodology (~3 pages)

### 3.1 System Architecture Overview

```
Input: Chest X-Ray Image
        │
        ▼
┌─────────────────────┐
│  Module A: Classifier │ ← Phase 2 (CNN vs ViT comparison)
│  Multi-label CXR     │
│  classification       │
└─────────┬───────────┘
          │ Structured JSON
          │ (pathology, probability, severity, laterality)
          ▼
┌─────────────────────┐
│  Module B: RAG       │ ← Optional retrieval augmentation
│  Retrieve similar    │
│  past reports        │
└─────────┬───────────┘
          │ JSON + retrieved context
          ▼
┌─────────────────────┐
│  Module C: LLM       │ ← Phase 3 (PEFT fine-tuned 7B/14B)
│  Report generation   │
│  (QLoRA fine-tuned)  │
└─────────┬───────────┘
          │ Structured radiology report
          ▼
┌─────────────────────┐
│  Module D: Chatbot   │ ← Phase 4 (same PEFT model, chat prompt)
│  Doctor-proxy Q&A    │
└─────────────────────┘
```

### 3.2 Module A — Chest X-Ray Classifier

#### 3.2.1 Architecture Comparison
- **CNN family**: DenseNet-121, EfficientNet-B4, ConvNeXt-Tiny, ResNet-50
- **ViT family**: ViT-B/16, Swin-Tiny, DeiT-Small, BEiT-Base
- **Medical-pretrained**: TorchXRayVision, BiomedCLIP, MedCLIP, RAD-DINO

#### 3.2.2 Training Strategy
- Multi-label binary cross-entropy with label smoothing
- Stratified 5-fold cross-validation
- AdamW optimizer, cosine annealing, differential learning rates
- Data augmentation pipeline (flip, rotate, color jitter, CutMix for ViTs)

#### 3.2.3 Structured Output
- Per-pathology probability + severity + laterality → JSON format
- Confidence calibration via temperature scaling

#### 3.2.4 Interpretability
- Grad-CAM for CNNs, attention rollout for ViTs
- Side-by-side comparison figures

> **Source**: Tasks 2.1–2.18, ANTIGRAVITY.md Section 5

### 3.3 Module B — RAG Augmentation Pipeline

- **Embedding model**: BiomedCLIP / PubMedBERT
- **Vector store**: FAISS over MIMIC-CXR training reports
- **Retrieval**: Classifier JSON → embed → retrieve top-k similar reports → inject as context
- **Ablation**: With vs without RAG across all tiers

> **Source**: Tasks 3.8, ANTIGRAVITY.md Section 6.4

### 3.4 Module C — PEFT Fine-Tuned Report Generation

#### 3.4.1 Experimental Design (3-Tier)

| Tier | Approach | Model(s) | Purpose |
|------|----------|----------|---------|
| Tier 1 | Prompt engineering (API) | Gemini 2.5 Pro / GPT-4o | Upper-bound reference |
| Tier 2 | QLoRA fine-tuned 7B | Qwen2.5-7B, BioMistral-7B, Llama 3.1-8B | **Main contribution** |
| Tier 3 | QLoRA fine-tuned 14B | Qwen2.5-14B | Quality ceiling |

#### 3.4.2 QLoRA Configuration
- 4-bit NormalFloat quantization
- LoRA rank r=32, α=64, dropout=0.05
- Target modules: q/k/v/o/gate/up/down projections
- Training: 3-5 epochs, lr=2e-4, cosine warmup, effective batch=16

#### 3.4.3 Report Structure Target
- Indication → Technique → Comparison → Findings → Impression
- Findings organized by anatomy (ACR guidelines)

> **Source**: Tasks 3.1–3.10, ANTIGRAVITY.md Section 6

### 3.5 Module D — Doctor-Proxy Chatbot
- Reuses best PEFT model from Module C with conversational system prompt
- Safety guardrails: uncertainty detection, physician referral, scope limits
- Demonstrates model versatility (same weights, different task)

> **Source**: Tasks 4.1–4.6, ANTIGRAVITY.md Section 7

---

## 4. Experimental Setup (~1 page)

### 4.1 Datasets

| Dataset | Images | Labels | Reports | Usage |
|---------|--------|--------|---------|-------|
| CheXpert | 224,316 | 14 pathologies | ❌ | Classifier training |
| MIMIC-CXR | 377,110 | 14 pathologies | ✅ Free text | Classifier + report gen training |
| IU X-Ray | 7,470 | — | ✅ Structured | Report gen prototyping |

### 4.2 Preprocessing
- Image: resize to 224×224 or 384×384, normalize, grayscale → 3-channel
- Reports: section parsing, tokenization, length filtering
- Labels: uncertainty handling strategy (U-Ones/U-Zeros per pathology)

### 4.3 Compute Environment
- Classifier: Google Colab Pro (A100 40GB), ~2-4h per model
- PEFT 7B: A100 40GB, ~4-8h per model
- PEFT 14B: A100 40/80GB, ~10-16h per model

### 4.4 Evaluation Protocol

| Level | Metrics | What It Measures |
|-------|---------|-----------------|
| Linguistic | BLEU-1/2/3/4, ROUGE-L, METEOR | Text overlap with reference |
| Clinical (findings) | CheXbert F1 | Correct pathology labels in generated text |
| Clinical (relations) | RadGraph F1 | Correct entity-relation structure |
| Human | Expert review (accuracy, completeness, utility) | Clinical quality |

> **Source**: Tasks 5.1–5.7, ANTIGRAVITY.md Sections 5, 6, 8

---

## 5. Results & Discussion (~2.5 pages)

### 5.1 Classifier Results

#### 5.1.1 Architecture Comparison Table
- Per-class AUC-ROC, mean AUC, F1, sensitivity, specificity
- Rows: all architectures tested
- Statistical significance testing (paired bootstrap)

#### 5.1.2 CNN vs ViT Analysis
- Where do ViTs outperform CNNs? (global pathologies like cardiomegaly?)
- Where do CNNs win? (localized findings like consolidation?)
- Does medical pretraining close the gap?

#### 5.1.3 Interpretability Comparison
- Grad-CAM (CNN) vs attention rollout (ViT) side-by-side figures
- Do models attend to clinically relevant regions?

#### 5.1.4 Ensemble Performance
- Top CNN + top ViT ensemble vs individual models
- Improvement over best single model

> **Source**: Tasks 2.14–2.17, 5.2

### 5.2 Report Generation Results

#### 5.2.1 Main Results: 6-Cell Comparison Matrix

|  | Without RAG | With RAG |
|---|---|---|
| **Tier 1 — API baseline** | Metrics | Metrics |
| **Tier 2 — PEFT 7B** | Metrics | Metrics |
| **Tier 3 — PEFT 14B** | Metrics | Metrics |

*(Each cell: BLEU-4, ROUGE-L, CheXbert F1, RadGraph F1)*

#### 5.2.2 RAG Impact Analysis
- Does RAG improve clinical metrics even when linguistic metrics are flat?
- Qualitative examples: RAG-augmented vs non-RAG reports

#### 5.2.3 PEFT 7B vs API Baseline
- How close does QLoRA 7B get to Gemini 2.5 Pro / GPT-4o?
- Cost-quality tradeoff analysis

#### 5.2.4 Model Comparison (within Tier 2)
- Qwen2.5-7B vs BioMistral-7B vs Llama 3.1-8B
- Does medical pretraining (BioMistral) outperform general instruction tuning?

#### 5.2.5 Qualitative Analysis
- Example generated reports (best case, typical case, failure case)
- Side-by-side with ground truth

> **Source**: Tasks 3.9–3.13, 5.3, 5.6

### 5.3 Chatbot Results (Brief)
- Response accuracy vs ground truth reports
- Safety compliance rate (% with appropriate disclaimers)
- Example conversation snippets

> **Source**: Tasks 4.6, 5.4

---

## 6. Ablation Studies (~1 page)

### 6.1 LoRA Rank Sweep
- r = 8, 16, 32, 64 on best-performing 7B model
- Quality vs compute tradeoff

### 6.2 RAG Configuration
- Top-k retrieval (k = 1, 3, 5, 10) impact on report quality
- Embedding model comparison (BiomedCLIP vs PubMedBERT)

### 6.3 Classifier → LLM Interface
- Full JSON vs minimal JSON (probability only) vs free-text findings
- How much structured information does the LLM actually use?

### 6.4 Ensemble vs Single Classifier
- Does the ensemble classifier improve downstream report quality?
- Or is a single strong classifier sufficient?

> **Source**: Tasks 5.6, 6.7

---

## 7. Limitations & Future Work (~0.5 pages)

### 7.1 Limitations
- **Dataset bias**: MIMIC-CXR is US-centric (Beth Israel Deaconess Medical Center)
- **Modality scope**: Only chest X-rays — untested on CT, MRI, ultrasound
- **Label noise**: CheXpert/MIMIC labels derived from NLP extraction, not ground-truth annotations
- **Hallucination risk**: Generated reports may contain fabricated findings despite RAG
- **Single-view**: Frontal views only — no lateral radiograph integration
- **Language**: English-only reports and evaluation
- **Human evaluation scale**: Limited by expert availability

### 7.2 Future Work
- Extend to multi-view (frontal + lateral) input
- Multi-modal reports (CT, MRI) with RadFM-style 3D support
- Integrate patient clinical history (EHR) into report context
- Deploy as real-time clinical decision support tool
- Federated learning for multi-institutional training without data sharing
- Longitudinal evaluation: compare with prior studies

> **Source**: Tasks 6.8

---

## 8. Conclusion (~0.5 pages)

- Restate the problem and motivation
- Summarize the three main contributions
- Highlight the key quantitative finding (e.g., "PEFT 7B achieves X% of API baseline quality at Y% of the cost")
- Emphasize practical impact: deployable, private, affordable radiology AI
- Closing sentence on broader implications for medical AI democratization

> **Source**: Tasks 6.1 (mirrors abstract)

---

## 9. References

- 12 core references from literature_review.md (BibTeX ready)
- Additional references added during writing (estimated 30-50 total)
- Format: per conference template (IEEE, ACM, or venue-specific)

> **Source**: literature_review.md Section 5

---

## Appendix (if allowed by conference)

### A. Full Architecture Comparison Table
- Extended version with all hyperparameters

### B. Additional Generated Report Examples
- 5-10 examples across different pathology combinations

### C. Chatbot Conversation Transcripts
- Full multi-turn dialogue examples

### D. Prompt Templates
- Tier 1 API prompts
- PEFT training prompt format
- Chatbot system prompt

---

## Figure & Table Plan

### Figures
1. **System architecture diagram** (pipeline overview) — Section 3.1
2. **Grad-CAM vs attention rollout comparison** (4-6 example X-rays) — Section 5.1.3
3. **ROC curves** per pathology for top 3 classifiers — Section 5.1.1
4. **RAG impact bar chart** (CheXbert F1 with/without RAG per tier) — Section 5.2.2
5. **LoRA rank sweep plot** (quality vs trainable params) — Section 6.1
6. **Generated report examples** (side-by-side with ground truth) — Section 5.2.5
7. **Chatbot conversation screenshot** — Section 5.3

### Tables
1. **Architecture comparison** (all classifiers, all metrics) — Section 5.1.1
2. **6-cell comparison matrix** (3 tiers × ±RAG, 4 metrics each) — Section 5.2.1
3. **PEFT model comparison** (Qwen vs BioMistral vs Llama within Tier 2) — Section 5.2.4
4. **Ablation results** (LoRA rank, RAG-k, JSON format) — Section 6
5. **Dataset statistics** — Section 4.1
6. **Compute requirements** — Section 4.3

---

*This structure maps directly to tasks 6.1–6.12 in the project tracker. Each section notes its source tasks for traceability.*

*Last updated: 2026-04-23*
