# Phase 1 — Literature Review & Background Research

> **Project**: AI-Assisted Chest X-Ray Classification and Automated Radiology Report Generation
> **Last Updated**: 2026-04-23

---

## 1. Key Paper Reviews

### 1.1 CheXNet — Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning

**Citation**: Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., ... & Ng, A. Y. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*. arXiv:1711.05225.

**Problem**: Pneumonia is a leading cause of death worldwide, and its diagnosis from chest X-rays is challenging even for expert radiologists due to overlapping appearances with other conditions. The authors aimed to develop an automated system capable of detecting pneumonia at or above radiologist-level performance, and to extend this to multi-label detection of 14 thoracic pathologies.

**Approach**: CheXNet employs a 121-layer Dense Convolutional Neural Network (DenseNet-121) architecture. DenseNet's key innovation is dense connectivity — each layer receives feature maps from all preceding layers as input, enabling efficient feature reuse and improved gradient flow during training. The model was initialized with ImageNet pre-trained weights, and the final fully connected layer was replaced with a single output neuron followed by sigmoid activation for binary classification (later extended to 14 outputs for multi-label classification). The network was trained end-to-end using the Adam optimizer with a learning rate that decayed by a factor of 10 each time the validation loss plateaued. Data augmentation included random horizontal flipping.

**Dataset**: ChestX-ray14 (NIH) — 112,120 frontal-view chest X-ray images labeled with 14 pathologies using NLP-based label extraction from radiology reports. The test set consisted of 420 images independently annotated by four board-certified radiologists.

**Metrics & Results**: For pneumonia detection, CheXNet achieved an F1 score of 0.435, compared to the average radiologist F1 of 0.387 — a statistically significant improvement. For multi-label classification across all 14 pathologies, CheXNet achieved state-of-the-art per-class AUC-ROC scores at the time of publication. The model also demonstrated interpretability through Class Activation Mapping (CAM), highlighting image regions driving predictions.

**Limitations**: (1) NLP-extracted labels from reports are inherently noisy and may contain errors. (2) The test set of 420 images is relatively small for robust statistical claims. (3) Subsequent studies have questioned the statistical methodology used to claim radiologist-level performance. (4) The model processes only frontal views, missing lateral information that radiologists use. (5) No structured output — only probabilities, no severity or localization beyond heatmaps.

**Relevance to Our Project**: CheXNet establishes the baseline architecture (DenseNet-121) for our classifier comparison. Replicating CheXNet provides a direct link to the most-cited work in chest X-ray AI, giving our paper strong comparative grounding.

**What We Can Improve**: Our pipeline goes beyond classification to structured JSON output (pathology + probability + severity + laterality) and feeds this into an LLM for report generation — something CheXNet never addressed. We also compare DenseNet against Vision Transformers, a comparison not available in 2017.

---

### 1.2 CheXpert — A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison

**Citation**: Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., ... & Ng, A. Y. (2019). *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison*. Proceedings of the AAAI Conference on Artificial Intelligence, 33(01), 590-597.

**Problem**: Existing chest X-ray datasets relied on binary (positive/negative) labels extracted via NLP, ignoring the inherent ambiguity in radiology reports. Phrases like "there may be" or "cannot exclude" indicate diagnostic uncertainty that binary labels cannot capture. CheXpert introduced explicit uncertainty labels to better represent clinical reality.

**Approach**: The authors developed an automated rule-based labeler that processes radiology report text through three stages: (1) mention extraction using a custom lexicon, (2) mention classification as positive, negative, or uncertain, and (3) mention aggregation to produce final labels. This produces a ternary label set: positive (1), negative (0), and uncertain (u). Five strategies for handling uncertainty during training were evaluated: U-Ignore (treat as missing), U-Zeros (map u→0), U-Ones (map u→1), U-SelfTrained (use model predictions to relabel), and U-MultiClass (treat u as a third class).

**Dataset**: 224,316 chest radiographs from 65,240 patients at Stanford Hospital, labeled for 14 observations. The validation set contains 200 studies labeled by consensus of three radiologists. Notably, 48% of Atelectasis labels and 35% of Pleural Effusion labels are uncertain, demonstrating the prevalence of ambiguity.

**Metrics & Results**: Performance varied significantly by pathology and uncertainty strategy. Key validation AUCs: Atelectasis — U-Ones best (0.858) vs U-Zeros (0.811); Cardiomegaly — U-MultiClass best (0.854); Consolidation — U-Zeros best (0.932) vs U-Ones worst (0.899); Edema — U-Ones best (0.941); Pleural Effusion — U-MultiClass best (0.936). No single strategy dominated.

**Limitations**: (1) Labels are still NLP-extracted, inheriting labeler errors. (2) Only frontal radiographs used for validation. (3) Limited to Stanford data — potential institutional bias. (4) The uncertainty strategies are heuristic; more principled approaches (e.g., evidential deep learning) could better model uncertainty.

**Relevance to Our Project**: CheXpert is one of our two candidate training datasets. Understanding its uncertainty label strategies is critical for our classifier training — we must decide how to handle u-labels. The dataset's 14-pathology label set defines our classification targets.

**What We Can Improve**: We can experiment with more sophisticated uncertainty handling (label smoothing, evidential deep learning) beyond the five strategies tested. Our structured output includes confidence scores that naturally represent uncertainty, feeding richer information to the LLM.

---

### 1.3 R2Gen — Generating Radiology Reports via Memory-driven Transformer

**Citation**: Chen, Z., Song, Y., Chang, T. H., & Wan, X. (2020). *Generating Radiology Reports via Memory-driven Transformer*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1439-1449.

**Problem**: Automated radiology report generation must produce long, clinically coherent text — a fundamentally different challenge from image captioning. Standard encoder-decoder models generate generic or repetitive text because they fail to maintain long-range coherence across multi-sentence reports. The challenge is amplified by the dominance of normal findings, causing models to default to "no abnormality" templates.

**Approach**: R2Gen introduces two key innovations on top of a standard visual-encoder + Transformer-decoder pipeline: (1) **Relational Memory (RM)** — a fixed-size external memory that stores and updates information across generation steps, allowing the model to "remember" what has already been described and maintain coherence. The memory uses multi-head attention to read and write, with a gating mechanism controlling updates. (2) **Memory-driven Conditional Layer Normalization (MCLN)** — instead of standard layer normalization in the Transformer decoder, MCLN conditions the normalization parameters on the memory state, dynamically adjusting the decoder's behavior based on accumulated generation context. The visual encoder extracts patch features using a CNN backbone, and cross-attention aligns image regions with text generation.

**Dataset**: Evaluated on IU X-Ray (7,470 images, 3,955 reports) and MIMIC-CXR (377,110 images, 227,835 reports). R2Gen was one of the first models to report comprehensive generation results on MIMIC-CXR at this scale.

**Metrics & Results**: On IU X-Ray — BLEU-4: 0.165, METEOR: 0.187, ROUGE-L: 0.371. On MIMIC-CXR — BLEU-4: 0.103, METEOR: 0.142, ROUGE-L: 0.277. These outperformed contemporary baselines (Show-Tell, Att2in, AdaAtt, TopDown, Transformer) on both datasets. The relational memory significantly improved generation of longer, more detailed reports compared to vanilla Transformers.

**Limitations**: (1) Generated reports still tend toward safe, generic descriptions. (2) NLG metrics (BLEU, ROUGE) correlate poorly with clinical accuracy. (3) No explicit clinical evaluation (CheXbert F1, RadGraph F1) was used. (4) The CNN visual encoder limits the model to local features without global context. (5) The approach is end-to-end — no intermediate structured representation, making it a black box.

**Relevance to Our Project**: R2Gen is the foundational baseline for report generation. Its limitations directly motivate our approach: we separate classification (structured JSON) from generation (PEFT LLM), providing interpretable intermediate representations. We also evaluate with clinical metrics (CheXbert F1, RadGraph F1) that R2Gen lacked.

**What We Can Improve**: Our pipeline addresses R2Gen's core weakness — the lack of structured intermediate representations. By feeding classifier JSON into a PEFT fine-tuned LLM, we get: (1) interpretable intermediate output, (2) modular debugging, (3) the LLM's superior language generation, and (4) RAG augmentation for clinical vocabulary consistency.

---

### 1.4 R2GenCMN — Cross-modal Memory Networks for Radiology Report Generation

**Citation**: Chen, Z., Shen, Y., Song, Y., & Wan, X. (2021). *Cross-modal Memory Networks for Radiology Report Generation*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL-IJCNLP), 5904-5914.

**Problem**: R2Gen's relational memory operates within the text decoder, but the gap between visual features and textual descriptions remains a bottleneck. Cross-modal alignment — mapping image regions to their corresponding textual descriptions — is critical for clinically accurate report generation but is inadequately handled by standard attention mechanisms alone.

**Approach**: R2GenCMN introduces a **shared cross-modal memory network** that serves as an explicit bridge between the visual encoder and text decoder. The memory records alignment patterns between image features and text tokens learned during training, acting as a cross-modal "dictionary." During generation, the model queries this shared memory to retrieve relevant visual-textual mappings, improving the consistency between what the model "sees" in the image and what it "writes" in the report. The architecture builds on R2Gen's Transformer backbone but replaces the unimodal relational memory with this cross-modal variant.

**Dataset**: IU X-Ray and MIMIC-CXR (same splits as R2Gen for direct comparison).

**Metrics & Results**: R2GenCMN improved over R2Gen across most metrics. On IU X-Ray — BLEU-4 improved from 0.165 to 0.175, ROUGE-L from 0.371 to 0.375. On MIMIC-CXR — BLEU-4 improved from 0.103 to 0.106, ROUGE-L from 0.277 to 0.278. While improvements appear modest in NLG metrics, the cross-modal memory showed particular gains in generating accurate descriptions of abnormal findings.

**Limitations**: (1) Improvements over R2Gen are incremental, suggesting diminishing returns from memory-based approaches. (2) Still uses NLG metrics without clinical evaluation. (3) The shared memory size is a hyperparameter that requires careful tuning. (4) Remains an end-to-end system without structured intermediate representations.

**Relevance to Our Project**: R2GenCMN represents the state-of-the-art in memory-based report generation prior to the VLM era. Its incremental improvements over R2Gen suggest that architectural innovations within the same paradigm have limited upside — motivating the paradigm shift to LLM-based generation that our project pursues.

**What We Can Improve**: The cross-modal alignment problem that R2GenCMN addresses with learned memory matrices is naturally handled by LLMs' in-context learning. Our structured JSON input provides explicit cross-modal alignment (image → classifier → structured findings → text), making learned memory matrices unnecessary.

---

### 1.5 LLaVA-Med — Training a Large Language-and-Vision Assistant for Biomedicine in One Day

**Citation**: Li, C., Wong, C., Zhang, S., Usuyama, N., Liu, H., Yang, J., ... & Poon, H. (2023). *LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day*. NeurIPS 2023.

**Problem**: General-purpose vision-language models (VLMs) perform poorly on biomedical tasks due to the domain gap between natural images and medical imagery. Training biomedical VLMs from scratch requires enormous compute and data. The authors sought a cost-efficient method to adapt existing VLMs to the biomedical domain while enabling open-ended, multi-turn conversational capabilities about medical images.

**Approach**: LLaVA-Med uses a two-stage **curriculum learning** strategy to adapt the general-domain LLaVA model: (1) **Biomedical Concept Alignment** — the model is trained on 600K figure-caption pairs extracted from PubMed Central (PMC) to align its visual encoder with biomedical vocabulary and concepts. Only the projection layer between the vision encoder and LLM is trained, keeping both frozen. (2) **Instruction Tuning** — the model is fine-tuned on 60K synthetic instruction-following conversations generated by GPT-4 from PMC figure-caption pairs. These conversations include multi-turn Q&A about biomedical images, teaching the model to engage in clinical dialogue. The "self-instruct" methodology using GPT-4 was key to scaling instruction data creation without expensive manual annotation.

**Dataset**: Training: ~600K PMC figure-caption pairs for alignment + 60K GPT-4 generated instruction-following samples. Evaluation: PathVQA, VQA-RAD, SLAKE biomedical VQA benchmarks.

**Metrics & Results**: LLaVA-Med surpassed previous supervised SoTA on multiple biomedical VQA benchmarks, including PathVQA and VQA-RAD, despite using only self-supervised and synthetically generated training data. The entire training process completed in under 15 hours on 8 A100 GPUs — demonstrating remarkable efficiency.

**Limitations**: (1) Relies on GPT-4 for training data generation — potential for inherited biases and hallucinations. (2) PMC figures include diverse medical imagery (pathology slides, CT, MRI), so specialization to any single modality (e.g., chest X-rays) is diluted. (3) VQA benchmarks may not reflect clinical utility. (4) The model processes single images — no multi-view or prior comparison capability. (5) No structured output format for clinical integration.

**Relevance to Our Project**: LLaVA-Med demonstrates that efficient domain adaptation of large VLMs is feasible and effective. Its curriculum learning strategy (alignment → instruction tuning) parallels our PEFT approach, but we use QLoRA fine-tuning on domain-specific radiology reports rather than synthetic GPT-4 data. LLaVA-Med's success validates the VLM approach for medical AI.

**What We Can Improve**: (1) We use real radiology reports (MIMIC-CXR) instead of synthetic GPT-4 data, improving clinical authenticity. (2) Our structured classifier → LLM pipeline provides interpretable intermediate outputs that LLaVA-Med lacks. (3) We evaluate with clinical metrics (CheXbert F1, RadGraph F1) rather than VQA accuracy. (4) Our PEFT approach trains <1% of parameters, even more efficient than LLaVA-Med's full fine-tuning of the projection layer.

---

### 1.6 Med-PaLM M — Towards Generalist Biomedical AI

**Citation**: Tu, T., Azizi, S., Driess, D., Schaekermann, M., Amin, M., Chang, P. C., ... & Natarajan, V. (2023). *Towards Generalist Biomedical AI*. arXiv:2307.14334. Published in NEJM AI, 2024.

**Problem**: Most medical AI models are narrow specialists — trained for a single task on a single modality. Clinical medicine requires reasoning across multiple data types (images, text, genomics) and tasks (diagnosis, report generation, QA). The authors aimed to build a single "generalist" model that handles diverse biomedical tasks without task-specific architectures.

**Approach**: Med-PaLM M is built by fine-tuning **PaLM-E** (an embodied multimodal language model) on **MultiMedBench**, a curated benchmark of 14 biomedical tasks spanning: medical question answering (MedQA, MedMCQA, PubMedQA), visual question answering (VQA-RAD, SLAKE, PathVQA), radiology report generation (MIMIC-CXR), report summarization, genomic variant calling, and dermatology classification. The model accepts interleaved text and image inputs and generates text outputs for all tasks. The key architectural innovation is the use of PaLM-E's ability to process heterogeneous multimodal inputs through a unified token space.

**Dataset**: MultiMedBench combines multiple public datasets across 14 tasks. For radiology report generation specifically, MIMIC-CXR was used. The benchmark was designed to test both specialist performance and cross-task generalization.

**Metrics & Results**: Med-PaLM M matched or exceeded state-of-the-art specialist models on 10 of 14 MultiMedBench tasks, including radiology report generation. The model demonstrated emergent capabilities in zero-shot medical reasoning and generalization to novel medical concepts not seen during training. On MIMIC-CXR report generation, it achieved competitive BLEU and ROUGE scores while demonstrating superior clinical accuracy on human evaluation.

**Limitations**: (1) Based on PaLM-E — a proprietary Google model not available for reproduction. (2) Enormous compute requirements make it inaccessible for most researchers. (3) Generalist performance comes at the cost of some specialization — task-specific models may still outperform on narrow benchmarks. (4) Limited analysis of failure modes and safety concerns. (5) Human evaluation was limited in scale.

**Relevance to Our Project**: Med-PaLM M represents the "upper bound" of what's achievable with massive compute and proprietary models. It validates that LLMs can generate clinically accurate radiology reports but raises the question: can smaller, efficient models achieve comparable results? Our project directly answers this by comparing API-based models (Tier 1) against PEFT fine-tuned 7B/14B models (Tiers 2-3).

**What We Can Improve**: (1) **Accessibility** — our PEFT 7B models run on consumer GPUs (~$200), vs Med-PaLM M's massive infrastructure. (2) **Reproducibility** — we use open-weight models (Qwen, Llama, BioMistral). (3) **Specialization** — by focusing on chest X-ray reports specifically, we can achieve higher domain performance than a generalist. (4) **Privacy** — local inference avoids sending patient data to cloud APIs, a critical concern for hospitals.

---

### 1.7 BiomedCLIP — Large-Scale Domain-Specific Pretraining for Biomedical Vision-Language Processing

**Citation**: Zhang, S., Xu, Y., Usuyama, N., Bagber, J., Jansen, R., Harber, T., ... & Poon, H. (2023). *Large-Scale Domain-Specific Pretraining for Biomedical Vision-Language Processing*. arXiv:2303.00915.

**Problem**: General-domain CLIP models are suboptimal for biomedical tasks because natural image distributions differ fundamentally from medical imagery. Existing biomedical CLIP variants (PubMedCLIP) were trained on small, modality-skewed datasets (e.g., predominantly chest X-rays), limiting their generalization across biomedical imaging types.

**Approach**: BiomedCLIP adapts the CLIP contrastive learning framework with domain-specific pretraining on **PMC-15M** — 15 million biomedical image-caption pairs extracted from 4.4 million PubMed Central articles. The architecture uses ViT-B/16 as the image encoder and PubMedBERT as the text encoder, connected through contrastive learning objectives that align visual and textual representations in a shared embedding space. The massive, diverse training dataset spans radiology, pathology, dermatology, ophthalmology, and other biomedical imaging modalities.

**Dataset**: PMC-15M (15M image-caption pairs from PubMed Central). Evaluated on cross-modal retrieval, zero-shot classification, and VQA benchmarks.

**Metrics & Results**: BiomedCLIP established new SoTA on cross-modal retrieval, zero-shot image classification, and medical VQA tasks. It outperformed both general CLIP and prior biomedical variants (PubMedCLIP, BioViL) across all benchmarks — including radiology-specific tasks, despite not being radiology-specialized.

**Limitations**: (1) ViT-B/16 backbone is 86M parameters — large for resource-constrained settings. (2) Contrastive pretraining doesn't directly produce clinical reports. (3) Zero-shot performance may be insufficient for safety-critical applications. (4) Embeddings need downstream fine-tuning for specific classification tasks.

**Relevance to Our Project**: BiomedCLIP serves dual roles: (1) as a classifier backbone in our Phase 2 comparison, and (2) as an embedding model for our RAG pipeline (retrieving similar past reports). Its biomedical-specialized embeddings should produce more clinically relevant retrievals than general-purpose encoders.

**What We Can Improve**: We use BiomedCLIP as a component, not an end-to-end solution. Its embeddings feed into our RAG pipeline, and its ViT backbone competes in our classifier comparison — but the actual report generation is handled by our PEFT fine-tuned LLM, which can produce structured clinical text that CLIP cannot.

---

### 1.8 RadFM — Towards Generalist Foundation Model for Radiology

**Citation**: Wu, C., Zhang, X., Zhang, Y., Wang, Y., & Xie, W. (2023). *Towards Generalist Foundation Model for Radiology by Leveraging Web-scale 2D&3D Medical Data*. arXiv:2308.02463.

**Problem**: Existing medical AI models are fragmented across modalities (2D vs 3D) and tasks. No single model could handle the full spectrum of radiology tasks — from X-ray classification to CT report generation to medical VQA — across both 2D and 3D imaging.

**Approach**: RadFM uses a novel architecture enabling **visually conditioned generative pretraining** that accepts interleaved text with 2D or 3D medical images. Vision inputs are processed through a 3D ViT combined with a Perceiver module to generate image tokens integrated with textual data. The model was pretrained on **MedMD** (16 million 2D and 3D medical scans — the first multi-modal dataset to include 3D scans) and fine-tuned on **RadMD** (3 million radiology visual-language pairs). It handles VQA, report generation, rationale diagnosis, and disease diagnosis.

**Dataset**: MedMD (16M scans for pretraining), RadMD (3M pairs for fine-tuning). Evaluated on **RadBench**, a proposed benchmark for radiology-specific tasks.

**Metrics & Results**: RadFM significantly outperformed existing multimodal foundation models across RadBench tasks. It demonstrated strong understanding of both 2D and 3D medical images, with particular strength in radiology-specific reasoning tasks.

**Limitations**: (1) Enormous compute requirements for pretraining. (2) The model weights and training pipeline are complex to reproduce. (3) Generalist nature may sacrifice specialization. (4) RadBench is a new benchmark — limited community adoption for comparison. (5) 3D capability, while impressive, is not relevant to our 2D chest X-ray focus.

**Relevance to Our Project**: RadFM represents the frontier of radiology-specific foundation models. It validates that domain-specialized pretraining outperforms general-purpose models for radiology. However, its scale makes it impractical for most research groups — reinforcing our argument for efficient PEFT approaches.

**What We Can Improve**: Our PEFT approach achieves radiology specialization by fine-tuning <1% of a 7B model's parameters, requiring orders of magnitude less compute than RadFM's pretraining. We trade generality (RadFM handles 2D+3D across radiology) for depth (we specialize in chest X-ray reports with higher expected quality).

---

### 1.9 MedCLIP — Contrastive Learning from Unpaired Medical Images and Text

**Citation**: Wang, Z., Wu, Z., Agarwal, D., & Sun, J. (2022). *MedCLIP: Contrastive Learning from Unpaired Medical Images and Text*. Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP).

**Problem**: Medical vision-language pretraining faces two challenges: (1) scarcity of properly paired image-text data, and (2) false negatives in contrastive learning — different patients' X-rays and reports may describe identical clinical findings, but standard contrastive learning treats them as negatives.

**Approach**: MedCLIP introduces two innovations: (1) **Data decoupling** — images and texts are decoupled, allowing unpaired combinations to be used for training, dramatically increasing effective training data. (2) **Semantic matching loss** — replaces the standard InfoNCE contrastive loss with a knowledge-driven semantic matching loss that uses medical knowledge to determine whether an image-text pair shares clinical semantics, eliminating false negatives.

**Dataset**: Trained on CheXpert and MIMIC-CXR. Evaluated on zero-shot prediction, supervised classification, and image-text retrieval.

**Metrics & Results**: MedCLIP outperformed prior SoTA (GLoRIA) on zero-shot prediction, supervised classification, and retrieval tasks while using significantly less training data. The semantic matching loss was the key contributor to gains.

**Limitations**: (1) Medical knowledge for semantic matching is manually defined. (2) Limited to chest X-rays — unclear if the approach generalizes to other modalities. (3) Zero-shot performance, while improved, may still be insufficient for clinical use. (4) The decoupling strategy assumes that unpaired combinations are semantically meaningful.

**Relevance to Our Project**: MedCLIP's approach to medical vision-language alignment is relevant to our RAG pipeline. Its insight about false negatives in medical contrastive learning informs how we should build our retrieval system — similar reports should be treated as positives, not negatives.

**What We Can Improve**: We use MedCLIP's insights about semantic matching in our RAG pipeline design but go further by generating full structured reports rather than just performing classification or retrieval.

---

### 1.10 TorchXRayVision — A Library of Chest X-Ray Datasets and Models

**Citation**: Cohen, J. P., Viviano, J. D., Bertin, P., Morrison, P., Torabian, P., Guarrera, M., ... & Bertrand, H. (2022). *TorchXRayVision: A Library of Chest X-Ray Datasets and Models*. Proceedings of the 5th International Conference on Medical Imaging with Deep Learning (MIDL), PMLR 172:231-249.

**Problem**: Chest X-ray research suffers from fragmentation — each study uses different preprocessing, splits, and evaluation protocols, making fair comparisons difficult. Pre-trained models are scattered across disconnected repositories.

**Approach**: TorchXRayVision provides a unified PyTorch library with: (1) standardized data loaders for major CXR datasets (NIH, CheXpert, MIMIC-CXR, PadChest, etc.) with consistent preprocessing, (2) pre-trained DenseNet-121 classifiers trained on various dataset combinations, and (3) representation learning models for feature extraction. The library handles normalization, resizing, and label harmonization across datasets with different label sets.

**Dataset**: Supports NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, and others through a unified API.

**Metrics & Results**: Pre-trained models achieve competitive AUC-ROC scores across datasets. The library's primary contribution is reproducibility and standardization rather than novel architectures. Generalization studies using TorchXRayVision revealed significant performance drops when models trained on one dataset are evaluated on another, highlighting the importance of multi-dataset training.

**Limitations**: (1) Only DenseNet-121 architecture — no ViTs or modern CNNs. (2) Classification only — no report generation capability. (3) Multi-dataset models may inherit biases from each constituent dataset. (4) Limited to 2D frontal chest X-rays.

**Relevance to Our Project**: TorchXRayVision provides our strongest off-the-shelf domain-specific baseline. Its multi-dataset pretrained DenseNet-121 is expected to outperform a CheXNet-style single-dataset model. We use it as Phase A baseline (task 2.4) and as a feature extractor baseline.

**What We Can Improve**: We extend beyond TorchXRayVision's DenseNet-121 to include Vision Transformers, modern CNNs, and medical-domain pretrained models. Our classifier also produces structured JSON output rather than just probability vectors.

---

### 1.11 CheXbert — Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT

**Citation**: Smit, A., Jain, S., Rajpurkar, P., Pareek, A., Ng, A. Y., & Lungren, M. P. (2020). *CheXbert: Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP).

**Problem**: Rule-based labelers (like CheXpert's labeler) for extracting pathology labels from radiology reports are rigid and error-prone. Expert annotations are accurate but expensive and unscalable. A method was needed to combine the scalability of automatic labeling with the accuracy of expert annotations.

**Approach**: CheXbert uses a biomedically pre-trained BERT model with a two-stage training strategy: (1) initial training on a large corpus of reports labeled by the CheXpert rule-based labeler (leveraging scale), then (2) fine-tuning on a smaller set of expert-annotated reports augmented via automated backtranslation. This teacher-student approach allows the model to learn general labeling patterns from the rule-based system while correcting its errors using expert knowledge. The model outputs labels for 14 chest X-ray findings.

**Dataset**: Trained on ~190K MIMIC-CXR reports (rule-based labels) + 1,000 expert-annotated reports (augmented with backtranslation). Evaluated against radiologist consensus labels.

**Metrics & Results**: CheXbert achieved a mean F1 of **0.798**, significantly improving over the CheXpert rule-based labeler's **0.743**. The gap to the radiologist benchmark (0.805) was only 0.007 F1 points — near-human performance. Largest gains were on Pneumonia (+0.151 F1), Fracture (+0.120), and Consolidation (+0.105). CheXbert also labeled 190K reports in ~18 minutes on a single GPU, vs. 36 hours for the rule-based labeler.

**Limitations**: (1) Limited to 14 predefined findings — cannot capture severity, location, or temporal context. (2) Performance is bounded by the quality of expert annotations. (3) BERT's token limit constrains maximum report length. (4) Does not extract relationships between findings.

**Relevance to Our Project**: CheXbert serves as our **primary clinical evaluation metric**. We use CheXbert F1 to assess whether our generated reports contain the correct clinical findings, complementing lexical metrics (BLEU, ROUGE). Understanding its strengths and 14-finding limitation is essential for interpreting our evaluation results.

**What We Can Improve**: We acknowledge CheXbert F1's limitations in our evaluation protocol and supplement it with RadGraph F1 (which captures relationships) and human expert evaluation for a more complete clinical assessment.

---

### 1.12 RadGraph — Extracting Clinical Entities and Relations from Radiology Reports

**Citation**: Jain, S., Agrawal, A., Saporta, A., Truong, S. Q., Duong, D. N., Bui, T., ... & Lungren, M. P. (2021). *RadGraph: Extracting Clinical Entities and Relations from Radiology Reports*. Thirty-fifth Conference on Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track.

**Problem**: Evaluating radiology reports requires understanding clinical entities (observations, anatomy) and their relationships — not just word overlap. Existing evaluation metrics (BLEU, ROUGE) measure lexical similarity but miss clinical accuracy. A structured representation of clinical information in reports was needed.

**Approach**: RadGraph defines a novel schema for structuring radiology reports into entity-relation graphs. Entities are continuous text spans categorized by type (observation, anatomy), and relations capture clinical relationships between entities. The authors trained a **DYGIE++** model (Dynamic Graph Information Extraction) initialized with **PubMedBERT** weights for joint entity and relation extraction. The model performs simultaneous entity recognition and relation classification.

**Dataset**: 500 MIMIC-CXR/CheXpert reports annotated by board-certified radiologists (development set) + 100 reports (test set, 50 MIMIC-CXR + 50 CheXpert) with independent annotations. An inference set of 220K+ automatically annotated MIMIC-CXR reports was also released.

**Metrics & Results**: The RadGraph benchmark model achieved micro F1 of **0.82** on MIMIC-CXR and **0.73** on CheXpert for end-to-end relation extraction. As an evaluation metric, RadGraph F1 demonstrated significantly better correlation with radiologist judgments of report quality than BLEU, ROUGE, or METEOR. It is a core component of **RadCliQ**, a composite metric achieving even higher correlation with human evaluation.

**Limitations**: (1) Schema is designed for chest X-ray reports — may not generalize to other radiology modalities. (2) Entity-relation extraction has inherent errors that propagate to evaluation. (3) The 500-report annotation set is relatively small. (4) Computational cost of running entity-relation extraction on every generated report during evaluation.

**Relevance to Our Project**: RadGraph F1 is our **secondary clinical evaluation metric**, complementing CheXbert F1. While CheXbert assesses whether the right findings are mentioned, RadGraph F1 assesses whether the relationships between findings are correct (e.g., "opacity in the left lower lobe" vs. "opacity in the right upper lobe"). Together, they provide a comprehensive clinical accuracy assessment.

**What We Can Improve**: We use both CheXbert F1 and RadGraph F1 in our evaluation — most prior work uses only one. This dual-metric approach strengthens our paper's evaluation rigor. We also include human evaluation to cover aspects neither automated metric captures (report readability, clinical utility, actionability).

---

## 2. Research Area Summaries

### 2.1 X-Ray Classification Models (Task 1.1)

Chest X-ray classification has evolved through three generations. **First-generation** models (2017-2019) used CNNs pretrained on ImageNet: CheXNet's DenseNet-121 established the paradigm, achieving radiologist-competitive AUC on pneumonia detection. CheXpert extended this with uncertainty-aware training, showing that handling ambiguous labels is as important as model architecture. **Second-generation** approaches (2020-2022) introduced domain-specific pretraining: TorchXRayVision aggregated multiple CXR datasets for multi-dataset DenseNet training, and contrastive models (MedCLIP, BiomedCLIP) aligned visual and textual representations. **Third-generation** models (2023+) bring Vision Transformers to radiology — Swin Transformers leverage shifted-window attention for localized features, while DeiT provides data-efficient ViT training via knowledge distillation. The open debate is whether ViTs' global attention mechanism improves radiographic pathology detection over CNNs' local feature extraction. Our project directly addresses this by benchmarking CNNs (DenseNet, EfficientNet, ConvNeXt) against ViTs (Swin, DeiT, ViT-B/16) and medical-domain pretrained models (TorchXRayVision, BiomedCLIP) on the same dataset with identical training protocols.

**Gap**: No single study has systematically compared all three architecture families (CNN, ViT, medical-pretrained) on CXR classification with consistent evaluation. Most comparisons are pairwise or use different datasets/splits.

---

### 2.2 Medical Report Generation (Task 1.2)

Report generation has undergone a paradigm shift from encoder-decoder architectures to LLM-based approaches. **Pre-LLM era** (2018-2022): R2Gen introduced memory-driven Transformers for maintaining coherence across long reports; R2GenCMN extended this with cross-modal memory for better visual-textual alignment. These models improved NLG metrics but generated clinically generic text. **Transition period** (2022-2023): Contrastive pretraining (MedCLIP, BiomedCLIP) improved visual-textual alignment, and CNN-Transformer hybrids combined local feature extraction with global reasoning. **LLM era** (2023-present): LLaVA-Med demonstrated efficient domain adaptation of VLMs; Med-PaLM M showed generalist models can match specialists; RadFM specialized for radiology with 2D+3D support. The current frontier uses PEFT (LoRA, QLoRA) to efficiently fine-tune 7B-14B models on domain data, achieving competitive quality at a fraction of the compute.

**Gap**: Most LLM-based approaches are either (1) proprietary and unreproducible (Med-PaLM M), (2) general-purpose without radiology specialization (LLaVA-Med), or (3) too large for practical deployment (RadFM). No study has systematically compared PEFT fine-tuned open-weight 7B models with and without RAG augmentation for chest X-ray report generation.

---

### 2.3 Vision-Language Models in Radiology (Task 1.3)

VLMs have become central to radiology AI, serving as bridges between imaging and text. **Contrastive models** (CLIP-based): BiomedCLIP pretrained on 15M PMC pairs established SoTA in biomedical retrieval and zero-shot classification; MedCLIP addressed false negatives in medical contrastive learning via semantic matching loss. These models excel at embedding and retrieval but cannot generate clinical text. **Generative VLMs**: LLaVA-Med adapted general VLMs to biomedicine via curriculum learning and GPT-4-generated instruction data; Med-PaLM M built a generalist across 14 biomedical tasks; RadFM specialized for radiology with 2D+3D support. **Key insight**: Contrastive VLMs (CLIP variants) are most valuable as components — providing embeddings for RAG pipelines and backbones for classifiers — while generative VLMs (LLaVA-Med style) handle text generation. Our pipeline leverages both: BiomedCLIP embeddings for RAG retrieval, and PEFT fine-tuned LLMs for report generation.

**Gap**: No work combines a dedicated classifier (producing structured JSON) with a PEFT-tuned LLM augmented by VLM-embedded RAG. Most approaches are monolithic end-to-end systems.

---

### 2.4 Evaluation Metrics for Radiology Reports (Task 1.4)

Evaluation of generated radiology reports operates at two levels. **Linguistic metrics** (BLEU, ROUGE-L, METEOR) measure lexical overlap between generated and reference reports. While easy to compute, they correlate poorly with clinical accuracy — a report using different wording for the same finding scores low on BLEU but is clinically correct. **Clinical metrics** address this: CheXbert F1 extracts 14 pathology labels from both generated and reference reports, then computes F1 on label agreement (mean F1 = 0.798, near-human at 0.805). RadGraph F1 goes deeper, extracting entity-relation graphs to assess whether clinical relationships are correct (micro F1 = 0.82 on MIMIC-CXR). **RadCliQ** combines RadGraph F1 with other metrics for higher correlation with radiologist judgments. **Human evaluation** remains the gold standard — expert radiologists assess accuracy, completeness, and clinical utility — but is expensive and unscalable.

**Gap**: Most studies report only BLEU/ROUGE or only CheXbert F1. Comprehensive evaluation using linguistic metrics + CheXbert F1 + RadGraph F1 + human evaluation is rare. Our project will use all four levels.

---

### 2.5 Medical VQA and Chatbot Approaches (Task 1.5)

Medical VQA has evolved from narrow classification-based models to multimodal foundation models. Current approaches include PEFT-adapted VLMs with medical instruction tuning, RAG-augmented reasoning for factual grounding, and chain-of-thought prompting for interpretable clinical reasoning. However, a significant **deployment gap** exists: models achieving high benchmark accuracy (VQA-RAD, SLAKE) fail in clinical practice due to (1) misalignment between evaluation metrics and clinical safety, (2) lack of EHR/patient history integration, (3) hallucination risk without robust knowledge grounding, and (4) absence of standardized safety guardrails. Clinician surveys indicate preference for interactive, dialogue-based systems that focus on specific anatomical regions and incorporate domain knowledge, rather than generic VQA outputs.

**Gap**: Most medical chatbots are either (1) research prototypes evaluated only on benchmarks, or (2) commercial systems without published evaluation. Our chatbot reuses the PEFT fine-tuned report generation model with a conversational system prompt, demonstrating model versatility while including explicit safety guardrails (uncertainty detection, physician referral, out-of-scope deflection).

---

### 2.6 Professional Radiology Reporting Standards (Task 1.6)

Professional radiology reports follow the ACR-recommended structured format: **Indication** (clinical context/reason for exam) → **Technique** (imaging modality, positioning, contrast) → **Comparison** (prior studies for interval assessment) → **Findings** (systematic anatomical review) → **Impression** (concise summary with recommendations). The Findings section follows a consistent anatomical order: Lungs/Airways → Cardiomediastinal Silhouette → Pleura → Bones/Soft Tissues → Support Devices. Radiologists use standardized terminology — "opacity" over "infiltrate," "consolidation" over "infection" — and grade severity (mild/moderate/severe). The ACR Lung-RADS system provides structured categorization for lung nodule management. Clinical workflow involves dictation in reading rooms with preliminary reads by trainees and final reads by attendings, with turnaround times typically under 24 hours for routine studies. Reports must directly answer the clinical question posed in the indication and provide actionable recommendations.

**Implication for Our Project**: Our LLM must learn this exact structure and terminology. The PEFT fine-tuning on MIMIC-CXR reports (which follow this format) should naturally encode these conventions. Our evaluation should assess structural compliance in addition to clinical accuracy.

---

## 3. Comparison Matrix

| Model | Year | Type | Params | Task | Dataset | Key Metric | Open? |
|-------|------|------|--------|------|---------|------------|-------|
| CheXNet | 2017 | CNN (DenseNet-121) | 8M | Classification | ChestX-ray14 | AUC ~0.84 avg | ✅ |
| CheXpert | 2019 | Dataset + Labeler | — | Classification | CheXpert (224K) | AUC 0.81-0.94 | ✅ |
| R2Gen | 2020 | Transformer + Memory | ~100M | Report Gen | IU/MIMIC-CXR | BLEU-4: 0.165 (IU) | ✅ |
| CheXbert | 2020 | BERT | 110M | Report Labeling | MIMIC-CXR | F1: 0.798 | ✅ |
| R2GenCMN | 2021 | Transformer + CMN | ~100M | Report Gen | IU/MIMIC-CXR | BLEU-4: 0.175 (IU) | ✅ |
| RadGraph | 2021 | DYGIE++ / PubMedBERT | 110M | Entity-Relation | MIMIC/CheXpert | F1: 0.82 (MIMIC) | ✅ |
| MedCLIP | 2022 | CLIP variant | 86M | VL Alignment | CheXpert/MIMIC | Zero-shot SoTA | ✅ |
| TorchXRayVision | 2022 | DenseNet-121 lib | 8M | Classification | Multi-dataset | Competitive AUC | ✅ |
| BiomedCLIP | 2023 | CLIP (ViT-B/16) | 86M | VL Pretraining | PMC-15M | Cross-modal SoTA | ✅ |
| LLaVA-Med | 2023 | VLM (LLaVA) | 7-13B | Med VQA | PMC + GPT-4 | VQA SoTA | ✅ |
| Med-PaLM M | 2023 | Generalist (PaLM-E) | 560B+ | 14 tasks | MultiMedBench | 10/14 SoTA | ❌ |
| RadFM | 2023 | Foundation (ViT+LLM) | Large | Radiology tasks | MedMD (16M) | RadBench SoTA | ✅ |

---

## 4. Research Gap Analysis & Our Positioning

### Identified Gaps

1. **No systematic CNN vs ViT comparison for CXR**: Studies compare pairwise architectures, but no single study benchmarks all three families (CNN, ViT, medical-pretrained) on the same dataset with identical protocols.

2. **PEFT for radiology report generation is underexplored**: Most LLM-based approaches use either full fine-tuning (expensive), prompt engineering only (limited), or proprietary APIs (unreproducible). QLoRA fine-tuning of open-weight 7B models for radiology reports has no systematic study.

3. **RAG augmentation for report generation lacks evaluation**: While RAG is widely used in general NLP, its impact on radiology report clinical accuracy (measured by CheXbert F1 and RadGraph F1) has not been systematically evaluated.

4. **Modular pipeline vs. end-to-end**: Most approaches are monolithic (image → report). No study has rigorously evaluated a modular approach (image → classifier → structured JSON → LLM → report) against end-to-end baselines.

5. **Comprehensive evaluation is rare**: Most papers report 1-2 metric types. Evaluation using linguistic + CheXbert F1 + RadGraph F1 + human evaluation is the exception, not the norm.

### Our Positioning

**Paper framing**: *"Efficient Radiology Report Generation via Parameter-Efficient Fine-Tuning of Open-Weight Language Models with Retrieval Augmentation"*

**Key contributions**:
1. Systematic comparison of CNN vs ViT vs medical-pretrained classifiers for CXR (fills Gap 1)
2. First systematic evaluation of QLoRA fine-tuned 7B/14B open-weight models for radiology report generation (fills Gap 2)
3. Rigorous evaluation of RAG impact using clinical metrics (fills Gap 3)
4. Modular, interpretable pipeline with structured intermediate representations (fills Gap 4)
5. Comprehensive 4-level evaluation protocol (fills Gap 5)
6. Practical deployment story: PEFT 7B at 4-bit runs on ~$200 consumer GPU → hospital-ready (privacy, cost, latency)

### Publishable Angles

- **Efficiency**: "Achieving competitive radiology report generation with <1% trainable parameters"
- **Accessibility**: "Hospital-deployable radiology AI on consumer hardware"
- **Modularity**: "Interpretable pipeline vs. black-box end-to-end models"
- **RAG Impact**: "Does retrieval augmentation improve clinical accuracy of generated reports?"
- **Architecture Debate**: "CNN vs Vision Transformer for chest X-ray pathology detection"

---

## 5. References (BibTeX)

```bibtex
@article{rajpurkar2017chexnet,
  title={CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning},
  author={Rajpurkar, Pranav and Irvin, Jeremy and Zhu, Kaylie and Yang, Brandon and Mehta, Hershel and Duan, Tony and Ding, Daisy and Bagul, Aarti and Langlotz, Curtis and Shpanskaya, Katie and others},
  journal={arXiv preprint arXiv:1711.05225},
  year={2017}
}

@inproceedings{irvin2019chexpert,
  title={CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison},
  author={Irvin, Jeremy and Rajpurkar, Pranav and Ko, Michael and Yu, Yifan and Ciurea-Ilcus, Silviana and Chute, Chris and Marber, Henrik and Haghgoo, Behzad and Ball, Robyn and Shpanskaya, Katie and others},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={33},
  pages={590--597},
  year={2019}
}

@inproceedings{chen2020r2gen,
  title={Generating Radiology Reports via Memory-driven Transformer},
  author={Chen, Zhihong and Song, Yan and Chang, Tsung-Hui and Wan, Xiang},
  booktitle={Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages={1439--1449},
  year={2020}
}

@inproceedings{chen2021r2gencmn,
  title={Cross-modal Memory Networks for Radiology Report Generation},
  author={Chen, Zhihong and Shen, Yaling and Song, Yan and Wan, Xiang},
  booktitle={Proceedings of the 59th Annual Meeting of the ACL and the 11th IJCNLP},
  pages={5904--5914},
  year={2021}
}

@inproceedings{li2023llavamed,
  title={LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day},
  author={Li, Chunyuan and Wong, Cliff and Zhang, Sheng and Usuyama, Naoto and Liu, Haotian and Yang, Jianwei and Naumann, Tristan and Poon, Hoifung and Gao, Jianfeng},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023}
}

@article{tu2023medpalm,
  title={Towards Generalist Biomedical AI},
  author={Tu, Tao and Azizi, Shekoofeh and Driess, Danny and Schaekermann, Mike and Amin, Mohamed and Chang, Pi-Chuan and others},
  journal={arXiv preprint arXiv:2307.14334},
  year={2023}
}

@article{zhang2023biomedclip,
  title={Large-Scale Domain-Specific Pretraining for Biomedical Vision-Language Processing},
  author={Zhang, Sheng and Xu, Yanbo and Usuyama, Naoto and Bagher, Jaspreet and Jansen, Robert and Harber, Tristan and others},
  journal={arXiv preprint arXiv:2303.00915},
  year={2023}
}

@article{wu2023radfm,
  title={Towards Generalist Foundation Model for Radiology by Leveraging Web-scale 2D\&3D Medical Data},
  author={Wu, Chaoyi and Zhang, Xiaoman and Zhang, Ya'nan and Wang, Yanfeng and Xie, Weidi},
  journal={arXiv preprint arXiv:2308.02463},
  year={2023}
}

@inproceedings{wang2022medclip,
  title={MedCLIP: Contrastive Learning from Unpaired Medical Images and Text},
  author={Wang, Zifeng and Wu, Zhenbang and Agarwal, Dinesh and Sun, Jimeng},
  booktitle={Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2022}
}

@inproceedings{cohen2022torchxrayvision,
  title={TorchXRayVision: A Library of Chest X-Ray Datasets and Models},
  author={Cohen, Joseph Paul and Viviano, Joseph D and Bertin, Paul and Morrison, Paul and Torabian, Parsa and Guarrera, Matteo and Lungren, Matthew P and Chaudhari, Akshay and Brooks, Rupert and Hashir, Mohammad and Bertrand, Hadrien},
  booktitle={Medical Imaging with Deep Learning (MIDL)},
  pages={231--249},
  year={2022}
}

@inproceedings{smit2020chexbert,
  title={CheXbert: Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT},
  author={Smit, Akshay and Jain, Saahil and Rajpurkar, Pranav and Pareek, Anuj and Ng, Andrew Y and Lungren, Matthew P},
  booktitle={Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2020}
}

@inproceedings{jain2021radgraph,
  title={RadGraph: Extracting Clinical Entities and Relations from Radiology Reports},
  author={Jain, Saahil and Agrawal, Ashwin and Saporta, Adriel and Truong, Steven QH and Duong, Du Nguyen and Bui, Tan and others},
  booktitle={Thirty-fifth Conference on Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year={2021}
}
```

---

*This document covers Phase 1 tasks 1.1–1.15 from the project tracker. All 12 papers reviewed with detailed analysis. Ready for Phase 2 execution.*
