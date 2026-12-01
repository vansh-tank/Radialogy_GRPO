#!/usr/bin/env python3
"""
pipeline_cxr_to_report.py — End-to-End Chest X-Ray to Clinical Report Pipeline

Connects the Vision Classifier with the GRPO-trained Clinical Reasoning LLM:
  [Chest X-Ray Image]
          │
          ▼
  [Classifier (CheXpert / TorchXRayVision)] ──► Multi-label probabilities & findings profile
          │
          ▼
  [GRPO Reasoning LLM (qwen_radiology_grpo)] ──► <think> Clinical Diagnostic Reasoning </think>
          │
          ▼
  [Structured Radiology Report] ──► FINDINGS + IMPRESSION + Critical Clinical Alerts

Usage:
  # Run a complete built-in clinical case demo:
  python pipeline_cxr_to_report.py --demo

  # Run on a custom case with findings profile:
  python pipeline_cxr_to_report.py --indication "68M acute dyspnea" --findings "Cardiomegaly, Pulmonary Edema"

  # Run with an image:
  python pipeline_cxr_to_report.py --image path/to/chest_xray.png --indication "Shortness of breath"
"""

import os
import sys
import re
import json
import argparse
from typing import Dict, Any, List, Optional, Tuple

# CheXpert / MIMIC-CXR 14 standard pathology categories
CHEXPERT_PATHOLOGIES = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices"
]

# Pathologies tracked by the GRPO Clinical LLM
GRPO_KEY_PATHOLOGIES = [
    "Cardiomegaly",
    "Pulmonary Edema",
    "Pleural Effusion",
    "Pneumothorax",
    "Atelectasis",
    "Consolidation",
    "Pneumonia",
    "Fracture",
    "Support Devices"
]

# Critical life-threatening findings requiring clinical alert banners
CRITICAL_FINDINGS = ["Pneumothorax", "Pulmonary Edema", "Consolidation", "Pleural Effusion"]


# ==============================================================================
# 1. Vision Classifier Module
# ==============================================================================

class CXRClassifier:
    """
    Multi-label Chest X-Ray classifier interface.
    Supports loading trained PyTorch / timm models (e.g. EfficientNet-B4 or Swin-Tiny),
    with a graceful simulation fallback when running on machines without local vision checkpoints.
    """

    def __init__(self, checkpoint_path: Optional[str] = None, model_name: str = "efficientnet_b4"):
        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.model = None
        self.labels = CHEXPERT_PATHOLOGIES
        self.device = "cuda" if self._has_cuda() else ("mps" if self._has_mps() else "cpu")
        self._init_model()

    @staticmethod
    def _has_cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    @staticmethod
    def _has_mps():
        try:
            import torch
            return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        except:
            return False

    def _init_model(self):
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            try:
                import torch
                import timm
                print(f"Loading vision classifier '{self.model_name}' from {self.checkpoint_path}...")
                self.model = timm.create_model(self.model_name, num_classes=len(self.labels), pretrained=False)
                state = torch.load(self.checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state.get("state_dict", state))
                self.model.to(self.device).eval()
                print("✅ Vision classifier loaded.")
            except Exception as e:
                print(f"⚠️ Could not load classifier checkpoint: {e}. Using simulated classifier mode.")
                self.model = None
        else:
            self.model = None

    def predict(self, image_path: Optional[str] = None, mock_positives: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Runs image classification, returning per-pathology predicted probabilities [0.0 - 1.0].
        """
        if self.model is not None and image_path and os.path.exists(image_path):
            try:
                import torch
                from PIL import Image
                import torchvision.transforms as T

                transform = T.Compose([
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                img = Image.open(image_path).convert('RGB')
                tensor = transform(img).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    logits = self.model(tensor)
                    probs = torch.sigmoid(logits)[0].cpu().numpy()

                return {label: round(float(prob), 4) for label, prob in zip(self.labels, probs)}
            except Exception as e:
                print(f"⚠️ Inference error on image {image_path}: {e}")

        # Simulated prediction mode based on mock positives or default realistic profile
        probs = {}
        target_positives = [p.lower() for p in (mock_positives or ["Cardiomegaly", "Edema", "Pleural Effusion"])]
        for label in self.labels:
            lbl_lower = label.lower()
            if any(pos in lbl_lower or lbl_lower in pos for pos in target_positives):
                probs[label] = round(0.78 + (hash(label) % 18) / 100.0, 3)
            elif "no finding" in target_positives and label == "No Finding":
                probs[label] = 0.92
            else:
                probs[label] = round(0.04 + (hash(label) % 12) / 100.0, 3)
        return probs

    def build_findings_profile(self, probs: Dict[str, float], threshold: float = 0.50) -> Tuple[str, Dict[str, int]]:
        """
        Converts probability scores into the structured prompt profile expected by the GRPO LLM.
        """
        summary_lines = []
        labels_dict = {}

        # Map CheXpert names to GRPO names (e.g. Edema -> Pulmonary Edema)
        name_map = {
            "Edema": "Pulmonary Edema",
            "Lung Opacity": "Consolidation"
        }

        for path in GRPO_KEY_PATHOLOGIES:
            chexpert_name = "Edema" if path == "Pulmonary Edema" else path
            prob = probs.get(chexpert_name, probs.get(path, 0.05))

            if prob >= threshold:
                summary_lines.append(f"- {path}: Suspected / Present (Confidence: {prob*100:.1f}%)")
                labels_dict[path.lower()] = 1
            else:
                summary_lines.append(f"- {path}: Absent / Negative (Confidence: {(1-prob)*100:.1f}%)")
                labels_dict[path.lower()] = 0

        has_any_positive = any(v == 1 for v in labels_dict.values())
        if not has_any_positive:
            summary_lines = ["- No acute cardiopulmonary abnormality specified"]

        return "\n".join(summary_lines), labels_dict


# ==============================================================================
# 2. GRPO Clinical Reasoning LLM Module
# ==============================================================================

class GRPORadiologyLLM:
    """
    Clinical Reasoning LLM loaded from the trained GRPO LoRA checkpoint.
    Executes diagnostic chain-of-thought in <think> tags followed by FINDINGS and IMPRESSION.
    """

    def __init__(self, adapter_path: str = "./qwen_radiology_grpo", base_model: str = "Qwen/Qwen2.5-3B-Instruct"):
        self.adapter_path = adapter_path
        self.base_model = base_model
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if self._has_cuda() else ("mps" if self._has_mps() else "cpu")
        self._load()

    @staticmethod
    def _has_cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    @staticmethod
    def _has_mps():
        try:
            import torch
            return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        except:
            return False

    def _load(self):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel

            print(f"Loading GRPO Reasoning LLM ({self.device})...")
            tok_path = self.adapter_path if os.path.exists(self.adapter_path) else self.base_model
            self.tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

            dtype = torch.float16 if self.device in ["cuda", "mps"] else torch.float32
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=dtype,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            if self.device != "cuda":
                base = base.to(self.device)

            if os.path.exists(self.adapter_path):
                print(f"Attaching GRPO LoRA weights from {self.adapter_path}...")
                self.model = PeftModel.from_pretrained(base, self.adapter_path)
            else:
                self.model = base

            self.model.eval()
            print("✅ GRPO LLM ready for inference.")
        except Exception as e:
            print(f"⚠️ PyTorch/Transformers not available or failed: {e}")
            print("ℹ️ Running in realistic simulation mode for demonstration.")
            self.model = None

    def generate_report(self, indication: str, findings_profile: str) -> str:
        prompt = (
            f"<|im_start|>system\n"
            f"You are an expert board-certified diagnostic radiologist. Analyze the clinical indication and observed findings. "
            f"First, provide your clinical reasoning step-by-step inside <think>...</think> tags. "
            f"Then, output the final structured report with FINDINGS and IMPRESSION sections.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"### Clinical Indication:\n{indication}\n\n"
            f"### Preliminary Findings Profile:\n{findings_profile}\n\n"
            f"Generate your clinical reasoning inside <think>...</think> tags, followed by the structured radiology report.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        if self.model is not None and self.tokenizer is not None:
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=450,
                    temperature=0.6,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            generated = self.tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            return generated.strip()
        else:
            return self._mock_reasoned_report(indication, findings_profile)

    def _mock_reasoned_report(self, indication: str, findings_profile: str) -> str:
        present = [p for p in GRPO_KEY_PATHOLOGIES if f"{p}: Suspected / Present" in findings_profile]
        absent = [p for p in GRPO_KEY_PATHOLOGIES if f"{p}: Absent / Negative" in findings_profile]

        reasoning = (
            f"<think>\n"
            f"1. Clinical Evaluation: Patient presents for evaluation of {indication.lower().strip()}.\n"
            f"2. Objective Image Findings: Preliminary multi-label scan flags positive indications for {', '.join(present) if present else 'normal thoracic anatomy'}, "
            f"with negative findings for {', '.join(absent[:3]) if absent else 'gross acute pathology'}.\n"
            f"3. Diagnostic Synthesis: The radiographic signs correlate directly with the clinical indication. "
            f"Assessing severity, anatomical distribution, and potential complications.\n"
            f"4. Reporting Strategy: Construct clear anatomical FINDINGS covering lungs, pleura, cardiomediastinum, and bones, followed by a concise, actionable IMPRESSION.\n"
            f"</think>\n"
        )

        findings_lines = []
        impression_lines = []

        if "Cardiomegaly" in present:
            findings_lines.append("The cardiac silhouette is moderately enlarged with cardiothoracic ratio > 0.55.")
            impression_lines.append("Cardiomegaly.")
        else:
            findings_lines.append("Cardiac silhouette and mediastinal contours are within normal limits.")

        if "Pulmonary Edema" in present:
            findings_lines.append("Prominent bilateral perihilar haze, Kerley B lines, and vascular redistribution consistent with pulmonary edema.")
            impression_lines.append("Moderate acute pulmonary edema.")

        if "Pleural Effusion" in present:
            findings_lines.append("Bilateral costophrenic angle blunting indicating pleural effusions, right greater than left.")
            impression_lines.append("Bilateral pleural effusions.")

        if "Pneumothorax" in present:
            findings_lines.append("Apical pleural separation noted with absent peripheral lung markings.")
            impression_lines.append("Pneumothorax observed; clinical correlation advised.")
        elif "Pneumothorax" in absent:
            findings_lines.append("No evidence of pneumothorax.")

        if "Pneumonia" in present or "Consolidation" in present:
            findings_lines.append("Focal dense alveolar consolidation with air bronchograms in the lower lung zone.")
            impression_lines.append("Lobar consolidation concerning for active infectious pneumonia.")

        if not present:
            findings_lines.append("Lungs are clear bilaterally without focal consolidation, pleural effusion, or pneumothorax. Osseous structures are intact.")
            impression_lines.append("No acute cardiopulmonary abnormality.")

        findings_text = "\n".join(findings_lines)
        impression_text = "\n".join(f"{i+1}. {item}" for i, item in enumerate(impression_lines))

        return f"{reasoning}\nFINDINGS:\n{findings_text}\n\nIMPRESSION:\n{impression_text}"


# ==============================================================================
# 3. End-to-End CXR Pipeline Class
# ==============================================================================

class CXRReportPipeline:
    """
    End-to-End Pipeline orchestrating Chest X-Ray image intake, classification,
    clinical prompt compilation, GRPO reasoning generation, and critical alert triage.
    """

    def __init__(
        self,
        classifier_checkpoint: Optional[str] = None,
        llm_adapter_path: str = "./qwen_radiology_grpo",
        base_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    ):
        print("Initializing Antigravity Radiology End-to-End Pipeline...")
        self.classifier = CXRClassifier(checkpoint_path=classifier_checkpoint)
        self.llm = GRPORadiologyLLM(adapter_path=llm_adapter_path, base_model=base_model_id)

    def run(
        self,
        image_path: Optional[str] = None,
        indication: str = "Routine examination.",
        predefined_positives: Optional[List[str]] = None,
        confidence_threshold: float = 0.50
    ) -> Dict[str, Any]:
        """
        Executes end-to-end pipeline:
          Image/Positives -> Classifier Probs -> Profile -> GRPO LLM -> Structured Report
        """
        print(f"\n[Step 1/3] Running Vision Classifier on input (Indication: '{indication}')...")
        probs = self.classifier.predict(image_path=image_path, mock_positives=predefined_positives)

        findings_profile, labels_dict = self.classifier.build_findings_profile(probs, threshold=confidence_threshold)

        print("[Step 2/3] Generating Clinical Reasoning & Radiology Report via GRPO LLM...")
        raw_output = self.llm.generate_report(indication, findings_profile)

        print("[Step 3/3] Parsing Sections & Checking Critical Alerts...")
        # Extract <think> reasoning
        think_match = re.search(r'<think>(.*?)</think>', raw_output, re.DOTALL | re.IGNORECASE)
        reasoning = think_match.group(1).strip() if think_match else ""

        # Extract report body
        report_body = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL | re.IGNORECASE).strip()

        # Findings
        find_match = re.search(r'FINDINGS:\s*(.*?)(?=\n\s*IMPRESSION:|\Z)', report_body, re.DOTALL | re.IGNORECASE)
        findings = find_match.group(1).strip() if find_match else ""

        # Impression
        imp_match = re.search(r'IMPRESSION:\s*(.*?)$', report_body, re.DOTALL | re.IGNORECASE)
        impression = imp_match.group(1).strip() if imp_match else report_body

        # Critical Alerts Check
        alerts = []
        for crit in CRITICAL_FINDINGS:
            if crit.lower() in impression.lower() and f"no {crit.lower()}" not in impression.lower():
                alerts.append(f"CRITICAL FINDING DETECTED: {crit.upper()}")

        return {
            "indication": indication,
            "classifier_probabilities": probs,
            "findings_profile": findings_profile,
            "clinical_reasoning": reasoning,
            "findings": findings,
            "impression": impression,
            "full_report": report_body,
            "critical_alerts": alerts
        }

    def print_report_card(self, result: Dict[str, Any]):
        """Prints a clean, formatted clinical report card to the console."""
        print("\n" + "="*70)
        print("📋 ANTIGRAVITY RADIOLOGY REPORT — CLINICAL REASONING PIPELINE")
        print("="*70)
        print(f"CLINICAL INDICATION:\n  {result['indication']}")
        print("\nCLASSIFIER FINDINGS PROFILE:")
        for line in result['findings_profile'].split('\n'):
            print(f"  {line}")

        if result['critical_alerts']:
            print("\n🚨 URGENT CLINICAL ALERTS:")
            for alert in result['critical_alerts']:
                print(f"  ⚠️  {alert}")

        print("\n" + "-"*70)
        print("🧠 STEP-BY-STEP CLINICAL REASONING (<think>):")
        print("-"*70)
        print(result['clinical_reasoning'] if result['clinical_reasoning'] else "No reasoning block generated.")

        print("\n" + "-"*70)
        print("📄 FINAL STRUCTURED RADIOLOGY REPORT:")
        print("-"*70)
        if result['findings']:
            print(f"FINDINGS:\n{result['findings']}\n")
        print(f"IMPRESSION:\n{result['impression']}")
        print("="*70 + "\n")


# ==============================================================================
# 4. Command Line & Demo Execution
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="End-to-End Chest X-Ray to Clinical Report Pipeline")
    parser.add_argument("--image", type=str, default=None, help="Path to input chest X-ray image (DICOM / PNG / JPEG)")
    parser.add_argument("--indication", type=str, default="68-year-old male with acute worsening dyspnea, orthopnea, and fever.", help="Clinical indication / reason for exam")
    parser.add_argument("--findings", type=str, default=None, help="Comma-separated positive findings (e.g. 'Cardiomegaly, Pulmonary Edema')")
    parser.add_argument("--classifier_model", type=str, default=None, help="Path to trained classifier weights")
    parser.add_argument("--llm_adapter", type=str, default="./qwen_radiology_grpo", help="Path to trained GRPO LoRA adapter")
    parser.add_argument("--demo", action="store_true", help="Run 3 representative clinical demo cases")
    args = parser.parse_args()

    pipeline = CXRReportPipeline(
        classifier_checkpoint=args.classifier_model,
        llm_adapter_path=args.llm_adapter
    )

    if args.demo:
        demo_cases = [
            {
                "title": "CASE 1: Acute Congestive Heart Failure & Edema",
                "indication": "68-year-old male with acute worsening dyspnea, orthopnea, and bilateral lower extremity edema.",
                "positives": ["Cardiomegaly", "Edema", "Pleural Effusion"]
            },
            {
                "title": "CASE 2: Post-Procedure Pneumothorax",
                "indication": "45-year-old female presenting with acute pleuritic chest pain and desaturation after central venous catheterization.",
                "positives": ["Pneumothorax", "Support Devices"]
            },
            {
                "title": "CASE 3: Normal Pre-operative Clearance",
                "indication": "52-year-old male undergoing elective arthroscopic surgery. No acute symptoms.",
                "positives": ["No Finding"]
            }
        ]

        print("\n" + "#"*70)
        print("🌟 RUNNING 3 CLINICAL PIPELINE DEMO CASES")
        print("#"*70)

        for case in demo_cases:
            print(f"\n▶️  DEMO {case['title']}")
            res = pipeline.run(
                indication=case["indication"],
                predefined_positives=case["positives"]
            )
            pipeline.print_report_card(res)
    else:
        positives = [p.strip() for p in args.findings.split(',')] if args.findings else None
        res = pipeline.run(
            image_path=args.image,
            indication=args.indication,
            predefined_positives=positives
        )
        pipeline.print_report_card(res)

if __name__ == "__main__":
    main()
