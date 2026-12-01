# Benchmark Results — QWEN2.5_3B_GRPO

| Metric Category | Metric | Score |
| :--- | :--- | :--- |
| **Reasoning** | `<think>` Adherence | **100.0%** |
| **Reasoning** | Mean Reasoning Word Count | **81.6 words** |
| **Clinical Quality** | Pathology Clinical F1 | **0.6381** |
| **Clinical Quality** | Clinical Precision | **0.5833** |
| **Clinical Quality** | Clinical Recall | **0.9333** |
| **Clinical Safety** | Hallucination Rate | **15.83%** |
| **Lexical Overlap** | BLEU-1 | **0.1473** |
| **Lexical Overlap** | BLEU-4 | **0.0020** |
| **Lexical Overlap** | ROUGE-1 | **0.1980** |
| **Lexical Overlap** | ROUGE-L | **0.1254** |

### LaTeX Snippet for Paper Table:
```latex
\begin{tabular}{lccccc}
\toprule
\textbf{Model} & \textbf{BLEU-4} & \textbf{ROUGE-L} & \textbf{Clinical F1} & \textbf{Hallucination} & \textbf{CoT Adherence} \\
\midrule
Qwen2.5 3B Grpo & 0.002 & 0.125 & 0.638 & 15.8\% & 100.0\% \\
\bottomrule
\end{tabular}
```
