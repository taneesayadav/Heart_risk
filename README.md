# Explainable Health Risk Prediction from Lifestyle Data: Base vs Retrieval-Augmented LLM Explanations

Code and result files for the research paper **"LLM Explanations for Lifestyle-Based Heart Risk: A Base versus Retrieval-Augmented Comparison"**.

Authors: Taneesa Yadav, Ganesh Kumar. Guide: Dr. Milan Saxena. B.Tech CSE, Galgotias University, Greater Noida, India.

> **Research prototype only.** This is not a medical tool and gives no medical advice. No doctor or clinician reviewed the explanations. All metrics are automatic and keyword-based.

## What this project does

1. **Risk prediction.** A QLoRA fine-tuned Qwen2.5-1.5B-Instruct estimates heart-disease risk from a short text profile built from BRFSS survey answers (AUC 0.8409 on the 2015 test set; zero-shot 0.7605).
2. **Explanations.** Qwen2.5-3B-Instruct writes the key risk factors and recommendations for 100 test profiles in three settings: `base_llm` (no retrieval), `rag_baseline` (ChatCVD-style naive RAG) and `rag_improved` (hybrid search, re-ranking, strict citations).
3. **Verification.** A second model (Phi-3.5-mini-instruct) removes unsupported risk factors (two prompt versions, both reported).
4. **Checks.** Calibration (prior-shift correction), tests on later survey years (2017, 2019, 2021), subgroup recall by sex and age, and cost per answer.

## Main results

| Explanation metric (100 profiles) | base_llm | rag_baseline | rag_improved |
|---|---|---|---|
| Factor recall | 0.624 | 0.700 | 0.690 |
| Factor precision | 0.804 | 0.648 | 0.790 |
| Hallucinated factors per answer | 0.27 | 0.70 | 0.35 |
| Grounded recommendations | n/a | 0.602 | 0.683 |
| Seconds per answer | 6.3 | 11.6 | 9.2 |
| Prompt tokens per answer | 220 | 1,717 | 827 |

Verification on `rag_improved`: version 2 lowers hallucinated factors from 0.35 to 0.20 and raises precision from 0.79 to 0.86 (recall 0.690 to 0.669). Version 1 lowers recall to 0.229.

Honest summary: the improved RAG removes the extra invented factors of the naive RAG and adds a citation to every recommendation, but it does not improve factor recall over the model alone. The risk model's AUC equals the 0.84 reported by ChatCVD; it is not higher.

## Repository structure

```
notebooks/   Colab notebooks, one per experiment (see the table below)
results/     CSV and JSONL result files
figures/     Plots used in the paper
paper/       Paper (docx)
```

Run the notebooks in this order:

| Notebook | What it does |
|---|---|
| `Task1_Data_Prep.ipynb` | Cleans BRFSS 2015 and builds the text profiles and the train, validation and test splits |
| `Task2_FineTune.ipynb` | Zero-shot and QLoRA fine-tuned risk model, threshold choice, ROC |
| `Task2b_LoRA_vs_QLoRA.ipynb` | QLoRA against 16-bit LoRA (AUC, memory, time) |
| `Task3_RAG_Explain.ipynb` | Explanations in the three settings (base, naive RAG, improved RAG) |
| `Task3b_Rescore.ipynb` | Re-scores the saved answers with the corrected metrics |
| `Task5_Calibration.ipynb` | Calibration, prior-shift correction, Brier and ECE |
| `Task6_Verify.ipynb` | Verification step (prompt versions 1 and 2) |
| `Task8_Temporal_Validation.ipynb` | Tests on 2017, 2019 and 2021 |
| `Task10_Train_on_2021.ipynb` | Retrains the risk model on 2021 data and compares it with the 2015 model |

## Data

The data are **not** included in this repository. They are public:

- BRFSS 2015: https://www.cdc.gov/brfss/annual_data/annual_2015.html
- BRFSS 2017, 2019, 2021: https://www.cdc.gov/brfss/annual_data/annual_2017.html, https://www.cdc.gov/brfss/annual_data/annual_2019.html, https://www.cdc.gov/brfss/annual_data/annual_2021.html
- The 2015 experiments use a cleaned version of the BRFSS 2015 heart-disease-indicator file (253,680 adults): "Heart Disease Health Indicators Dataset" on Kaggle, which is derived from the CDC BRFSS 2015 survey: https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset

The label is a reported history of coronary heart disease or heart attack. The Stroke column is excluded. Survey weights are not used.

The guideline texts used for retrieval are three public pages: the WHO cardiovascular diseases fact sheet, CDC heart disease risk factors, and CDC physical activity for adults.

## Setup

- Google Colab with an NVIDIA T4 GPU (16 GB), Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, sentence-transformers, rank_bm25.
- Random seed: 42.
- Models: Qwen2.5-1.5B-Instruct (risk model), Qwen2.5-3B-Instruct (explanations), Phi-3.5-mini-instruct (verification), all-MiniLM-L6-v2 and BAAI/bge-small-en-v1.5 (embeddings), cross-encoder/ms-marco-MiniLM-L-6-v2 (re-ranking).
- Risk model training: QLoRA (4-bit NF4, double quantisation), LoRA rank 16, 1 epoch, learning rate 2e-4, batch size 8 with gradient accumulation 2, maximum length 320 tokens.

Do not commit access tokens (for example a Hugging Face token) to this repository.

## Base paper

This work compares itself with, and builds on the idea of, the following paper:

W. Lakhdhar, M. Arabi, A. Ibrahim, A. Arabi, and A. Serag, "ChatCVD: A retrieval-augmented chatbot for personalized cardiovascular risk assessment with a comparison of medical-specific and general-purpose LLMs," *AI*, vol. 6, no. 8, art. 163, Jul. 2025, doi: [10.3390/ai6080163](https://doi.org/10.3390/ai6080163).

## Limitations

- BRFSS is self-reported survey data, not clinical records. No wearable data are used.
- The guideline corpus has only three public-health pages, not clinical practice guidelines.
- Only 100 profiles, one explanation model and one seed.
- The hallucination metric and the verification prompt were adjusted after reading outputs.
- Recall at the same threshold is lower for women (0.388) than for men (0.642).

## Citation

If you use this work, please cite the paper: [add venue, year and link when available].

## License

[Choose a license, for example MIT for code. The BRFSS data have their own terms; see the CDC pages above.]

## Contact

[Name and e-mail]
