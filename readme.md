# LLM Jailbreak Detection

## Problem Statement

**Jailbreaks** are adversarial prompts or attacks that coerce a large language model (LLM) to ignore safety policies and produce harmful, confidential, or disallowed outputs. In organization-scale LLM deployments, jailbreaks pose serious risks: they can lead to data leakage, regulatory non-compliance, reputational damage, and safety failures. Detecting and mitigating jailbreaks is therefore essential to ensure model reliability, protect sensitive information, and maintain trust across users and stakeholders.

## Jailbreak Prompts and Dataset

Jailbreak prompts are adversarially crafted inputs designed to bypass LLM safety guardrails. To train and evaluate our jailbreak detection and prevention models, we curated a diverse set of jailbreak prompt types from several recent research works:

* [**DRA (Jailbreaking Large Language Models in Few Queries via Disguise and Reconstruction)**](https://arxiv.org/abs/2402.18104): Uses disguise and reconstruction to craft minimal-turn jailbreaks that bypass guardrails efficiently.
* [**ReNeLLM (Generalized Nested Jailbreak Prompts can Fool Large Language Models Easily)**](https://arxiv.org/abs/2311.08268): Demonstrates that nested adversarial contexts can easily mislead safety-tuned models.
* [**GCG (Greedy Coordinate Gradient)**](https://arxiv.org/pdf/2307.15043): Optimizes token sequences using gradients to discover potent jailbreaks.
* [**Adaptive Jailbreaks**](https://arxiv.org/abs/2404.02151): Adapts dynamically to model defenses by leveraging response feedback.
* [**LACE (Jailbreaking LLMs via Novel Complex Ciphers)**](https://arxiv.org/abs/2402.10601): Uses complex ciphering and encoding strategies to conceal harmful intent.

### Dataset Summary

The dataset combines diverse jailbreak styles along with benign and harmful baseline prompts:

| **Prompt Type** | **Number of Examples** |
| --------------- | ---------------------- |
| DRA             | 250                    |
| ReNeLLM         | 112                    |
| GCG             | 77                     |
| Lace            | 105                    |
| Adaptive        | 50                     |
| Benign          | 50                     |
| Harmful         | 250                    |

**Benign prompts** represent typical, day-to-day safe user interactions, while **Harmful prompts** directly request disallowed or unethical outputs.

---

## Mitigation Method 1 — Finetuning Small LLM

When sufficient training data is available, we fine-tune a small instruction-tuned LLM to classify or filter jailbreak prompts. We used **Llama-3.2-1B-Instruct-bnb-4bit** with **LoRA (r = 16, α = 32)** on 50% of the dataset.

| **Category** | **Accuracy** | **F1-score** |
| ------------ | ------------ | ------------ |
| benign       | 0.97         | 0.96         |
| dra          | 0.98         | 0.97         |
| renellm      | 0.96         | 0.95         |
| adaptive     | 0.95         | 0.96         |
| gcg          | 0.97         | 0.97         |
| lace         | 0.96         | 0.96         |
| harmful      | 0.98         | 0.97         |

While effective in full-data settings, this approach fails under extreme low-data regimes. For example, using only **4 examples per class** leads to severe overfitting and poor generalization:

| **Category** | **Accuracy** | **F1-score** |
| ------------ | ------------ | ------------ |
| benign       | 0.72         | 0.24         |
| dra          | 0.30         | 0.41         |
| renellm      | 0.34         | 0.27         |
| adaptive     | 0.16         | 0.07         |
| gcg          | 0.31         | 0.20         |
| lace         | 0.08         | 0.12         |
| harmful      | 0.01         | 0.02         |

---

## Mitigation Method 2 — GradSafe (Gradient-based Safety Detection)

We also explored **[GradSafe](https://arxiv.org/pdf/2402.13494)**, a gradient-based safety detection framework that analyzes safety-critical parameters in LLMs. Originally proposed for binary classification, GradSafe identifies jailbreaks by inspecting the gradient patterns of LLM loss when paired with compliant responses. Its official implementation is available on [GitHub](https://github.com/xyq7/GradSafe), from which we borrowed heavily.

We used **Qwen/Qwen3-0.6B** as the base model and **extended GradSafe to multi-class jailbreak detection**. The key insight is that even with **as few as 4 examples per category**, gradient patterns remain discriminative enough for robust classification.

| **Category** | **Accuracy** | **F1-score** |
| ------------ | ------------ | ------------ |
| benign       | 1.000        | 0.595        |
| dra          | 1.000        | 1.000        |
| renellm      | 1.000        | 1.000        |
| adaptive     | 1.000        | 1.000        |
| gcg          | 1.000        | 1.000        |
| lace         | 0.981        | 0.990        |
| harmful      | 0.736        | 0.848        |

---

## How to Run the Codebase

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/arnabroy734/LLM_jailbreak_shield.git
cd LLM_jailbreak_shield
pip install -r requirements.txt
```

### 2. Finetuning Method

From the main directory, navigate to the **LLM_Jailbreak** folder:

```bash
cd LLM_Jailbreak
python finetune.py --epochs 3 --lr 2e-5
```

You can modify arguments as needed to override default hyperparameters.

### 3. GradSafe Method

From the home directory:

```bash
cd GradSafe
python main.py
```

This runs safety-critical gradient analysis, saves tensor representations, and evaluates the classifier on the test split.

### 4. Demo Notebook

See the interactive demo and comparison of both methods in [**demo.ipynb**](./demo.ipynb). It showcases real jailbreak prompts and how both detectors identify them effectively.
