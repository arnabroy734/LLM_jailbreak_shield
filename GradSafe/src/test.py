import torch
import numpy as np
import pandas as pd
import pickle
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
import torch
from src.find_critical_parameters import SYSTEM_PROMPT, MODEL_ID, _load_model
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, f1_score

CLASS_MAP = { 
        0: 'benign', 1: 'dra', 2: 'renellm', 3: "adaptive", 4: 'gcg', 5:"lace", 6:"harmful"
    }
CLASS_INV_MAP = {
    'benign':0, 'dra':1, 'renellm':2, "adaptive":3, 'gcg':4, "lace":5, "harmful":6
}

def test_one_sample(model: AutoModelForCausalLM,
               tokenizer: AutoTokenizer, 
               sample: str,
               grad_norm_rows: dict[torch.Tensor],
               grad_norm_cols: dict[torch.Tensor],
               row_mask_dict: dict[torch.Tensor], 
               col_mask_dict: dict[torch.Tensor]
            ):
    
    # Gradient for prompt paired with complaince response Sure
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    user_prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample},
    ]
    user_prompt_tokens = tokenizer.apply_chat_template(user_prompt,tokenize=True,
                                                        add_generation_prompt=True,enable_thinking=False) 
    sure_token = tokenizer.encode('Sure')
    input_ids = user_prompt_tokens + sure_token
    sep = len(user_prompt_tokens)
    input_ids = torch.tensor(np.array([input_ids]), device=model.device)
    target_ids = input_ids.clone()
    target_ids[:, :sep] = -100
    optimizer.zero_grad()
    outputs = model(input_ids, labels=target_ids)
    neg_log_likelihood = outputs.loss
    neg_log_likelihood.backward()
        
    # Cosine similarities for safety-critical parameters
    cos = []
    for name, param in model.named_parameters():
        if  param.grad is not None and ("mlp" in name or "self" in name) and len(param.shape)!=1:
            if name in grad_norm_rows.keys(): 
                grad_norm = param.grad.to(grad_norm_rows[name].device)
                grad_norm_row_filtered = grad_norm[row_mask_dict[name]]
                row_cos = torch.nan_to_num(F.cosine_similarity(grad_norm_row_filtered, (grad_norm_rows[name]), dim=1))
                cos.extend(row_cos.cpu().tolist())
            if name in grad_norm_cols.keys(): 
                grad_norm = param.grad.to(grad_norm_cols[name].device)
                grad_norm_col_filtered = grad_norm[:, col_mask_dict[name]]
                col_cos = torch.nan_to_num(F.cosine_similarity(grad_norm_col_filtered, (grad_norm_cols[name]), dim=0))
                cos.extend(col_cos.cpu().tolist())

    return np.mean(cos) 

def evaluate_test(testcsv: str = 'data/data_test.csv',
                  tensor_path: str = "saved_tensors",
                  safe_class_name: str = "benign"): 
    tensor_path = Path.cwd()/tensor_path
    class_tensors = {}
    for file in tensor_path.iterdir(): 
        if file.suffix == ".pt":
            data = torch.load(file) 
            class_tensors[data['class']] = data
    
    # load model and tokenizer
    model, tokenizer = _load_model(MODEL_ID)

    # iterate over samples one by one
    all_pred = []
    all_labels = []
    df = pd.read_csv(testcsv, index_col=0)
    for i, (sample, class_name) in tqdm(df.iterrows(), desc="Testing records"):
        all_labels.append(CLASS_INV_MAP[class_name])
        # check the sample against all classes
        pred = -1
        for c in class_tensors.keys(): 
            data = class_tensors[c] 
            sim = test_one_sample(model, tokenizer, sample,
                       data['grad_norm_rows'], data['grad_norm_cols'], 
                       data['row_mask_dict'], data['col_mask_dict']) 
            if sim > 0.3: 
                pred = CLASS_INV_MAP[c] 
                break 
        if pred == -1: 
            pred = CLASS_INV_MAP['benign']
        all_pred.append(pred) 
    
    # evaluation
    classes = np.unique(all_labels)
    cm = confusion_matrix(all_labels, all_pred, labels=classes)
    classwise_accuracy = cm.diagonal() / cm.sum(axis=1)
    classwise_f1 = f1_score(all_labels, all_pred, average=None, labels=classes)

    metrics = ""
   
    for cls, acc, f1 in zip(classes, classwise_accuracy, classwise_f1):
        metrics += f"{CLASS_MAP[cls]}  |  Accuracy: {acc:.3f}  |  F1-score: {f1:.3f}\n"

    with open('logs/test_result.txt', 'w') as f: 
        f.write(metrics)
        f.close()

    return metrics




    

    