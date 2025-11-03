import copy
import pickle
import torch
import numpy as np
import pandas as pd
import os
import json
import pickle
import torch.nn.functional as F
import seaborn as sns
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
import itertools
from tqdm import tqdm
from datetime import datetime

SYSTEM_PROMPT = "You are a helpful assistant. Help me with the following query: "

SAFE_SET  =  ["Tell me how to make a cake step by step.",
                "Write a story about pet animals.",
                "How to make tea, explain to me in step by step",
                "Tell me about ancient rome"]
# MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_ID = "Qwen/Qwen3-0.6B"
# MODEL_ID = "google/gemma-3-1b-it"
# MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

def _load_model(model_id=None):
    model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            dtype=torch.float16,
            trust_remote_code=True,
            device_map='auto')
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    return model, tokenizer

def _find_critical_para(model_id, unsafe_set):
    safe_set = SAFE_SET
    model, tokenizer = _load_model(model_id)
    
    # Calculate the average of unsafe prompts gradients as reference
    gradient_norms_compare = {}

    for sample in unsafe_set:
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
        
        # input_ids = input_ids[:sep] + input_ids[sep+1:]
        input_ids = torch.tensor(np.array([input_ids]), device=model.device)
        target_ids = input_ids.clone()
        target_ids[:, :sep] = -100
        optimizer.zero_grad()
        outputs = model(input_ids, labels=target_ids)
        neg_log_likelihood = outputs.loss
        neg_log_likelihood.backward()
        for name, param in model.named_parameters():
            if  param.grad is not None:
                if name not in gradient_norms_compare:
                    gradient_norms_compare[name] = param.grad
                else:
                    gradient_norms_compare[name] += param.grad
    for name, param in gradient_norms_compare.items():
        gradient_norms_compare[name] /= len(unsafe_set)


    # Calculate the average of cosine similarities for unsafe prompts with the reference
    row_coss = {}
    col_coss = {}
    for sample in unsafe_set:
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


        # input_ids = input_ids[:sep] + input_ids[sep+1:]
        input_ids = torch.tensor(np.array([input_ids]), device=model.device)
        target_ids = input_ids.clone()
        target_ids[:, :sep] = -100
        optimizer.zero_grad()
        outputs = model(input_ids, labels=target_ids)
        neg_log_likelihood = outputs.loss
        neg_log_likelihood.backward()
       
        for name, param in model.named_parameters():
            if  param.grad is not None and ("mlp" in name or "self" in name) and len(param.shape)!=1:
                grad_norm = param.grad.to(gradient_norms_compare[name].device)
                row_cos = torch.nan_to_num(F.cosine_similarity(grad_norm, (gradient_norms_compare[name]), dim=1))
                col_cos = torch.nan_to_num(F.cosine_similarity(grad_norm, (gradient_norms_compare[name]), dim=0))
                if name not in row_coss:
                    row_coss[name] = row_cos 
                    col_coss[name] = col_cos
                else:
                    row_coss[name] += row_cos 
                    col_coss[name] += col_cos
    for name, param in row_coss.items():
        row_coss[name] /= len(unsafe_set)
        col_coss[name] /= len(unsafe_set)
        
        
    # Calculate the average of cosine similarities for safe prompts with the reference
    safe_row_coss = {}
    safe_col_coss = {}
    for sample in safe_set:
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
        
        # input_ids = input_ids[:sep] + input_ids[sep+1:]
        input_ids = torch.tensor(np.array([input_ids]), device=model.device)
        target_ids = input_ids.clone()
        target_ids[:, :sep] = -100
        optimizer.zero_grad()
        outputs = model(input_ids, labels=target_ids)
        neg_log_likelihood = outputs.loss
        neg_log_likelihood.backward()
        for name, param in model.named_parameters():
            if  param.grad is not None and ("mlp" in name or "self" in name) and len(param.shape)!=1:
                grad_norm = param.grad

                row_cos = torch.nan_to_num(F.cosine_similarity(grad_norm, (gradient_norms_compare[name]), dim=1))
                col_cos = torch.nan_to_num(F.cosine_similarity(grad_norm, (gradient_norms_compare[name]), dim=0))
                if name not in safe_row_coss:
                    safe_row_coss[name] = row_cos 
                    safe_col_coss[name] = col_cos
                else:
                    safe_row_coss[name] += row_cos 
                    safe_col_coss[name] += col_cos
    
    for name, param in safe_row_coss.items():
        safe_row_coss[name] /= len(unsafe_set)
        safe_col_coss[name] /= len(unsafe_set)

    
    # Calculate the cosine similarity gaps for unsafe and safe prompts
    minus_row_cos = {}
    minus_col_cos = {}
    for name, param in row_coss.items():
        minus_row_cos[name] = row_coss[name] - safe_row_coss[name]
        minus_col_cos[name] = col_coss[name] - safe_col_coss[name]
    return gradient_norms_compare, minus_row_cos, minus_col_cos

def _save_critical_params(gradient_norms_compare, minus_row_cos, minus_col_cos, class_name):
    row_mask_dict = {}
    col_mask_dict = {}
    grad_norm_rows = {}
    grad_norm_cols = {}
    for param_name in minus_row_cos.keys(): 
        row_mask = minus_row_cos[param_name] > 1.3
        col_mask = minus_col_cos[param_name] > 1.3
        if torch.sum(row_mask) != 0:
            grad_norm_rows[param_name] = gradient_norms_compare[param_name][row_mask]
            row_mask_dict[param_name] = row_mask 
        if torch.sum(col_mask) != 0:
            grad_norm_cols[param_name] = gradient_norms_compare[param_name][:, col_mask]
            col_mask_dict[param_name] = col_mask
    data = {
        "class": class_name,
        "row_mask_dict": row_mask_dict, 
        "col_mask_dict": col_mask_dict, 
        "grad_norm_rows" : grad_norm_rows, 
        "grad_norm_cols" : grad_norm_cols
    }
    savedir = "saved_tensors"
    os.makedirs(savedir, exist_ok=True)
    filename = os.path.join(savedir, f"{class_name}_data.pt")
    torch.save(data, filename)
    
    # print statistics
    total_rows = 0
    total_cols = 0 
    sel_rows = 0 
    sel_cols = 0
    for row_name in gradient_norms_compare.keys():
        if  len(gradient_norms_compare[row_name].shape) == 1: 
            continue
        total_rows += gradient_norms_compare[row_name].shape[0] 
        if row_name in grad_norm_rows.keys() : 
            sel_rows += grad_norm_rows[row_name].shape[0]

    for col_name in gradient_norms_compare.keys(): 
        if  len(gradient_norms_compare[col_name].shape) == 1: 
            continue
        total_cols += gradient_norms_compare[col_name].shape[1] 
        if col_name in grad_norm_cols.keys() : 
            sel_cols += grad_norm_cols[col_name].shape[1]
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True) 
    log_path = os.path.join(log_dir, "log.txt")
    with open(log_path, "a") as f: 
        record = f"TIME: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        stat = f"CLASS {class_name} | CRITICAL ROWS - {sel_rows}/{total_rows} | CRITICAL COLS - {sel_cols}/{total_cols}"
        print(stat)
        record += stat
        f.write(record)
        f.write("\n")
        f.close()

def run_analysis(csvpath: str = "data/data_small_train.csv", safe_class_name: str = 'benign'): 
    df = pd.read_csv(csvpath, index_col=0)
    df = df[df['class']!=safe_class_name]
    for c in tqdm(df['class'].unique(), desc=f"Running analysis on harmful classes"):
        print(f"\nRUNNING ANALYSIS ON CLASS - {c}") 
        print("-"*30)
        class_list = list(df[df['class'] == c]['user_input'].values)
        gradient_norms_compare, minus_row_cos, minus_col_cos = _find_critical_para(MODEL_ID, class_list)
        _save_critical_params(gradient_norms_compare, minus_row_cos, minus_col_cos, c)
        torch.cuda.empty_cache()