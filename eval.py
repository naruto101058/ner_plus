import os
import json
import re
from collections import defaultdict
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, BitsAndBytesConfig, GenerationConfig
import torch
from peft import LoraConfig,get_peft_model,PeftModel
import swanlab
from tqdm import tqdm

test_jsonl = "/root/ner_plus/data/medical_test.jsonl"
test_dataset = load_dataset("json", data_files=test_jsonl,split="train")

model_name = "./model/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_name,trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name,trust_remote_code=True)
p_model = PeftModel.from_pretrained(model, model_id="output/Qwen3-NER/checkpoint-658").to("cuda")


def predict_batch(messages_list, model, tokenizer):
    device = next(model.parameters()).device
    model.eval()

    # 对一批 messages 分别应用 template
    texts = [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        for msgs in messages_list
    ]
    
    # 批量 tokenize，需要设置 padding
    tokenizer.padding_side = "left" # 对于 decoder-only 模型，生成时必须左侧 padding
    model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            pad_token_id=tokenizer.pad_token_id
        )

    # 截取新生成的部分
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return responses

def extract_entities(text):
    """
    从模型生成的连续 JSON 字符串中提取实体。
    例如把 '{"entity_text": "南京", "entity_label": "地理实体"}{"entity_text": "陈梦龙", "entity_label": "人名"}'
    提取成 set: {("南京", "地理实体"), ("陈梦龙", "人名")}
    """
    entities = set()
    if "没有找到任何实体" in text:
        return entities
        
    # 用正则提取所有独立的大括号 {} 内容
    matches = re.findall(r'\{[^{}]+\}', text)
    for match in matches:
        try:
            # 解析 json
            entity_dict = json.loads(match)
            e_text = entity_dict.get("entity_text", "").strip()
            e_label = entity_dict.get("entity_label", "").strip()
            if e_text and e_label:
                entities.add((e_text, e_label))
        except json.JSONDecodeError:
            # 如果模型生成的 json 格式不正确，则跳过
            continue
    return entities

# 用于统计各个类别的 TP, FP, FN
metrics = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})
overall_metrics = {"TP": 0, "FP": 0, "FN": 0}

test_text_list = []
batch_size = 64  # 批量大小，你可以根据显存大小(V100 32G通常可以开到16甚至32)进行调整
batch_messages = []
batch_ground_truths = []
batch_samples = []

# 这里引入 tqdm 显示进度条
from tqdm import tqdm

for sample in tqdm(test_dataset):
    instruction = sample["instruction"]
    input_value = sample["input"]
    ground_truth_output = sample["output"]

    messages = [
        {"role": "system", "content": f"{instruction}"},
        {"role": "user", "content": f"{input_value}"},
    ]
    
    batch_messages.append(messages)
    batch_ground_truths.append(ground_truth_output)
    batch_samples.append(sample)
    
    if len(batch_messages) == batch_size or sample == test_dataset[-1]:
        # 进行批量推理
        responses = predict_batch(batch_messages, p_model, tokenizer)
        
        for i, response in enumerate(responses):
            gt_output = batch_ground_truths[i]
            msgs = batch_messages[i]
            
            # ==== 开始进行指标统计 ====
            # print(f"Ground Truth: {gt_output}")
            # print(f"Predicted: {response}")
            # print("-" * 50)
            
            true_entities = extract_entities(gt_output)
            pred_entities = extract_entities(response)
            
            # 统计 TP, FP, FN
            for e_text, e_label in pred_entities:
                if (e_text, e_label) in true_entities:
                    metrics[e_label]["TP"] += 1
                    overall_metrics["TP"] += 1
                else:
                    metrics[e_label]["FP"] += 1
                    overall_metrics["FP"] += 1
                    
            for e_text, e_label in true_entities:
                if (e_text, e_label) not in pred_entities:
                    metrics[e_label]["FN"] += 1
                    overall_metrics["FN"] += 1
            # ==== 统计结束 ====

            msgs.append({"role": "assistant", "content": f"{response}"})
            result_text = f"{msgs[0]}\n\n{msgs[1]}\n\n{msgs[2]}"
            test_text_list.append(swanlab.Text(result_text, caption=response))
            
        # 清空 batch，准备下一轮
        batch_messages = []
        batch_ground_truths = []
        batch_samples = []

# 打印评测指标
print("\n" + "="*40)
print("              EVALUATION METRICS")
print("="*40)

def calculate_prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

# 打印每个类别的指标
for label, m in metrics.items():
    p, r, f1 = calculate_prf(m["TP"], m["FP"], m["FN"])
    print(f"【{label}】 Precision: {p:.4f} | Recall: {r:.4f} | F1-Score: {f1:.4f}")

# 打印总体指标 (Micro-F1)
p_all, r_all, f1_all = calculate_prf(overall_metrics["TP"], overall_metrics["FP"], overall_metrics["FN"])
print("-" * 40)
print(f"【Overall(Micro)】 Precision: {p_all:.4f} | Recall: {r_all:.4f} | F1-Score: {f1_all:.4f}")
print("="*40 + "\n")

# swanlab.log({"Prediction": test_text_list})
# swanlab.finish()