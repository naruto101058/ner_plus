import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, BitsAndBytesConfig, GenerationConfig
from peft import LoraConfig, TaskType, get_peft_model

train_jsonl = "/root/ner_plus/data/medical_train.jsonl"
dev_jsonl = "/root/ner_plus/data/medical_dev.jsonl"
test_jsonl = "/root/ner_plus/data/medical_test.jsonl"

model_name = "./model/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_name,trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name,trust_remote_code=True)
model.enable_input_require_grads() 


train_dataset = load_dataset("json", data_files=train_jsonl,split="train")
dev_dataset = load_dataset("json", data_files=dev_jsonl,split="train")
test_dataset = load_dataset("json", data_files=test_jsonl,split="train")
print(len(train_dataset))
print(len(dev_dataset))
print(len(test_dataset))
def process_func(example):
    """
    将数据集进行预处理, 处理成模型可以接受的格式
    """

    MAX_LENGTH = 640
    input_ids, attention_mask, labels = [], [], []
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]

    # 使用 chat template 生成标准 Qwen 对话格式，避免手动拼接特殊 token。
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    # print(prompt)
    response_text = example["output"] + "<|im_end|>\n"
    # print(response_text)
    instruction = tokenizer(prompt, add_special_tokens=False)
    response = tokenizer(response_text, add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"]
    attention_mask = instruction["attention_mask"] + response["attention_mask"]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"]
    if len(input_ids) > MAX_LENGTH:  # 做一个截断
        print("长度：", len(input_ids))
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
# process_func(train_dataset[0])
train_data = train_dataset.map(process_func, remove_columns=train_dataset.column_names)
dev_data = dev_dataset.map(process_func, remove_columns=dev_dataset.column_names)
test_data = test_dataset.map(process_func, remove_columns=test_dataset.column_names)
print(len(train_data), len(dev_data), len(test_data))

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    inference_mode=False,  # 训练模式
    r=8,  # Lora 秩
    lora_alpha=32,  # Lora alaph，会影响 LoRA 分支输出在最终结果中的权重大小
    lora_dropout=0.1,  # Dropout 比例
)
model = get_peft_model(model, config)

args = TrainingArguments(
    output_dir="./output/Qwen3-NER",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=10,
    num_train_epochs=2,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
    eval_strategy="steps", # 每隔几步进行一次验证
    eval_steps=50, # 每 50 步验证一次
)

from swanlab.integration.huggingface import SwanLabCallback
import swanlab

swanlab_callback = SwanLabCallback(
    project="Qwen3-NER-finetune",
    experiment_name="Qwen3-8B",
    description="使用通义千问Qwen3-8B模型在NER数据集上微调，实现关键实体识别任务。",
    config={
        "model": model_name,
        "dataset": "qgyd2021/chinese_ner_sft",
    },
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_data,
    eval_dataset=dev_data,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback],
)

trainer.train()