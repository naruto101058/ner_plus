import json

def parse_bio_to_json(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    results = []
    
    current_text = ""
    current_entities = []
    
    current_entity_text = ""
    current_entity_label = ""

    def save_current_entity():
        nonlocal current_entity_text, current_entity_label
        if current_entity_text:
            current_entities.append({
                "entity_text": current_entity_text,
                "entity_label": current_entity_label
            })
            current_entity_text = ""
            current_entity_label = ""

    def process_sentence():
        nonlocal current_text, current_entities
        save_current_entity()
        
        if current_text:
            if not current_entities:
                output_str = "没有找到任何实体"
            else:
                output_str = "".join(json.dumps(entity, ensure_ascii=False) for entity in current_entities)
                
            results.append({
                "instruction": '你是一个文本实体识别领域的专家，你需要从给定的句子中提取 地点; 人名; 地理实体; 组织 实体. 以 json 格式输出, 如 {"entity_text": "当归", "entity_label": "中药"} 注意: 1. 输出的每一行都必须是正确的 json 字符串. 2. 找不到任何实体时, 输出"没有找到任何实体" ',  
                "input": f"文本：{current_text}",
                "output": output_str
            })
        
        # Reset for next sentence
        current_text = ""
        current_entities = []

    for line in lines:
        line = line.strip()
        
        # Blank line indicates end of a sentence
        if not line:
            process_sentence()
            continue

        parts = line.split()
        if len(parts) < 2:
            continue
            
        char, tag = parts[0], parts[1]
        current_text += char

        if tag.startswith('B-'):
            save_current_entity()
            current_entity_text = char
            current_entity_label = tag[2:]
        elif tag.startswith('I-'):
            if current_entity_text and tag[2:] == current_entity_label:
                current_entity_text += char
            else:
                # If I- appears without B- or label mismatch, treat it as a continuation anyway
                current_entity_text += char
                current_entity_label = tag[2:] if not current_entity_label else current_entity_label
        else: # O tag
            save_current_entity()

    # Process the last sentence in case file doesn't end with a blank line
    process_sentence()

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"Processed {len(results)} entity records and saved to {output_path}")

if __name__ == "__main__":
    input_paths = ["/root/ner_plus/data/medical.train", "/root/ner_plus/data/medical.dev","/root/ner_plus/data/medical.test"]
    output_files = ["/root/ner_plus/data/medical_train.jsonl", "/root/ner_plus/data/medical_dev.jsonl", "/root/ner_plus/data/medical_test.jsonl"]
    for input_path, output_file in zip(input_paths, output_files):
        parse_bio_to_json(input_path, output_file)
        
