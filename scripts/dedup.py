import json
import os
import glob

def deduplicate_jsonl(input_dir, output_file):
    seen_texts = set()
    total_records = 0
    unique_records = 0
    skipped_files = 0
    
    # Get all jsonl files except the output file itself
    file_pattern = os.path.join(input_dir, "*.jsonl")
    all_files = glob.glob(file_pattern)
    
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for filepath in all_files:
            if os.path.abspath(filepath) == os.path.abspath(output_file):
                continue
            
            print(f"Processing: {os.path.basename(filepath)}")
            try:
                with open(filepath, 'r', encoding='utf-8') as in_f:
                    for line in in_f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        total_records += 1
                        try:
                            data = json.loads(line)
                            # Try to use 'text' field for deduplication, fallback to the entire line string
                            text_key = data.get('text', '')
                            if not text_key:
                                text_key = line
                                
                            if text_key not in seen_texts:
                                seen_texts.add(text_key)
                                out_f.write(line + '\n')
                                unique_records += 1
                        except json.JSONDecodeError:
                            # If it's not valid JSON, just deduplicate by the raw string
                            if line not in seen_texts:
                                seen_texts.add(line)
                                out_f.write(line + '\n')
                                unique_records += 1
            except Exception as e:
                print(f"Error reading {filepath}: {e}")
                skipped_files += 1

    print("-" * 30)
    print("Deduplication Complete!")
    print(f"Total files processed: {len(all_files) - skipped_files}")
    print(f"Total records read: {total_records}")
    print(f"Unique records saved: {unique_records}")
    print(f"Duplicates removed: {total_records - unique_records}")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    raw_dir = r"D:\Shaoyilei\Desktop\Workspace\code\BS\data\raw"
    out_path = os.path.join(raw_dir, "global_corpus_deduped.jsonl")
    deduplicate_jsonl(raw_dir, out_path)
