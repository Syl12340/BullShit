import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_aux_labels_logic():
    # Simulate the logic from train_elf.py ELFTokensDataset.__getitem__
    from train_elf import STYLE_TO_ID, UNKNOWN_STYLE_ID
    
    assert STYLE_TO_ID.get("商业黑话", UNKNOWN_STYLE_ID) == 1
    assert STYLE_TO_ID.get("平台黑话式一本正经", UNKNOWN_STYLE_ID) == 1
    assert STYLE_TO_ID.get("微博热评式短梗", UNKNOWN_STYLE_ID) == 4
    
    def get_source_id(source: str) -> int:
        source_id = -100
        if source:
            if "variant" in source: source_id = 1
            elif "logic" in source: source_id = 2
            elif "absurd" in source: source_id = 3
            else: source_id = 0
        return source_id

    assert get_source_id("generated_style_variant") == 1
    assert get_source_id("generated_logic") == 2
    assert get_source_id("generated_absurd") == 3
    assert get_source_id("raw_jsonl:hello") == 0
