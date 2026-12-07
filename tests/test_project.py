from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASS_NAMES
from tesla_analysis import clean_columns

def test_class_list_has_eleven_unique_classes():
    assert len(CLASS_NAMES) == 11
    assert len(set(CLASS_NAMES)) == 11

def test_clean_columns_strips_spaces_and_removes_unnamed():
    import pandas as pd
    df = pd.DataFrame({" Year ": [2022], "Unnamed: 16": ["x"]})
    cleaned = clean_columns(df)
    assert list(cleaned.columns) == ["Year"]
