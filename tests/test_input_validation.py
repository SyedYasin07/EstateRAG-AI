"""
Unit tests for input validation and dataset loader error handling.
"""

import pytest
from app.retrieval.query_parser import QueryParser
from app.data.dataset_loader import DatasetLoader


def test_query_parser_empty_and_whitespace():
    parsed_empty = QueryParser.parse("")
    assert parsed_empty.raw_query == ""
    assert parsed_empty.bedrooms is None
    assert parsed_empty.max_price_lakhs is None

    parsed_spaces = QueryParser.parse("   ")
    assert parsed_spaces.city is None


def test_query_parser_invalid_type():
    with pytest.raises(ValueError, match="Query must be a string"):
        QueryParser.parse(None)  # type: ignore[arg-type]


def test_dataset_loader_missing_file():
    loader = DatasetLoader("data/non_existent_file.csv")
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_dataset_loader_unsupported_extension(tmp_path):
    bad_file = tmp_path / "properties.txt"
    bad_file.write_text("dummy", encoding="utf-8")
    loader = DatasetLoader(str(bad_file))
    with pytest.raises(ValueError, match="Unsupported file format"):
        loader.load_data()


def test_dataset_loader_empty_csv(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("property_id,title,city,price_lakhs\n", encoding="utf-8")
    loader = DatasetLoader(str(empty_csv))
    properties = loader.load_data()
    assert properties == []
