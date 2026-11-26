"""Unit tests for WTPTextSplitter."""

from unittest.mock import MagicMock, patch

import pytest

from langchain_text_splitters.wtp import WTPTextSplitter, _load_sat_model


def test_wtp_text_splitter_basic() -> None:
    """Test basic sentence splitting and chunk merging."""
    mock_model = MagicMock()
    mock_model.split.return_value = [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]

    splitter = WTPTextSplitter(
        model_name_or_model=mock_model,
        chunk_size=35,
        chunk_overlap=0,
    )

    output = splitter.split_text("First sentence. Second sentence. Third sentence.")

    # "First sentence. Second sentence." is 31 chars (<= 35)
    # "Third sentence." is 15 chars (starts next chunk)
    assert output == [
        "First sentence. Second sentence.",
        "Third sentence.",
    ]
    mock_model.split.assert_called_once_with(
        "First sentence. Second sentence. Third sentence."
    )


def test_wtp_text_splitter_empty() -> None:
    """Test that empty string or whitespace returns an empty list."""
    mock_model = MagicMock()
    splitter = WTPTextSplitter(model_name_or_model=mock_model)

    assert splitter.split_text("") == []
    assert splitter.split_text("   \n\t  ") == []
    mock_model.split.assert_not_called()


def test_wtp_text_splitter_strip_whitespace() -> None:
    """Test strip_whitespace parameter."""
    mock_model = MagicMock()
    mock_model.split.return_value = ["  Sentence one.  ", "  Sentence two.  "]

    # With strip_whitespace=True (default)
    splitter = WTPTextSplitter(
        model_name_or_model=mock_model,
        strip_whitespace=True,
        chunk_size=100,
        chunk_overlap=0,
    )
    assert splitter.split_text("Some text") == ["Sentence one. Sentence two."]

    # With strip_whitespace=False
    mock_model.split.return_value = [" Sentence one. ", " Sentence two. "]
    splitter_no_strip = WTPTextSplitter(
        model_name_or_model=mock_model,
        strip_whitespace=False,
        chunk_size=100,
        chunk_overlap=0,
    )
    assert splitter_no_strip.split_text("Some text") == [
        " Sentence one.   Sentence two. "
    ]


def test_wtp_missing_dependency_raises_error() -> None:
    """Test that helpful ImportError is raised if package is not installed."""
    with patch.dict("sys.modules", {"wtpsplit": None, "wtpsplit_lite": None}):
        with pytest.raises(ImportError) as exc_info:
            _load_sat_model("sat-3l-sm")

        assert "wtpsplit is not installed" in str(exc_info.value)
        assert "pip install wtpsplit-lite" in str(exc_info.value)
