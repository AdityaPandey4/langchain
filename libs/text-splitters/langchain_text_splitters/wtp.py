"""wtpsplit (Segment Anything in Text) text splitter."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from langchain_text_splitters.base import TextSplitter

if TYPE_CHECKING:
    from wtpsplit import (  # type: ignore[import-not-found, import-untyped, unused-ignore]
        SaT,
    )


class WTPTextSplitter(TextSplitter):
    """Splitting text using the wtpsplit (Segment Anything in Text) package.

    To use, you must have the ``wtpsplit`` or ``wtpsplit-lite`` package installed:
    .. code-block:: bash

        pip install wtpsplit-lite
        # or for the full PyTorch version:
        pip install wtpsplit
    """

    def __init__(
        self,
        model_name_or_model: str | SaT = "sat-3l-sm",
        separator: str = " ",
        *,
        model_kwargs: dict[str, Any] | None = None,
        strip_whitespace: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the WTPTextSplitter.

        Args:
            model_name_or_model: The SaT model name (e.g. 'sat-3l-sm',
                'sat-12l-sm') or an already instantiated SaT instance.
            separator: The separator to use when merging sentences into chunks.
                Defaults to a single space " ".
            model_kwargs: Keyword arguments to pass to the SaT constructor
                when `model_name_or_model` is a model name string.
            strip_whitespace: Whether to strip whitespace from split sentences.
            **kwargs: Additional arguments passed to base `TextSplitter`
                (e.g., chunk_size, chunk_overlap).
        """
        super().__init__(strip_whitespace=strip_whitespace, **kwargs)
        self._separator = separator
        self._strip_whitespace = strip_whitespace
        self._model = _load_sat_model(model_name_or_model, model_kwargs)

    @override
    def split_text(self, text: str) -> list[str]:
        if not text.strip():
            return []

        splits = self._model.split(text)
        if self._strip_whitespace:
            splits = [s.strip() for s in splits if s.strip()]

        return self._merge_splits(splits, self._separator)


def _load_sat_model(
    model_name_or_model: str | SaT,
    model_kwargs: dict[str, Any] | None = None,
) -> SaT:
    """Helper function to load the SaT model with clean error handling."""
    if not isinstance(model_name_or_model, str):
        return model_name_or_model

    try:
        try:
            wtp_module = import_module("wtpsplit_lite")
        except ImportError:
            wtp_module = import_module("wtpsplit")
    except ImportError as err:
        msg = (
            "wtpsplit is not installed. Please install it with "
            "`pip install wtpsplit-lite` or `pip install wtpsplit`."
        )
        raise ImportError(msg) from err

    sat_cls = wtp_module.SaT
    kwargs = model_kwargs or {}
    return cast("SaT", sat_cls(model_name_or_model, **kwargs))
