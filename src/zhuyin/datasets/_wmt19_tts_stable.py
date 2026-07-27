"""Stable Codec quantizer presets and WMT19 store identities."""

from __future__ import annotations

from zhuyin._compat import StrEnum


class StableQuantizer(StrEnum):
    """Supported Stable Codec posthoc quantizer presets."""

    FSQ_1X46656_400BPS = "1x46656_400bps"
    FSQ_2X15625_700BPS = "2x15625_700bps"
    FSQ_4X729_1000BPS = "4x729_1000bps"

    @property
    def codebook_sizes(self) -> tuple[int, ...]:
        """Return the codebook contract stored for this quantizer."""

        return _CODEBOOK_SIZES[self]


_CODEBOOK_SIZES = {
    StableQuantizer.FSQ_1X46656_400BPS: (46_656,),
    StableQuantizer.FSQ_2X15625_700BPS: (15_625, 15_625),
    StableQuantizer.FSQ_4X729_1000BPS: (729, 729, 729, 729),
}


DEFAULT_STABLE_QUANTIZER = StableQuantizer.FSQ_1X46656_400BPS


def store_dir(
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> str:
    """Return the standard store directory for one Stable quantizer preset."""

    return f"stable-{StableQuantizer(quantizer).value}"


__all__ = ["DEFAULT_STABLE_QUANTIZER", "StableQuantizer", "store_dir"]
