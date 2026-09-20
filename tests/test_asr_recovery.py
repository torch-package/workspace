from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import MagicMock

import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets import asr_recovery


def _text(value: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: value},
        meta={TextMeta.LANG: language},
    )


def _audio(*, glm4: bool) -> AudioItem:
    if glm4:
        codes = torch.zeros(3, 1, dtype=torch.long)
        return AudioItem(views={AudioView.GLM4: codes}, meta={})
    return AudioItem(
        views={
            AudioView.BICODEC: {
                "semantic": torch.zeros(3, 8, dtype=torch.long),
                "global": torch.zeros(8, 1, dtype=torch.long),
            }
        },
        meta={},
    )


class AsrRecoverySealTests(unittest.TestCase):
    def test_joined_sample_exposes_default_hyp(self) -> None:
        keep = {
            "schema": asr_recovery._KEEP_SCHEMA,
            "index": 2,
            "sample_k": 1,
            "source_ref": "hello world",
            "target_ref": "你好世界",
            "asr_hyp": "hello word",
        }
        glm4_row: Sample = {
            (Role.SOURCE, Modality.AUDIO): _audio(glm4=True),
            (Role.SOURCE, Modality.TEXT): _text("hello world", Lang.EN),
            (Role.TARGET, Modality.TEXT): _text("你好世界", Lang.ZH),
        }
        bicodec_row: Sample = {
            (Role.SOURCE, Modality.AUDIO): _audio(glm4=False),
            (Role.SOURCE, Modality.TEXT): _text("hello world", Lang.EN),
            (Role.TARGET, Modality.TEXT): _text("你好世界", Lang.ZH),
        }
        glm4 = MagicMock()
        bicodec = MagicMock()
        glm4.__len__.return_value = 4
        bicodec.__len__.return_value = 4
        glm4.__getitem__.side_effect = lambda index: glm4_row if index == 2 else glm4_row
        bicodec.__getitem__.side_effect = lambda index: bicodec_row if index == 2 else bicodec_row

        dataset = asr_recovery._JoinedCoVoST2AsrRecovery(
            keeps=[keep],
            glm4=glm4,
            bicodec=bicodec,
            source_lang=Lang.EN,
            target_lang=Lang.ZH,
            revision="test-rev",
            seal_dir=Path("/tmp/asr-recovery-test"),
        )
        sample = dataset[0]
        self.assertEqual(
            cast("TextItem", sample[(Role.SOURCE, Modality.TEXT)]).text(), "hello world"
        )
        self.assertEqual(
            cast("TextItem", sample[(Role.DEFAULT, Modality.TEXT)]).text(), "hello word"
        )
        self.assertEqual(cast("TextItem", sample[(Role.TARGET, Modality.TEXT)]).text(), "你好世界")
        audio = cast(AudioItem, sample[(Role.SOURCE, Modality.AUDIO)])
        self.assertIn(AudioView.GLM4, audio.views)
        self.assertEqual(dataset.sample_id(0), "asr-recovery:test-rev:2:1")
        dataset.close()

    def test_lang_accepts_zh_cn_alias(self) -> None:
        self.assertEqual(asr_recovery._lang("zh-CN"), Lang.ZH)
        self.assertEqual(asr_recovery._lang("en"), Lang.EN)
        self.assertEqual(asr_recovery._lang(Lang.ZH), Lang.ZH)

    def test_load_keeps_rejects_bad_schema(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "keep.jsonl"
            path.write_text(json.dumps({"schema": "nope", "index": 0}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                asr_recovery._load_keeps(path)


if __name__ == "__main__":
    unittest.main()
