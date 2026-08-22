"""Load Qwen3-TTS through AnyTrain and vLLM-Omni as a real Python entrypoint."""

from __future__ import annotations

import faulthandler
import importlib.metadata
import os
import sys
import time
import traceback


def main() -> None:
    model = os.environ["QWEN_VLLM_OMNI_MODEL"]
    revision = os.environ["QWEN_VLLM_OMNI_REVISION"]
    print(f"sys.executable={sys.executable}", flush=True)
    for package in ("torch", "vllm", "vllm-omni", "transformers", "setuptools", "anytrain"):
        try:
            print(f"{package}={importlib.metadata.version(package)}", flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(f"{package}=missing", flush=True)

    faulthandler.dump_traceback_later(60, repeat=True)
    started = time.monotonic()
    try:
        import_started = time.monotonic()
        importlib.import_module("vllm_omni")

        print(
            f"vllm_omni_import_seconds={time.monotonic() - import_started:.2f}",
            flush=True,
        )
        from anytrain.tts import TTSInferenceConfig, TTSTransformerEngine
        from anytrain.tts.qwen import QwenCustomVoiceTTS

        print("imports=ok", flush=True)
        engine = QwenCustomVoiceTTS.from_pretrained(
            model,
            revision=revision,
            speaker="Vivian",
            language="English",
            inference=TTSInferenceConfig(
                transformer_engine=TTSTransformerEngine.VLLM_OMNI,
                max_concurrency=4,
            ),
            omni_kwargs={
                "gpu_memory_utilization": 0.45,
                "revision": revision,
            },
            local_files_only=False,
        )
        print(f"loaded={type(engine).__name__}", flush=True)
        print(f"load_seconds={time.monotonic() - started:.2f}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
