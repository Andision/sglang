"""DeepSeek-V4.1 token-space patches made on a CUDA image device; no weights.

serving   a request served with mm_process_config's image device on cuda:0 == served on the
          CPU, bit for bit: patches, grids, offsets, IDs; both pass orders, an upscale and a
          side that rounds to 0, with the checkpoint's vision config
          -> test_cuda_patches_match_the_cpu_ones
cache     features kept on the GPU: a disk cache hit, loaded on the CPU, and a miss in one
          request both end up on the GPU, with the CPU patches' bits
          -> test_a_cached_and_a_new_image_share_the_device
"""

import asyncio
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
from sglang.srt.managers.multimodal_processor import get_mm_processor
from sglang.srt.multimodal.cache import DiskPreprocessCache
from sglang.srt.multimodal.processors.processor_config import (
    MultimodalProcessorConfig,
)
from sglang.srt.multimodal.token_space_mm_process.models.deepseek_v41 import (
    DeepseekV41TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.processor import TokenSpaceProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    TOKEN_SPACE_SERVING_SPEC_MAPPING,
    TOKEN_SPACE_STRATEGY_MAPPING,
    register_token_space_models,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

IMAGE = 129264


def _tokenizer():
    vocab = {"[UNK]": 0, "hi": 1, "<image>": IMAGE}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
    )


def _config():
    # The vision settings of deepseek-ai/DeepSeek-V4.1-Flash's config.json.
    return DeepseekV41Config(
        architectures=["DeepseekV41ForCausalLM"],
        vision_n_layers=1,
        image_token_id=IMAGE,
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_max_n_token=1024,
        vision_min_pixels=295936,
        vision_max_wh_ratio=None,
    )


def _image(width, height, seed, format):
    pixels = np.random.RandomState(seed).randint(0, 256, (height, width, 3))
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format=format)
    return buffer.getvalue()


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestDeepseekV41GpuPreprocess(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.tokenizer = _tokenizer()
        # Downscaled across, downscaled down a tall page (vertical pass first under
        # Pillow 13), upscaled, and a side that rounds to 0.
        self.images = [
            _image(1280, 960, 1, "JPEG"),
            _image(600, 3800, 2, "PNG"),
            _image(300, 200, 3, "PNG"),
            _image(2000, 1, 4, "PNG"),
        ]

    def _served(self, mm_process_config):
        server_args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            mm_process_config=mm_process_config,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend="pil",
            mm_processor_worker_num=1,
            enable_token_space_processor=True,
        )
        publish(server_args, role="test")
        for mapping in (TOKEN_SPACE_STRATEGY_MAPPING, TOKEN_SPACE_SERVING_SPEC_MAPPING):
            registry = patch.dict(mapping)
            registry.start()
            self.addCleanup(registry.stop)
        register_token_space_models()
        served = get_mm_processor(_config(), server_args, self.tokenizer, None)
        self.addCleanup(served.shutdown)
        return served

    def _core(self, *, image_device, keep_on_device=False, cache=None):
        processor = TokenSpaceProcessor.for_strategy(
            DeepseekV41TokenSpaceProcessStrategy
        )(
            _config(),
            self.tokenizer,
            processor_config=MultimodalProcessorConfig(
                mm_process_config={"image": {"device": image_device}},
                keep_mm_features_on_device=keep_on_device,
            ),
            item_feature_cache=cache,
        )
        self.addCleanup(processor.shutdown)
        return processor

    def test_cuda_patches_match_the_cpu_ones(self):
        input_ids = [1, IMAGE, 1, IMAGE, IMAGE, 1, IMAGE]
        outputs = [
            asyncio.run(
                self._served(mm_process_config).process_mm_data_async(
                    image_data=self.images, input_text=input_ids
                )
            )
            for mm_process_config in ({}, {"image": {"device": "cuda:0"}})
        ]
        cpu, cuda = outputs
        self.assertEqual(cuda.input_ids, cpu.input_ids)
        self.assertEqual(len(cuda.mm_items), len(self.images))
        for item, reference in zip(cuda.mm_items, cpu.mm_items):
            self.assertEqual(item.offsets, reference.offsets)
            self.assertEqual(item.model_specific_data, reference.model_specific_data)
            self.assertEqual(item.feature.dtype, reference.feature.dtype)
            self.assertTrue(torch.equal(item.feature.cpu(), reference.feature))

    def test_a_cached_and_a_new_image_share_the_device(self):
        """A hit is loaded on the CPU and a miss is made on the image device; patches
        concatenated across the two devices failed the whole request."""
        reference = asyncio.run(
            self._core(image_device=None).process(
                self.images[:2], input_ids=[IMAGE, IMAGE]
            )
        )
        with tempfile.TemporaryDirectory() as cache_dir:
            processor = self._core(
                image_device="cuda:0",
                keep_on_device=True,
                cache=DiskPreprocessCache(cache_dir),
            )
            asyncio.run(processor.process(self.images[:1], input_ids=[IMAGE]))
            output = asyncio.run(
                processor.process(self.images[:2], input_ids=[IMAGE, IMAGE])
            )
        self.assertEqual(output["pixel_values"].device.type, "cuda")
        self.assertTrue(
            torch.equal(output["pixel_values"].cpu(), reference["pixel_values"])
        )


if __name__ == "__main__":
    unittest.main()
