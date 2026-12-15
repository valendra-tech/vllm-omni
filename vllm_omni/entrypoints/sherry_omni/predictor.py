# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batch-one CUDA graph for the fixed 15 residual Qwen3-TTS codebooks."""

from types import SimpleNamespace

import torch


class CodebookGraph:
    def __init__(self, predictor, width):
        self.predictor = predictor
        parameter = next(predictor.parameters())
        self.input = parameter.new_zeros((1, 2, width))
        # Avoid host scalar transfers in Transformers' eager mask builder during capture.
        self.prefill = parameter.new_full((1, 1, 2, 2), torch.finfo(parameter.dtype).min).triu(1)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=parameter.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                self._decode()
            with torch.cuda.graph(self.graph, stream=stream):
                self.result = self._decode()
        torch.cuda.current_stream().wait_stream(stream)

    def _decode(self):
        state = self.predictor(
            inputs_embeds=self.input, attention_mask={"full_attention": self.prefill}, use_cache=True, return_dict=True
        )
        tokens = [state.logits[:, -1].argmax(-1, keepdim=True)]
        for step in range(1, 15):
            state = self.predictor(
                input_ids=tokens[-1],
                generation_steps=step,
                attention_mask={"full_attention": None},
                past_key_values=state.past_key_values,
                use_cache=True,
                return_dict=True,
            )
            tokens.append(state.logits[:, -1].argmax(-1, keepdim=True))
        return torch.cat(tokens, dim=1)

    @torch.inference_mode()
    def __call__(self, *, inputs_embeds, max_new_tokens, do_sample, **kwargs):
        if max_new_tokens != 15 or inputs_embeds.shape != self.input.shape or do_sample:
            raise ValueError("SherryOmni graph requires a single greedy 16-codebook request")
        self.input.copy_(inputs_embeds)
        self.graph.replay()
        return SimpleNamespace(sequences=self.result.clone())
