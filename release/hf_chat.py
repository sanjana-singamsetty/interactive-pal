"""A chat client over a model loaded in this Python process, for the evaluation harness on Kaggle.

It has the same .chat() as llm.OpenAICompatClient, so the harness and the app's StoryEngine run on it
unchanged. With adapter=False the LoRA adapter is switched off for the call, which gives the base model
without loading it a second time (the harness uses that for the Baseline round and as the fixed judge).
"""
from __future__ import annotations

import contextlib


class HFChat:
    def __init__(self, model, tokenizer, adapter: bool = True):
        self.model, self.tokenizer, self.adapter = model, tokenizer, adapter

    def _prompt(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def chat(self, messages, *, model=None, temperature: float = 0.8, max_tokens: int = 700) -> str:
        import torch

        ids = self.tokenizer(self._prompt(messages), return_tensors="pt").to(self.model.device)
        sampling = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else \
            dict(do_sample=False)
        off = self.model.disable_adapter() if not self.adapter else contextlib.nullcontext()
        with off, torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_tokens,
                                      pad_token_id=self.tokenizer.eos_token_id, **sampling)
        return self.tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
