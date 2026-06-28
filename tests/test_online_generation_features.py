from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from qallmscan.data.schema import QASample
from qallmscan.features.online_generation import compute_online_generation_features
from qallmscan.pipeline.feature_store import select_feature_groups
from qallmscan.pipeline.online_generation_features import (
    generate_online_feature_records_for_batch,
    generate_online_feature_records_for_sample,
)


def test_compute_online_generation_features_returns_stable_names() -> None:
    vector, names, diagnostics = compute_online_generation_features(
        step_index=2,
        max_new_tokens=4,
        token_logprobs=[-0.2, -0.4],
        token_entropies=[0.5, 0.7],
        token_probs=[0.8, 0.6],
        top1_probs=[0.8, 0.6],
        top1_top2_margins=[0.3, 0.2],
        selected_layers=[0, 1],
        hidden_by_layer={
            0: [np.ones(4), np.ones(4) * 2],
            1: [np.ones(4) * 3, np.ones(4) * 4],
        },
        prompt_mean_by_layer={0: np.ones(4), 1: np.ones(4) * 2},
        generated_eos=False,
    )

    assert vector.shape[0] == len(names)
    assert names[0] == "online.step_index"
    assert "online.hidden_last_norm.layer_1" in names
    assert diagnostics["scalars"]["generated_token_count"] == 2.0


def test_generate_online_feature_records_for_sample_uses_generation_steps() -> None:
    torch = _require_torch_for_test()
    sample = QASample(
        id="s1",
        question="Capital of France?",
        answer="Paris",
        label=0,
        reference_answers=["Paris"],
        dataset="demo",
    )
    tokenizer = _DummyTokenizer(torch)
    model = _DummyCausalLM(torch)

    records, generation = generate_online_feature_records_for_sample(
        sample=sample,
        model=model,
        tokenizer=tokenizer,
        selected_layers=[0, 1],
        device="cpu",
        max_new_tokens=3,
        capture_every=1,
        label_source="input",
    )

    assert len(records) == 2
    assert generation.generated_answer == "Paris"
    assert records[0]["id"] == "online-s1-step-001"
    assert records[-1]["diagnostics"]["online_generation"]["generated_eos"] is True
    assert all(name.startswith("online.") for name in records[0]["feature_names"])




def test_generate_online_feature_records_for_sample_can_use_generation_ids() -> None:
    torch = _require_torch_for_test()
    sample = QASample(
        id="s1",
        question="Capital of France?",
        answer="Paris",
        label=0,
        reference_answers=["Paris"],
        dataset="demo",
        meta={"pair_id": "q1"},
    )
    tokenizer = _DummyTokenizer(torch)
    model = _DummyCausalLM(torch)

    records, generation = generate_online_feature_records_for_sample(
        sample=sample,
        model=model,
        tokenizer=tokenizer,
        selected_layers=[0, 1],
        device="cpu",
        max_new_tokens=3,
        capture_every=1,
        label_source="input",
        generation_id="s1__gen02",
        source_question_id="q1",
        generation_index=1,
        num_generations=2,
        do_sample=True,
        top_k=1,
        sampling_seed=123,
    )

    assert records[0]["id"] == "online-s1__gen02-step-001"
    online = records[0]["diagnostics"]["online_generation"]
    assert online["source_sample_id"] == "s1__gen02"
    assert online["source_question_id"] == "q1"
    assert online["base_sample_id"] == "s1"
    assert online["generation_index"] == 1
    assert online["num_generations"] == 2
    assert online["decoding_strategy"] == "sample"
    assert generation.id == "s1__gen02"
    assert generation.source_sample_id == "s1__gen02"
    assert generation.source_pair_id == "q1"
    assert generation.source_meta["source_question_id"] == "q1"
    assert generation.generation_config["mode"] == "online_sample"


def test_generate_online_feature_records_for_batch_uses_unique_generation_ids() -> None:
    torch = _require_torch_for_test()
    samples = [
        QASample(
            id="s1",
            question="Capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="demo",
            meta={"pair_id": "q1"},
        ),
        QASample(
            id="s2",
            question="Capital of France?",
            answer="Paris",
            label=0,
            reference_answers=["Paris"],
            dataset="demo",
            meta={"pair_id": "q2"},
        ),
    ]
    tokenizer = _DummyTokenizer(torch)
    model = _DummyCausalLM(torch)
    tasks = [
        {"sample": samples[0], "generation_id": "s1", "source_question_id": "q1", "generation_index": 0},
        {"sample": samples[1], "generation_id": "s2", "source_question_id": "q2", "generation_index": 0},
    ]

    records, generations = generate_online_feature_records_for_batch(
        tasks=tasks,
        model=model,
        tokenizer=tokenizer,
        selected_layers=[0, 1],
        device="cpu",
        max_new_tokens=3,
        capture_every=1,
        label_source="input",
        num_generations=1,
    )

    assert len(generations) == 2
    assert {generation.id for generation in generations} == {"s1", "s2"}
    assert {record["diagnostics"]["online_generation"]["source_sample_id"] for record in records} == {"s1", "s2"}
    assert all(record["diagnostics"]["online_generation"]["batch_size"] == 2 for record in records)
    assert all(generation.generation_config["mode"] == "online_batched_greedy" for generation in generations)

def test_select_feature_groups_can_keep_online_features() -> None:
    record = {
        "id": "r1",
        "label": 0,
        "dataset": "demo",
        "feature_vector": np.array([1.0, 2.0, 3.0]),
        "feature_names": ["online.step_index", "online.last_token_nll", "layer.ce_nll.layer_0"],
        "diagnostics": {},
    }

    selected = select_feature_groups([record], {"use_online": True, "use_layer": False, "use_scoring": False, "use_token": False, "use_edge": False})

    assert selected[0]["feature_names"] == ["online.step_index", "online.last_token_nll"]
    assert selected[0]["feature_vector"].tolist() == [1.0, 2.0]


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self, torch_module):
        self._torch = torch_module

    def __call__(self, text, return_tensors="pt", padding=False):
        del return_tensors
        if isinstance(text, list):
            del padding
            batch = len(text)
            return {
                "input_ids": self._torch.tensor([[5, 6, 7] for _ in range(batch)], dtype=self._torch.long),
                "attention_mask": self._torch.ones((batch, 3), dtype=self._torch.long),
            }
        del text, padding
        return {
            "input_ids": self._torch.tensor([[5, 6, 7]], dtype=self._torch.long),
            "attention_mask": self._torch.ones((1, 3), dtype=self._torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        if hasattr(ids, "detach"):
            ids = ids.detach().cpu().tolist()
        tokens = []
        for token_id in ids:
            if int(token_id) == self.eos_token_id:
                continue
            if int(token_id) == 3:
                tokens.append("Paris")
            else:
                tokens.append(f"tok{int(token_id)}")
        return " ".join(tokens)


class _DummyCausalLM:
    def __init__(self, torch_module):
        self._torch = torch_module

    def __call__(self, input_ids, attention_mask=None, output_hidden_states=True, use_cache=False):
        del attention_mask, output_hidden_states, use_cache
        torch = self._torch
        batch, seq_len = input_ids.shape
        vocab_size = 8
        logits = torch.zeros((batch, seq_len, vocab_size), dtype=torch.float32)
        next_token = 3 if seq_len == 3 else 2
        logits[:, -1, next_token] = 5.0
        logits[:, -1, 1] = 1.0
        positions = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len, 1)
        hidden_states = tuple(
            torch.ones((batch, seq_len, 4), dtype=torch.float32) * float(layer + 1) + positions * 0.1
            for layer in range(4)
        )
        return SimpleNamespace(logits=logits, hidden_states=hidden_states)


def _require_torch_for_test():
    import torch

    return torch
