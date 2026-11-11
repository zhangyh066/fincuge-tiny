import torch

from restricted_softmax import score_label_choices


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return {"A": [1], "BB": [2, 2], "C": [3], "P": [4]}.get(text, [])


class FakeModel:
    def __init__(self):
        self.seen = None

    def forward(self, input_ids, attention_mask=None):
        self.seen = (
            input_ids.clone(),
            attention_mask.clone() if attention_mask is not None else None,
        )
        logits = torch.full((*input_ids.shape, 5), -20.0)
        for row in range(input_ids.shape[0]):
            if input_ids.shape[0] == 1:
                logits[row, :, 1] = -5.0
                logits[row, :, 3] = -10.0
            else:
                target = int(input_ids[row, -1])
                strength = {1: -5.0, 2: -1.0, 3: -10.0}[target]
                logits[row, :, target] = strength
        return type("Output", (), {"logits": logits})()

    __call__ = forward


def test_multi_token_labels_are_scored_in_one_batched_forward():
    model = FakeModel()
    probabilities = score_label_choices(
        model, FakeTokenizer(), torch.tensor([4]), ["A", "BB", "C"]
    )

    ids, mask = model.seen
    assert ids.shape == (3, 3)
    assert torch.equal(mask, torch.tensor([[0, 1, 1], [1, 1, 1], [0, 1, 1]]))
    assert probabilities.keys() == {"A", "BB", "C"}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
    assert max(probabilities, key=probabilities.get) == "BB"
    assert torch.equal(ids[0], torch.tensor([0, 4, 1]))
    assert torch.equal(ids[1], torch.tensor([4, 2, 2]))


def test_single_token_prefix_uses_one_forward():
    model = FakeModel()
    probabilities = score_label_choices(
        model, FakeTokenizer(), torch.tensor([4]), ["A", "C"], prefix="P"
    )

    ids, mask = model.seen
    assert ids.shape == (1, 2)
    assert mask is None
    assert torch.equal(ids[0], torch.tensor([4, 4]))
    assert max(probabilities, key=probabilities.get) == "A"
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6


def test_invalid_inputs_are_rejected():
    model = FakeModel()
    tokenizer = FakeTokenizer()
    for labels in ([], ["UNKNOWN"]):
        try:
            score_label_choices(model, tokenizer, torch.tensor([4]), labels)
        except ValueError:
            pass
        else:
            raise AssertionError("非法标签应被拒绝")
