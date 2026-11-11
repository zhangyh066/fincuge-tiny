"""单 token 标签一次前向，多 token 标签一次批量前向的受限 Softmax。"""

import torch


def score_label_choices(model, tokenizer, input_ids, labels, prefix=""):
    """返回候选标签概率；prefix 用于复现训练时的固定答案前缀。"""
    if not labels:
        raise ValueError("labels 不能为空")
    if input_ids.ndim == 2:
        if input_ids.shape[0] != 1:
            raise ValueError("score_label_choices 一次只接受一条输入")
        base_ids = input_ids[0]
    elif input_ids.ndim == 1:
        base_ids = input_ids
    else:
        raise ValueError("input_ids 必须是一维或 [1, seq_len] 张量")
    if base_ids.numel() == 0:
        raise ValueError("input_ids 不能为空")

    label_tokens = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if any(not tokens for tokens in label_tokens):
        raise ValueError("存在无法编码的标签")
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
    device = base_ids.device

    if all(len(tokens) == 1 for tokens in label_tokens):
        sequence = base_ids
        if prefix_tokens:
            sequence = torch.cat([
                sequence,
                torch.tensor(prefix_tokens, dtype=base_ids.dtype, device=device),
            ])
        with torch.inference_mode():
            output = model(input_ids=sequence.unsqueeze(0))
            candidate_ids = torch.tensor(
                [tokens[0] for tokens in label_tokens], dtype=torch.long, device=device
            )
            probabilities = torch.softmax(output.logits[0, -1, candidate_ids].float(), dim=0)
        return {
            label: float(probabilities[index].item())
            for index, label in enumerate(labels)
        }

    prefix_len = len(prefix_tokens)
    sequences = []
    for tokens in label_tokens:
        parts = [base_ids]
        if prefix_tokens:
            parts.append(torch.tensor(prefix_tokens, dtype=base_ids.dtype, device=device))
        parts.append(torch.tensor(tokens, dtype=base_ids.dtype, device=device))
        sequences.append(torch.cat(parts))
    max_len = max(len(sequence) for sequence in sequences)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    batch = torch.full((len(labels), max_len), pad_id, dtype=base_ids.dtype, device=device)
    mask = torch.zeros((len(labels), max_len), dtype=torch.long, device=device)
    for index, sequence in enumerate(sequences):
        batch[index, -len(sequence):] = sequence
        mask[index, -len(sequence):] = 1

    base_len = len(base_ids)
    scores = []
    with torch.inference_mode():
        output = model(input_ids=batch, attention_mask=mask)
        for index, tokens in enumerate(label_tokens):
            sequence_len = len(sequences[index])
            offset = max_len - sequence_len
            positions = (
                offset + base_len + prefix_len - 1
                + torch.arange(len(tokens), device=device)
            )
            targets = batch[index, offset + base_len + prefix_len:]
            logits = output.logits[index, positions, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs[
                torch.arange(len(tokens), device=device), targets
            ]
            scores.append(token_log_probs.sum())

    probabilities = torch.softmax(torch.stack(scores), dim=0)
    return {
        label: float(probabilities[index].item())
        for index, label in enumerate(labels)
    }
