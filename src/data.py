import json
import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input_text}\n\n"
    "### Response:\n{output}\n"
)


@dataclass
class CharTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_texts(cls, texts: list[str]):
        chars = sorted(set("".join(texts)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for ch, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[idx] for idx in tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)


class PackedCausalDataset(Dataset):
    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) <= block_size:
            raise ValueError("token_ids length must be greater than block_size")
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size - 1

    def __getitem__(self, idx: int):
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return x, y


def load_alpaca_records(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset file should contain a JSON list of records")
    return data


def format_record(record: dict) -> str:
    instruction = record.get("instruction", "").strip()
    input_text = record.get("input", "").strip()
    output = record.get("output", "").strip()
    return PROMPT_TEMPLATE.format(
        instruction=instruction,
        input_text=input_text if input_text else "(no additional input)",
        output=output,
    )


def build_text_corpus(records: list[dict]) -> list[str]:
    return [format_record(r) for r in records]


def split_token_ids(token_ids: list[int], train_ratio: float = 0.9):
    pivot = int(len(token_ids) * train_ratio)
    return token_ids[:pivot], token_ids[pivot:]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
