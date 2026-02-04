import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM


def main() -> None:
    model_id = os.environ.get("MODEL_ID", "Alag2005/tiny-minicpm-o2_6-test")

    print(f"Loading config and model from: {model_id}")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)

    vocab_size = config.vocab_size
    seq_len = 8

    input_ids = torch.randint(0, vocab_size, (1, seq_len))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    print("Forward pass OK.")
    print("Logits shape:", tuple(outputs.logits.shape))


if __name__ == "__main__":
    main()
