"""Single source of truth for which model the baseline runs.

Matches moe-directed-indepedent-study (src/moe_hybrid/model.py) so the two
systems are evaluated on the same out-of-the-box LLM. The weights are expected
in the local Hugging Face cache (HF_HOME); nothing is downloaded.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


def load_model():
    """Whole model on the GPU in bf16, eval mode. Offloading is applied afterwards."""
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    return model.eval()
