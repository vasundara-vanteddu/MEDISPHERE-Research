import torch

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

print("\nVRAM before loading:")
free, total = torch.cuda.mem_get_info()
print("Free:", round(free / 1024**3, 2), "GB")
print("Total:", round(total / 1024**3, 2), "GB")


print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


print("Loading Qwen 2.5 7B in 4-bit...")


quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True
)


model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",
    max_memory={
        0: "4.5GiB",
        "cpu": "12GiB"
    },
    dtype=torch.float16
)


print("\n========================================")
print("QWEN MODEL LOADED SUCCESSFULLY!")
print("========================================")

print("Model device:", model.device)

allocated = torch.cuda.memory_allocated() / 1024**3
reserved = torch.cuda.memory_reserved() / 1024**3

print("VRAM allocated:", round(allocated, 2), "GB")
print("VRAM reserved:", round(reserved, 2), "GB")