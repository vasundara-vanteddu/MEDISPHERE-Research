from transformers import AutoTokenizer, AutoModel
import torch

name = "ncbi/MedCPT-Query-Encoder"

print("Loading MedCPT Query Encoder...")

tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).to("cuda")
model.eval()

inputs = tokenizer(
    ["polycystic ovary syndrome cardiovascular risk"],
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=64
)

inputs = {k: v.to("cuda") for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)

embedding = outputs.last_hidden_state[:, 0, :]

print("MedCPT loaded!")
print("Device:", next(model.parameters()).device)
print("Embedding shape:", embedding.shape)
print("CUDA memory used:", round(torch.cuda.memory_allocated() / 1024**2, 1), "MB")
