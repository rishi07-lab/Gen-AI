import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

# Step 1: Load pretrained GPT-2
model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)

model.eval()

# Step 2: Input sentence
text = "The student is learning Python."

# Step 3: Tokenization
inputs = tokenizer(text, return_tensors="pt")

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

print("Tokens:", tokens)

tokens = [t.replace("Ġ", " ") for t in tokens]

# Step 4: Extract real attention weights
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True
    )

attentions = outputs.attentions

print("Number of layers:", len(attentions))
print("Attention shape:", attentions[0].shape)

# Step 5: Select layer and head
layer = 0
head = 0

attention = attentions[layer][0, head].cpu().numpy()

print("\nAttention Matrix:\n", attention)

# Step 6: Visualise attention weights
plt.figure(figsize=(8, 6))

plt.imshow(attention, cmap="Reds", vmin=0, vmax=1)
plt.colorbar(label="Attention Weight")

plt.xticks(range(len(tokens)), tokens, rotation=45)
plt.yticks(range(len(tokens)), tokens)

plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")

plt.title(f"GPT-2 - Layer {layer+1}, Head {head+1}")

plt.tight_layout()
plt.show()