import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

# Step 1: Select model
print("1. BERT")
print("2. GPT-2")

choice = int(input("Select model (1 or 2): "))

if choice == 1:
    model_name = "bert-base-uncased"
else:
    model_name = "gpt2"

# Step 2: Load tokenizer and pretrained model
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)

model.eval()

# Step 3: Read input sentence
text = input("Enter a sentence: ")

inputs = tokenizer(text, return_tensors="pt")

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

tokens = [t.replace("Ġ", " ") for t in tokens]

print("\nTokens:", tokens)

# Step 4: Extract attention weights
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True
    )

attentions = outputs.attentions

num_layers = len(attentions)
num_heads = attentions[0].shape[1]

print("Number of layers:", num_layers)
print("Heads per layer:", num_heads)
print("Total heads:", num_layers * num_heads)

# Step 5: Select a layer
layer = int(input("Enter layer (1-12): ")) - 1

if not 0 <= layer < num_layers:
    raise ValueError("Invalid layer number")

# Step 6: Plot all attention heads
fig, axes = plt.subplots(3, 4, figsize=(18, 12))

for head in range(num_heads):

    ax = axes[head // 4, head % 4]

    attention = attentions[layer][0, head].cpu().numpy()

    ax.imshow(
        attention,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_title(f"Head {head+1}")

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))

    ax.set_xticklabels(tokens, rotation=90)
    ax.set_yticklabels(tokens)

fig.suptitle(
    f"{model_name} - Layer {layer+1}",
    fontsize=16
)

plt.tight_layout()
plt.show()

# Step 7: Inspect a particular attention head
head = int(input("Enter head (1-12): ")) - 1

if not 0 <= head < num_heads:
    raise ValueError("Invalid head number")

weights = attentions[layer][0, head].cpu()

print("\nSelected Attention Matrix:\n", weights)

# Step 8: Identify maximum attention
print("\nHighest Attention Relationships:")

for i, token in enumerate(tokens):

    max_index = torch.argmax(weights[i]).item()
    max_weight = weights[i, max_index].item()

    print(
        f"{token} --> {tokens[max_index]} "
        f": {max_weight:.4f}"
    )

# Step 9: Verify row-wise attention sum
print("\nSum of attention weights per token:")
print(weights.sum(dim=-1))