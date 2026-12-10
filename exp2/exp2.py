
import torch
import torch.nn as nn
import torch.nn.functional as F

# Set random seed for reproducibility
torch.manual_seed(42)

# Step 1: Create sample tokens
tokens = [
    "soil moisture",
    "temperature",
    "rainfall",
    "irrigation"
]

# Step 2: Convert tokens into numerical IDs
vocab = {word: i for i, word in enumerate(tokens)}

token_ids = torch.tensor([vocab[word] for word in tokens])

# Step 3: Create embedding layer
embedding_dim = 8
embedding = nn.Embedding(len(tokens), embedding_dim)

# Convert token IDs into embeddings
x = embedding(token_ids)

# Step 4: Define Self-Attention mechanism
class SelfAttention(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):

        # Generate Query, Key and Value
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Scale attention scores
        scores = scores / (embedding_dim ** 0.5)

        # Apply Softmax
        attention_weights = F.softmax(scores, dim=-1)

        # Calculate weighted output
        output = torch.matmul(attention_weights, V)

        return output, attention_weights


# Step 5: Initialize Self-Attention
attention = SelfAttention(embedding_dim)

# Step 6: Apply Self-Attention
output, weights = attention(x)

# Step 7: Display results
print("Input Tokens:")
print(tokens)

print("\nAttention Weights:")
print(weights.detach())

print("\nSelf-Attention Output:")
print(output.detach())

print("\nIrrigation Advisory Context:")
for i, token in enumerate(tokens):
    print(token, ":", output[i].detach().numpy())
