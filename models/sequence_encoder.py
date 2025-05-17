import torch
import torch.nn as nn
from transformers import BertModel, BertConfig

class SequenceEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super(SequenceEncoder, self).__init__()
        
        # Config for BertModel. Can be changed depending on your use case.
        config = BertConfig(
            hidden_size=1024,  # Match input feature dimension
            num_hidden_layers=6,  # Set the number of layers as per your requirement
            num_attention_heads=8,  # Set the number of attention heads
            intermediate_size=4096,  # Intermediate size for the feed-forward layers
        )
        self.transformer = BertModel(config)
        self.hidden_dim = hidden_dim
        # Projection layer to get the final hidden_dim size
        self.projection = nn.Linear(1024, hidden_dim)

    def forward(self, x):
        # Apply the transformer model
        outputs = self.transformer(inputs_embeds=x)
        
        # Extract the sequence output (shape: [batch_size, sequence_length, hidden_size])
        sequence_output = outputs.last_hidden_state
        
        # Perform mean pooling across the sequence dimension
        pooled_output = torch.mean(sequence_output, dim=1)  # shape: [batch_size, hidden_size]
        
        # Optionally project to desired hidden dimension
        output = self.projection(pooled_output)  # shape: [batch_size, hidden_dim]
        return output

# Example usage
# Assuming `embeddings` is a tensor of shape [1, n, 1024]
embeddings = torch.randn(1, 50, 1024)  # Example sequence of length 50

hidden_dim = 512  # Desired output dimension
encoder = SequenceEncoder(hidden_dim=hidden_dim)
encoded_output = encoder(embeddings)

print(encoded_output.shape)  # Should print: torch.Size([1, 512])