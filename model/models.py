import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

class FCModel(nn.Module):
    def __init__(self, hidden_sizes:list, input_size:list = [28,28,1], output_size=10, dropout:float = 0.0):
        super(FCModel, self).__init__()
        self.input_size = input_size
        self.flatten = nn.Flatten()
        
        layer_sizes = [input_size[0] * input_size[1] * input_size[2]] + hidden_sizes + [output_size]
        self.layers = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))

        # one dropout module per hidden layer (not after the final logits layer)
        self.dropouts = nn.ModuleList(
            nn.Dropout(dropout) for _ in range(len(layer_sizes) - 2)
        )

        # Weight initialization
        # Use He/Kaiming init for layers followed by ReLU and use Xavier for the final logits layer.
        for li, layer in enumerate(self.layers):
            if isinstance(layer, nn.Linear):
                if li < len(self.layers) - 1:
                    init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    init.xavier_normal_(layer.weight)
                if layer.bias is not None:
                    init.zeros_(layer.bias)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.relu(x)
                x = self.dropouts[i](x)
        return x  # logits