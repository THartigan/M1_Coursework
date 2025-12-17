import torch
import torch.nn as nn
import torch.nn.init as init
from pathlib import Path

class FCModel(nn.Module):
    def __init__(self, hidden_sizes:list, input_size:list = [28,28,1], output_size=10,
                 dropout:float = 0.0):
        super(FCModel, self).__init__()
        self.input_size = input_size
        self.flatten = nn.Flatten()

        layer_sizes = [input_size[0] * input_size[1] * input_size[2]] + \
            hidden_sizes + [output_size]
        self.layers = nn.ModuleList()

        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))

        # one dropout module per hidden layer (not after the final logits layer)
        self.dropouts = nn.ModuleList(
            nn.Dropout(dropout) for _ in range(len(layer_sizes) - 2)
        )

        # Weight initialization
        # Use He/Kaiming init for layers followed by ReLU and use Xavier for
        # the final logits layer.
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

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path: str | Path, device: str = "cpu") -> "FCModel":
        """
        Reconstruct and load an FCModel from a checkpoint saved with hyperparameters/run_config.
        """
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
        hyperparams = checkpoint.get("hyperparameters", {}) or {}
        run_config = checkpoint.get("run_config", {}) or {}

        def construct_hidden_sizes(hparams: dict) -> list[int]:
            hidden = []
            num_hidden_layers = hparams.get('num_layers', 2)
            for i in range(num_hidden_layers):
                hidden.append(hparams.get(f'layer_{i+1}_size', 128))
            return hidden

        hidden_sizes = hyperparams.get("hidden_sizes") or construct_hidden_sizes(hyperparams)
        # For triplet/embedding models, the output dimension may be `embedding_dim`
        # instead of classification `num_classes`.
        if "embedding_dim" in hyperparams and hyperparams.get("loss") in ("triplet", "bounded_triplet"):
            output_size = hyperparams.get("embedding_dim", 10)
        else:
            output_size = run_config.get('num_classes', 10)

        model = cls(
            hidden_sizes=hidden_sizes,
            input_size=run_config.get('input_size', [28, 28, 1]),
            output_size=output_size,
            dropout=hyperparams.get('dropout', 0.0),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model
