"""Independent implementation of Xue et al.'s two-layer FC architecture."""
import torch
from torch import nn


class FCBaseline(nn.Module):
    def __init__(self, input_features=61000, hidden_features=256, classes=20):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.hidden = nn.Linear(input_features, hidden_features)
        self.normalization = nn.BatchNorm1d(hidden_features)
        self.activation = nn.ReLU()
        self.classifier = nn.Linear(hidden_features, classes)

    def forward(self, eeg):
        features = self.activation(self.normalization(self.hidden(self.flatten(eeg))))
        # CrossEntropyLoss expects logits; apply softmax only for probabilities.
        return self.classifier(features)

    @torch.no_grad()
    def probabilities(self, eeg):
        return self(eeg).softmax(dim=-1)
