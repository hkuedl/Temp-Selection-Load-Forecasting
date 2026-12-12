"""Behmiri et al. (2023), Section 3.2 FNN3 core; hourly task adaptation."""
import numpy as np
from torch import nn


def temperature_spline(temperature_celsius, temperature_threshold=15.5556):
    return np.maximum(np.asarray(temperature_celsius, dtype=np.float64) - temperature_threshold, 0.)


class FNNSpline(nn.Module):
    def __init__(self, input_dim, hidden_dim='auto'):
        super().__init__()
        self.input_dim = int(input_dim)
        # nearest integer to (n+1)/2, ties rounded upward
        self.hidden_dim = (self.input_dim + 2) // 2 if str(hidden_dim) == 'auto' else int(hidden_dim)
        self.network = nn.Sequential(nn.Linear(self.input_dim, self.hidden_dim), nn.Sigmoid(),
                                     nn.Linear(self.hidden_dim, 1), nn.Sigmoid())

    def forward(self, features):
        return self.network(features)
