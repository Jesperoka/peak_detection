"""
This is a signle-file imlpementation of the PrecTime architecture for timeseries segmentation.
The implementation is designed to be copy-pastable into a Google Colab Notebook.
"""
import numpy as np
import torch as T 
import torch.nn.functional as F


# Preprocessing
def load() -> np.ndarray:
    pass

def split(L: int) -> np.ndarray:
    pass

# Feature Extraction Stage
class FeatureExtractionStage(T.nn.module):
    def __init__(self):
        super(FeatureExtractionStage, self).__init__()

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        self.low_dilation_conv_1 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=1)
        self.low_dilation_conv_2 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=1)
        self.low_dilation_conv_3 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=1)
        self.low_dilation_conv_4 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=1)

        self.high_dilation_conv_1 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=4)
        self.high_dilation_conv_2 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=4)
        self.high_dilation_conv_3 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=4)
        self.high_dilation_conv_4 = T.nn.Conv1d(128, 5, 3, stride=1, dilation=4)

        self.optimizer = T.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.to(device)
        # TODO: maybe register grad clip hooks

    def forward(self, X):
        _X_1 = F.relu(self.low_dilation_conv_1(X), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_1(X), inplace=True)
        
        _X_1 = F.max_pool1d(_X_1, 2)
        _X_2 = F.max_pool1d(_X_2, 2)

        _X_1 = F.dropout(_X_1, p=0.5, inplace=True)
        _X_2 = F.dropout(_X_2, p=0.5, inplace=True)
    
        _X_1 = F.relu(self.low_dilation_conv_2(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_2(_X_2), inplace=True)

        _X_1 = F.relu(self.low_dilation_conv_3(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_3(_X_2), inplace=True)
        
        _X_1 = F.relu(self.low_dilation_conv_4(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_4(_X_2), inplace=True)

        U = _X_1 + _X_2

        F = F.flatten(U)

        return F, U

# Context Detection Stage


# Prediction Refinement Stage


