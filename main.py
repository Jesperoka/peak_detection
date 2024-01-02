"""
This is a signle-file imlpementation of the PrecTime architecture for timeseries segmentation.
The implementation is designed to be copy-pastable into a Google Colab Notebook.
"""
import os
import numpy as np
import torch as T 
import torch.nn.functional as F
import torch.utils.data as D
from typing import Callable, List

# Dataset 
class TimeSeriesDataset(D.Dataset):
    def __init__(self, data_folder, labels):
        self.data_folder = data_folder
        self.labels = labels
        self.samples = os.listdir(data_folder)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_file = self.samples[idx]
        sample_path = os.path.join(self.data_folder, sample_file)
        sample_data = T.tensor(self.parse_csv(sample_path)) 
        sample_label = T.tensor(self.labels[sample_file.replace('.csv', '')])  # Get corresponding label
        return sample_data, sample_label

    @staticmethod
    def parse_csv(file_path):
        with open(file_path) as file:
            data = list(csv.reader(file))
        return data

# Using the DataLoader
def create_dataloader(data_folder, labels, batch_size):
    dataset = TimeSeriesDataset(data_folder, labels)
    dataloader = D.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

# Example Usage
json_filename = 'your_json_file.json'
csv_filename = 'your_csv_file.csv'
download_folder = 'downloaded_data'

json_data = parse_json(json_filename)
download_labeled_data(csv_filename, json_data, download_folder)

# Assuming labels are extracted from json_data
labels = {}  # Populate this with the labels extracted from json_data

dataloader = create_dataloader(download_folder, labels)



def split(L: int) -> np.ndarray:
    pass

# Feature Extraction Stage
class FeatureExtractionStage(T.nn.Module):
    def __init__(self):
        super(FeatureExtractionStage, self).__init__()

        self.low_dilation_conv_1 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)
        self.low_dilation_conv_2 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)
        self.low_dilation_conv_3 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)
        self.low_dilation_conv_4 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)

        self.high_dilation_conv_1 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=4)
        self.high_dilation_conv_2 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=4)
        self.high_dilation_conv_3 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=4)
        self.high_dilation_conv_4 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=4)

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

        U_i = _X_1 + _X_2

        F_i = T.flatten(U_i)

        return F_i, U_i

# Context Detection Stage
class ContextDetectionStage(T.nn.Module):
    def __init__(self, num_windows: int):
        super(ContextDetectionStage, self).__init__()
        self.lstm_1 = T.nn.LSTM(num_windows, 100, 2, bidirectional=True)
        self.lstm_2 = T.nn.LSTM(100, 200, 2, bidirectional=True)

    def forward(self, F_all):
        D_i, _ = self.lstm_1(F_all)
        D_i, _ = self.lstm_2(D_i) # consider using lstm_1 hidden state to init lstm_2

        return D_i 


# Prediction Refinement Stage
class PredictionRefinementStage(T.nn.Module):
    def __init__(self, num_classes: int): 
        super(PredictionRefinementStage, self).__init__()
        
        self.conv_1 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)
        self.conv_2 = T.nn.Conv1d(1, 128, 5, stride=1, dilation=1)
        self.dense = T.nn.Linear(128, num_classes)

    def forward(self, D_i, U_i):
        Z_i = F.interpolate(D_i, size=U_i.shape[1:]) + U_i
        Z_i = F.relu(self.conv_1(Z_i), inplace=True)
        Z_i = F.interpolate(D_i, scale_factor=2) 
        Z_i = F.relu(self.conv_2(Z_i), inplace=True)
        Z_i = F.dropout(Z_i, p=0.5, inplace=True)
        Y = self.dense(Z_i)
        
        return Y


# PrecTime Dense Timeseries Segmentation Architecture
class PrecTime(T.nn.Module):
    def __init__(self, num_classes: int, num_windows: int,  learning_rate: int, weight_decay: int, checkpoint_file: str):
        super(PrecTime, self).__init__()
        
        self.feature_extraction = FeatureExtractionStage()
        self.context_detection = ContextDetectionStage(num_windows)
        self.prediction_refinement = PredictionRefinementStage(num_classes)
        self.dense = T.nn.Linear(200, num_classes)

        self.checkpoint_file = checkpoint_file
        self.optimizer = T.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, X):
        F_i, U_i = self.feature_extraction(X)
        D_i = self.context_detection(F_i, U_i)
        Y_intermediate = self.dense(D_i)
        Y_final = self.prediction_refinement(D_i, U_i)
        
        return Y_final, Y_intermediate

    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))


    

# Dual Loss Training Loop
class Result():
    loss_1: T.FloatTensor
    loss_2: T.FloatTensor
    loss_1_history: List[T.FloatTensor]
    loss_2_history: List[T.FloatTensor]

    def __init__(self, loss_1_history=[], loss_2_history=[]):
        self.loss_1_history = loss_1_history
        self.loss_2_history = loss_2_history


def train(
        model: PrecTime, 
        batch_size: int, 
        num_epochs: int, 
        stop_early: Callable[[List], bool],
        ) -> Result:


    result = Result([], [])
    data_loader = D.DataLoader() 

    for epoch in range(num_epochs):
        if stop_early(result.loss_2_history): return result

        
        
        

    return result


def stop_early(loss_history: List) -> bool:
    return True



if __name__ == "__main__":
    # Instantiate Model # WARNING: temporary values
    num_classes = 4
    sample_length = 8000
    num_windows = sample_length // 100 
    learning_rate = 3e-4
    weight_decay = 0.001

    model = PrecTime(num_classes, num_windows, learning_rate, weight_decay, "temp")
    loss_function = T.nn.CrossEntropyLoss()




