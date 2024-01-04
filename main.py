"""
This is a signle-file imlpementation of the PrecTime architecture for timeseries segmentation.
The implementation parts are designed to be mostly copy-pastable into a Google Colab Notebook.
"""
import os
import numpy as np
import torch as T 
import torch.nn.functional as F
import torch.utils.data as D
from typing import Callable, List
from torchinfo import summary
from tqdm import tqdm

import config


# Feature Extraction Stage
class FeatureExtractionStage(T.nn.Module):
    def __init__(self, window_size: int):
        super(FeatureExtractionStage, self).__init__()
        self.window_size = window_size 

        self.low_dilation_conv_1 = T.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1) 
        self.low_dilation_conv_2 = T.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.low_dilation_conv_3 = T.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.low_dilation_conv_4 = T.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)

        self.high_dilation_conv_1 = T.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_2 = T.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_3 = T.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_4 = T.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)


    def forward(self, X):
        _X_1 = F.relu(self.low_dilation_conv_1(X), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_1(X), inplace=True)
        
        _X_1 = F.max_pool1d(_X_1, 2)
        _X_2 = F.max_pool1d(_X_2, 2)

        _X_1 = F.dropout(_X_1, p=0.5, inplace=True)
        _X_2 = F.dropout(_X_2, p=0.5, inplace=True)
    
        _X_1 = F.relu(self.low_dilation_conv_2(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_2(_X_2), inplace=True)

        _X_1 = F.max_pool1d(_X_1, 2)
        _X_2 = F.max_pool1d(_X_2, 2)

        _X_1 = F.relu(self.low_dilation_conv_3(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_3(_X_2), inplace=True)
        
        _X_1 = F.relu(self.low_dilation_conv_4(_X_1), inplace=True)
        _X_2 = F.relu(self.high_dilation_conv_4(_X_2), inplace=True)


        U_i = T.cat([_X_1,_X_2], dim=1)
        F_i = T.flatten(U_i, start_dim=1)

        return F_i, U_i

    @property
    def output_feature_size(self):
        with T.no_grad():
            return self.forward(T.zeros(1, 1, self.window_size))[0].shape[-1]



# Context Detection Stage
class ContextDetectionStage(T.nn.Module):
    def __init__(self, input_features: int):
        super(ContextDetectionStage, self).__init__()
        self.input_features = input_features

        self.lstm_1 = T.nn.LSTM(input_features, 100, 2, bidirectional=True, batch_first=True)
        # self.lstm_2 = T.nn.LSTM(2*input_features, 200, 2, bidirectional=True, batch_first=True)

    # simplified context detection
    def forward(self, F_all):
        D, _ = self.lstm_1(F_all)
        return D

    @property
    def output_feature_size(self):
        with T.no_grad():
            return self.forward(T.zeros(1, 1, self.input_features)).shape[-1]


# Prediction Refinement Stage
# TODO: revert back to using Lazy layers
class PredictionRefinementStage(T.nn.Module):
    def __init__(self, input_features: int, window_size: int, num_classes: int): 
        super(PredictionRefinementStage, self).__init__()
        
        self.conv_1 = T.nn.Conv1d(2*128+1, 128, 5, stride=1, dilation=1, padding="same")
        self.conv_2 = T.nn.Conv1d(128, 128, 5, stride=1, dilation=1, padding="same")
        self.dense = T.nn.LazyLinear(num_classes*window_size)

    def forward(self, D_i, U_i):
        Z_i = F.interpolate(D_i.unsqueeze(1), size=U_i.shape[-1]) 
        Z_i = T.cat([Z_i, U_i], dim=1)

        Z_i = F.relu(self.conv_1(Z_i), inplace=False)
        Z_i = F.interpolate(Z_i, scale_factor=2) 
        Z_i = F.relu(self.conv_2(Z_i), inplace=False)
        Z_i = F.dropout(Z_i, p=0.5, inplace=False)

        Z_i = T.flatten(Z_i, start_dim=1)
        Y = self.dense(Z_i)
        
        return Y


# PrecTime Dense Timeseries Segmentation Architecture
class PrecTime(T.nn.Module):
    def __init__(self, sample_length: int, num_classes: int, num_windows: int,  
                 learning_rate: float, weight_decay: float, checkpoint_file: str):
        super(PrecTime, self).__init__()

        self.sample_length = int(sample_length)
        self.num_classes = int(num_classes)
        self.num_windows = int(num_windows)
        self.window_size = self.sample_length // self.num_windows
        
        # First and last stages are vectorized over the window dimension
        feature_extraction = FeatureExtractionStage(self.window_size)
        self.vectorized_feature_extraction = T.vmap(feature_extraction.forward, in_dims=1, out_dims=1, randomness="different")

        self.context_detection = ContextDetectionStage(feature_extraction.output_feature_size)

        prediction_refinement = PredictionRefinementStage(self.context_detection.output_feature_size, self.window_size, self.num_classes)
        self.vectorized_prediction_refinement = T.vmap(prediction_refinement.forward, in_dims=1, out_dims=1, randomness="same")

        self.dense = T.nn.Linear(2*100, self.num_classes) # the 2x comes from bidirectional LSTMs

        self.checkpoint_file = str(checkpoint_file)
        self.optimizer = T.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)
        self.register_grad_clip_hooks()

    # "windows" refers to time-windows
    def forward(self, X): 
        X_windows = X.unfold(dimension=1, size=self.window_size, step=self.window_size).unsqueeze(-2)
        F_windows, U_windows = self.vectorized_feature_extraction(X_windows)

        D_windows = self.context_detection(F_windows)

        Y_intermediate = self.dense(D_windows).repeat_interleave(self.window_size, dim=1)
        Y_intermediate = Y_intermediate.reshape(Y_intermediate.shape[0], self.num_classes, self.sample_length)

        Y_final = self.vectorized_prediction_refinement(D_windows, U_windows)
        Y_final = Y_final.reshape(Y_final.shape[0], self.num_classes, self.sample_length)
        
        return Y_final, Y_intermediate
    
    def register_grad_clip_hooks(self):
        for p in self.parameters():
            p.register_hook(lambda grad: T.clamp(grad, -1.0, 1.0))

    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file))
    

# Training Loop Implementation
class TimeSeriesDataset(D.Dataset):
    def __init__(self, data_folder):
        self.data_folder = data_folder
        self.samples = [file for file in os.listdir(data_folder) if file.endswith('.npy') and not file.endswith('_labels.npy')]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_file = self.samples[idx]
        sample_path = os.path.join(self.data_folder, sample_file)
        sample_data = np.load(sample_path)
        
        # Convert to tensor and standardize (z-score normalization)
        sample_data = T.tensor(sample_data, dtype=T.float32)
        sample_mean = T.mean(sample_data, dim=0) 
        sample_std = T.std(sample_data, dim=0) 
        sample_data = (sample_data - sample_mean) / (sample_std + 1e-8) 

        label_file = sample_file.replace('.npy', '_labels.npy')
        label_path = os.path.join(self.data_folder, label_file)
        sample_label = np.load(label_path)
        sample_label = T.tensor(sample_label, dtype=T.long)

        return sample_data, sample_label

class Result():
    loss_1: T.FloatTensor
    loss_2: T.FloatTensor
    loss_1_history: List[T.FloatTensor]
    loss_2_history: List[T.FloatTensor]

    def __init__(self, loss_1_history=[], loss_2_history=[]):
        self.loss_1_history = loss_1_history
        self.loss_2_history = loss_2_history

    def append(self, loss_1: T.FloatTensor, loss_2: T.FloatTensor):
        self.loss_1_history.append(loss_1)
        self.loss_2_history.append(loss_2)


def stop_early(loss_history: List, patience: int) -> bool:
    # TODO: return true if loss history has not improved 
    # in the past "patience" iterations 
    return False 


def train(
        model: PrecTime, 
        batch_size: int, 
        num_epochs: int, 
        stop_early: Callable[[List, int], bool],
        data_folder: str,
        loss_1_weight: float = 1.0,
        loss_2_weight: float = 2.0,
        shuffle: bool = True,
        loss_function: T.nn.Module = T.nn.CrossEntropyLoss(),
        ) -> Result:

    result = Result([], [])

    dataset = TimeSeriesDataset(data_folder)
    dataloader = D.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    for epoch in tqdm(range(num_epochs)):
        if stop_early(result.loss_2_history, 0): return result

        for sample_batch, label_batch in tqdm(dataloader):
            sample_batch, label_batch = sample_batch.to(model.device), label_batch.to(model.device)

            Y_final, Y_intermediate = model.forward(sample_batch)

            result.loss_1 = loss_function(Y_intermediate, label_batch)
            result.loss_2 = loss_function(Y_final, label_batch)

            model.zero_grad(set_to_none=True)
            loss = loss_1_weight*result.loss_1 + loss_2_weight*result.loss_2
            loss.backward()
            model.optimizer.step()

        # TODO: do some logging if necessary 

    model.save_checkpoint()
    return result


if __name__ == "__main__":
    learning_rate = 3e-4
    weight_decay = 0.001
    batch_size = 32
    num_epochs = 10

    name = str(input("checkpoint filename: "))

    model = PrecTime(
            config.SAMPLE_LENGTH,
            config.NUM_CLASSES, 
            config.NUM_TIME_WINDOWS, 
            learning_rate, 
            weight_decay, 
            os.path.join("checkpoints", name))

    summary(model, input_size=(32, 3400))
    result = train(model, batch_size, num_epochs, stop_early, config.DATA_FOLDER)

    print(result.loss_1_history)
    

