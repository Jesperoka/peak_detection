"""
This is a signle-file imlpementation of the PrecTime architecture for timeseries segmentation.
The implementation parts are designed to be mostly copy-pastable into a Google Colab Notebook.
"""
import json
import os
import time
from typing import Callable, Dict, List, Optional

import matplotlib.pyplot as pyplot
import numpy
import torch
import torch.nn.functional as functional
import torch.utils.data as data_utilities
from torchinfo import summary
from tqdm import tqdm

from config import Config

CLASS_NAMES = ["baseline", "homoduplex peak", "heteroduplex peak", "primer peak"]
SPLIT_SEED = 0
DATALOADER_WORKERS = min(4, os.cpu_count() or 1)

assert len(CLASS_NAMES) == Config.NUM_CLASSES


class FeatureExtractionStage(torch.nn.Module):
    def __init__(self, window_size: int, device: torch.device):
        super(FeatureExtractionStage, self).__init__()
        self.window_size = window_size

        self.low_dilation_conv_1 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.low_dilation_conv_2 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.low_dilation_conv_3 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.low_dilation_conv_4 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)

        self.high_dilation_conv_1 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_2 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_3 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)
        self.high_dilation_conv_4 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=4, padding=4)

        self.device = device
        self.to(self.device)

    def forward(self, windows: torch.Tensor):
        low_dilation_features = functional.relu(self.low_dilation_conv_1(windows), inplace=False)
        high_dilation_features = functional.relu(self.high_dilation_conv_1(windows), inplace=False)

        low_dilation_features = functional.max_pool1d(low_dilation_features, 2)
        high_dilation_features = functional.max_pool1d(high_dilation_features, 2)

        low_dilation_features = functional.dropout(low_dilation_features, p=0.5, training=self.training)
        high_dilation_features = functional.dropout(high_dilation_features, p=0.5, training=self.training)

        low_dilation_features = functional.relu(self.low_dilation_conv_2(low_dilation_features), inplace=False)
        high_dilation_features = functional.relu(self.high_dilation_conv_2(high_dilation_features), inplace=False)

        low_dilation_features = functional.relu(self.low_dilation_conv_3(low_dilation_features), inplace=False)
        high_dilation_features = functional.relu(self.high_dilation_conv_3(high_dilation_features), inplace=False)

        low_dilation_features = functional.relu(self.low_dilation_conv_4(low_dilation_features), inplace=False)
        high_dilation_features = functional.relu(self.high_dilation_conv_4(high_dilation_features), inplace=False)

        unflattened_features = torch.cat([low_dilation_features, high_dilation_features], dim=1)
        flattened_features = torch.flatten(unflattened_features, start_dim=1)

        return flattened_features, unflattened_features

    def output_feature_size(self):
        with torch.no_grad():
            return self.forward(torch.zeros(1, 1, self.window_size, device=self.device))[0].shape[-1]


class ContextDetectionStage(torch.nn.Module):
    def __init__(self, input_features: int, device: torch.device):
        super(ContextDetectionStage, self).__init__()
        self.input_features = input_features

        self.lstm = torch.nn.LSTM(input_features, 100, 2, bidirectional=True, batch_first=True)

        self.device = device
        self.to(self.device)

    def forward(self, window_features: torch.Tensor):
        context, _ = self.lstm(window_features)
        return context

    def output_feature_size(self):
        with torch.no_grad():
            return self.forward(torch.zeros(1, 1, self.input_features, device=self.device)).shape[-1]


class PredictionRefinementStage(torch.nn.Module):
    def __init__(self, input_features: int, window_size: int, num_classes: int, device: torch.device):
        super(PredictionRefinementStage, self).__init__()
        self.input_features = input_features
        self.window_size = window_size

        self.conv_1 = torch.nn.LazyConv1d(128, 3, stride=1, dilation=1, padding=1)
        self.conv_2 = torch.nn.LazyConv1d(64, 3, stride=1, dilation=1, padding=1)
        self.dense = torch.nn.LazyLinear(num_classes)

        self.to(device)

    def forward(self, context_features: torch.Tensor, unflattened_features: torch.Tensor):
        upsampled_context = context_features.unsqueeze(-1).repeat_interleave(
            unflattened_features.shape[-1], dim=-1
        )
        refined_features = torch.cat([upsampled_context, unflattened_features], dim=1)

        refined_features = functional.relu(self.conv_1(refined_features), inplace=False)
        refined_features = functional.interpolate(refined_features, size=self.window_size, mode="nearest")
        refined_features = functional.relu(self.conv_2(refined_features), inplace=False)
        refined_features = functional.dropout(refined_features, p=0.5, training=self.training)

        refined_features = refined_features.permute(0, 2, 1)
        return self.dense(refined_features)


class PrecTime(torch.nn.Module):
    def __init__(self, sample_length: int, num_classes: int, num_windows: int,
                 learning_rate: float, weight_decay: float, checkpoint_file: str, device: torch.device):
        super(PrecTime, self).__init__()
        self.device = device

        self.sample_length = int(sample_length)
        self.num_classes = int(num_classes)
        self.num_windows = int(num_windows)
        assert self.sample_length % self.num_windows == 0
        self.window_size = self.sample_length // self.num_windows

        self.feature_extraction = FeatureExtractionStage(self.window_size, device)
        self.context_detection = ContextDetectionStage(self.feature_extraction.output_feature_size(), self.device)
        self.prediction_refinement = PredictionRefinementStage(
            self.context_detection.output_feature_size(), self.window_size, self.num_classes, self.device
        )

        self.dense_1 = torch.nn.Linear(self.context_detection.output_feature_size(), self.num_classes)

        self.checkpoint_file = str(checkpoint_file)

        self.to(self.device)
        with torch.no_grad():
            self.forward(torch.zeros(1, self.sample_length, device=self.device))

        self.optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=weight_decay)

        self.register_grad_clip_hooks()

    def forward(self, samples: torch.Tensor):
        batch_size = samples.shape[0]

        windows = samples.unfold(dimension=1, size=self.window_size, step=self.window_size)
        window_count = windows.shape[1]
        windows_as_batch = windows.reshape(batch_size * window_count, 1, self.window_size)

        flattened_features, unflattened_features = self.feature_extraction(windows_as_batch)
        window_features = flattened_features.reshape(batch_size, window_count, -1)

        context = self.context_detection(window_features)

        intermediate_logits = self.dense_1(context)
        intermediate_logits = intermediate_logits.repeat_interleave(self.window_size, dim=1)
        intermediate_logits = intermediate_logits.permute(0, 2, 1)

        final_logits = self.prediction_refinement(
            context.reshape(batch_size * window_count, -1), unflattened_features
        )
        final_logits = final_logits.reshape(batch_size, window_count * self.window_size, -1)
        final_logits = final_logits.permute(0, 2, 1)

        return final_logits, intermediate_logits

    def predict(self, unprocessed_logits: torch.Tensor, dim: int = 1, as_numpy: bool = False):
        result = torch.argmax(functional.log_softmax(unprocessed_logits, dim=dim), dim=dim)

        return result.numpy(force=True) if as_numpy else result

    def register_grad_clip_hooks(self):
        for parameter in self.parameters():
            parameter.register_hook(lambda gradient: torch.clamp(gradient, -1.0, 1.0))

    def save_checkpoint(self):
        os.makedirs(os.path.dirname(self.checkpoint_file) or ".", exist_ok=True)
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file, map_location=self.device, weights_only=True))


class ExportedPipeline(torch.nn.Module):
    def __init__(self, model: PrecTime):
        super(ExportedPipeline, self).__init__()
        self.model = model

    def forward(self, raw_samples: torch.Tensor):
        sample_mean = raw_samples.mean(dim=1, keepdim=True)
        sample_standard_deviation = raw_samples.std(dim=1, keepdim=True)
        normalized_samples = (raw_samples - sample_mean) / (sample_standard_deviation + 1e-8)
        final_logits, _ = self.model(normalized_samples)

        return torch.argmax(final_logits, dim=1)


class TimeSeriesDataset(data_utilities.Dataset):
    def __init__(self, data_folder: str):
        self.data_folder = data_folder
        self.samples = sorted(
            file for file in os.listdir(data_folder) if file.endswith(".npy") and not file.endswith("_labels.npy")
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        sample_file = self.samples[index]
        sample_path = os.path.join(self.data_folder, sample_file)

        raw_data = torch.from_numpy(numpy.load(sample_path)).float()
        sample_mean = torch.mean(raw_data, dim=0)
        sample_standard_deviation = torch.std(raw_data, dim=0)
        sample_data = (raw_data - sample_mean) / (sample_standard_deviation + 1e-8)

        label_file = sample_file.replace(".npy", "_labels.npy")
        label_path = os.path.join(self.data_folder, label_file)
        sample_label = torch.from_numpy(numpy.load(label_path)).long()

        return sample_data, sample_label


class Result():
    def __init__(self):
        self.train_loss_1_history: List[float] = []
        self.train_loss_2_history: List[float] = []
        self.validation_loss_1_history: List[float] = []
        self.validation_loss_2_history: List[float] = []
        self.best_epoch = 0


def stop_early(loss_history: List, patience: int) -> bool:
    return False


def timestamp(device: torch.device) -> float:
    return 0.0

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return time.perf_counter()


def print_timings(timings: Dict[str, float], step_count: int):
    total_seconds = sum(timings.values())
    print(f"\nTiming over {step_count} steps ({total_seconds:.2f} s total):")
    for name, seconds in timings.items():
        print(f"  {name:<10} {seconds:8.2f} s  {100.0 * seconds / total_seconds:5.1f} %  {1000.0 * seconds / step_count:8.2f} ms/step")


def build_dataloader(dataset: data_utilities.Dataset, batch_size: int, shuffle: bool) -> data_utilities.DataLoader:
    return data_utilities.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=DATALOADER_WORKERS,
        pin_memory=True,
        persistent_workers=True,
    )


def split_dataset(dataset: TimeSeriesDataset):
    total_count = len(dataset)
    train_count = int(Config.TRAIN_FRACTION * total_count)
    validation_count = int(Config.VALIDATE_FRACTION * total_count)
    test_count = total_count - train_count - validation_count
    return data_utilities.random_split(
        dataset,
        [train_count, validation_count, test_count],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )


def evaluate(model: PrecTime, dataloader: data_utilities.DataLoader, loss_function: torch.nn.Module) -> tuple[float, float, float]:
    model.eval()
    total_loss_1 = 0.0
    total_loss_2 = 0.0
    correct_count = 0
    timestep_count = 0

    with torch.no_grad(), torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
        for sample_batch, label_batch in dataloader:
            samples = sample_batch.to(model.device, non_blocking=True)
            labels = label_batch.to(model.device, non_blocking=True)

            final_logits, intermediate_logits = model.forward(samples)

            total_loss_1 += loss_function(intermediate_logits, labels).detach() * samples.shape[0]
            total_loss_2 += loss_function(final_logits, labels).detach() * samples.shape[0]
            correct_count += (final_logits.argmax(dim=1) == labels).sum()
            timestep_count += labels.numel()

    sample_count = len(dataloader.dataset)

    return float(total_loss_1) / sample_count, float(total_loss_2) / sample_count, float(correct_count) / timestep_count


def create_live_plot():
    pyplot.ion()
    figure, axes = pyplot.subplots(2, 1, sharex=True)
    return axes


def update_live_plot(axes, result: Result):
    histories = [
        ("intermediate loss", result.train_loss_1_history, result.validation_loss_1_history),
        ("final loss", result.train_loss_2_history, result.validation_loss_2_history),
    ]
    for axis, (title, train_history, validation_history) in zip(axes, histories):
        axis.clear()
        axis.plot(train_history, label="train")
        if validation_history:
            axis.plot(validation_history, label="validation")
        axis.set_title(title)
        axis.legend()
    axes[-1].set_xlabel("epoch")
    pyplot.pause(0.001)


def train(
        model: PrecTime,
        batch_size: int,
        num_epochs: int,
        stop_early: Callable[[List, int], bool],
        train_dataset: data_utilities.Dataset,
        validation_dataset: Optional[data_utilities.Dataset] = None,
        loss_1_weight: float = 0.5,
        loss_2_weight: float = 2.0,
        shuffle: bool = True,
        loss_function: torch.nn.Module = torch.nn.CrossEntropyLoss(),
        ) -> tuple[Result, PrecTime]:

    result = Result()
    timings = {"data_wait": 0.0, "transfer": 0.0, "forward": 0.0, "backward": 0.0, "optimizer": 0.0}
    step_count = 0
    best_validation_loss = float("inf")

    train_dataloader = build_dataloader(train_dataset, batch_size, shuffle)
    validation_dataloader = None
    if validation_dataset is not None:
        validation_dataloader = build_dataloader(validation_dataset, batch_size, False)

    axes = create_live_plot()

    for epoch in tqdm(range(num_epochs)):
        if stop_early(result.validation_loss_2_history, 0):
            break

        model.train()
        epoch_loss_1 = 0.0
        epoch_loss_2 = 0.0

        mark = timestamp(model.device)
        for sample_batch, label_batch in train_dataloader:
            after_data = timestamp(model.device)
            timings["data_wait"] += after_data - mark

            samples = sample_batch.to(model.device, non_blocking=True)
            labels = label_batch.to(model.device, non_blocking=True)
            after_transfer = timestamp(model.device)
            timings["transfer"] += after_transfer - after_data

            with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
                final_logits, intermediate_logits = model.forward(samples)
                loss_1 = loss_function(intermediate_logits, labels)
                loss_2 = loss_function(final_logits, labels)
                loss = loss_1_weight * loss_1 + loss_2_weight * loss_2
            after_forward = timestamp(model.device)
            timings["forward"] += after_forward - after_transfer

            model.zero_grad(set_to_none=True)
            loss.backward()
            after_backward = timestamp(model.device)
            timings["backward"] += after_backward - after_forward

            model.optimizer.step()
            epoch_loss_1 += loss_1.detach() * samples.shape[0]
            epoch_loss_2 += loss_2.detach() * samples.shape[0]
            mark = timestamp(model.device)
            timings["optimizer"] += mark - after_backward

            step_count += 1

        result.train_loss_1_history.append(float(epoch_loss_1) / len(train_dataset))
        result.train_loss_2_history.append(float(epoch_loss_2) / len(train_dataset))

        if validation_dataloader is not None:
            validation_loss_1, validation_loss_2, _ = evaluate(model, validation_dataloader, loss_function)
            result.validation_loss_1_history.append(validation_loss_1)
            result.validation_loss_2_history.append(validation_loss_2)

            if validation_loss_2 < best_validation_loss:
                best_validation_loss = validation_loss_2
                result.best_epoch = epoch
                model.save_checkpoint()

        update_live_plot(axes, result)

    print_timings(timings, step_count)

    if validation_dataloader is None:
        result.best_epoch = len(result.train_loss_2_history) - 1
        model.save_checkpoint()
    else:
        model.load_checkpoint()

    return result, model


def export_model(model: PrecTime, export_file: str):
    os.makedirs(os.path.dirname(export_file) or ".", exist_ok=True)

    model.eval()
    model.to("cpu")
    pipeline = ExportedPipeline(model)
    pipeline.eval()

    with torch.no_grad():
        traced_pipeline = torch.jit.trace(
            pipeline,
            torch.randn(2, model.sample_length),
            check_inputs=[(torch.randn(3, model.sample_length),)],
        )

    model.to(model.device)

    torch.jit.save(
        traced_pipeline,
        export_file,
        _extra_files={
            "sample_length": json.dumps(model.sample_length),
            "class_names": json.dumps(CLASS_NAMES),
        },
    )


def create_model(checkpoint_file: str, learning_rate: float, weight_decay: float) -> PrecTime:
    return PrecTime(
        Config.SAMPLE_LENGTH,
        Config.NUM_CLASSES,
        Config.NUM_TIME_WINDOWS,
        learning_rate,
        weight_decay,
        checkpoint_file,
        Config.DEVICE,
    )


if __name__ == "__main__":
    print(f"\ntorch.cuda.is_available(): {torch.cuda.is_available()}")
    torch.backends.cudnn.benchmark = True

    learning_rate = 3e-4
    weight_decay = 0.001
    batch_size = 128
    num_epochs = 200

    name = str(input("checkpoint filename: "))
    checkpoint_file = os.path.join("checkpoints", name)
    export_file = os.path.join("exports", f"{name}.pt")

    dataset = TimeSeriesDataset(Config.DATA_FOLDER)
    train_dataset, validation_dataset, test_dataset = split_dataset(dataset)
    print(f"\nsamples: {len(train_dataset)} train, {len(validation_dataset)} validation, {len(test_dataset)} test")

    model = create_model(checkpoint_file, learning_rate, weight_decay)
    summary(model, input_size=(32, Config.SAMPLE_LENGTH))

    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(Config.CLASS_WEIGHTS, dtype=torch.float32, device=model.device)
    )

    print("\nTraining: \n")
    training_result, trained_model = train(
        model,
        batch_size,
        num_epochs,
        stop_early,
        train_dataset,
        validation_dataset,
        loss_function=loss_function,
    )
    print(f"\nbest epoch: {training_result.best_epoch + 1}")

    test_dataloader = build_dataloader(test_dataset, batch_size, False)
    test_loss_1, test_loss_2, test_accuracy = evaluate(trained_model, test_dataloader, loss_function)
    print(f"test intermediate loss: {test_loss_1:.4f}, test final loss: {test_loss_2:.4f}, test accuracy: {test_accuracy:.4f}")

    export_model(trained_model, export_file)
    print(f"exported model: {export_file}")

    test_sample, test_label = test_dataset[0]

    trained_model.eval()
    with torch.no_grad():
        final_logits, intermediate_logits = trained_model.forward(
            test_sample.unsqueeze(0).to(trained_model.device)
        )

    final_prediction = trained_model.predict(final_logits, dim=1, as_numpy=True)
    intermediate_prediction = trained_model.predict(intermediate_logits, dim=1, as_numpy=True)

    pyplot.figure()
    pyplot.plot(intermediate_prediction.T, label="Y intermediate", alpha=0.5, linewidth=3.0)
    pyplot.plot(final_prediction.T, label="Y final", alpha=0.5, linewidth=3.0)
    pyplot.plot(test_label, label="Ground truth", alpha=0.3, linewidth=3.0)
    pyplot.title("Test sample")
    pyplot.legend()

    if Config.RETRAIN_ON_FULL_DATASET:
        full_checkpoint_file = os.path.join("checkpoints", f"{name}_full")
        full_export_file = os.path.join("exports", f"{name}_full.pt")

        full_model = create_model(full_checkpoint_file, learning_rate, weight_decay)

        print(f"\nRetraining on the full dataset for {training_result.best_epoch + 1} epochs: \n")
        _, full_model = train(
            full_model,
            batch_size,
            training_result.best_epoch + 1,
            stop_early,
            dataset,
            loss_function=loss_function,
        )

        export_model(full_model, full_export_file)
        print(f"exported model: {full_export_file}")

    pyplot.ioff()
    pyplot.show()
