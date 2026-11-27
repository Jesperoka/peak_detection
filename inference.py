import argparse
import json
import os

import matplotlib.pyplot as pyplot
import numpy
import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("input_path")
    arguments = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extra_files = {"sample_length": "", "class_names": ""}
    model = torch.jit.load(arguments.model_path, map_location=device, _extra_files=extra_files)
    model.eval()
    sample_length = json.loads(extra_files["sample_length"])
    class_names = json.loads(extra_files["class_names"])

    samples = numpy.atleast_2d(numpy.load(arguments.input_path)).astype(numpy.float32)
    if samples.shape[1] < sample_length:
        raise SystemExit(f"Each sample needs at least {sample_length} values, but the input has {samples.shape[1]}.")
    samples = torch.from_numpy(samples[:, :sample_length])

    with torch.no_grad():
        labels = torch.cat([model(chunk.to(device)).cpu() for chunk in samples.split(16)]).numpy()

    output_path = os.path.splitext(arguments.input_path)[0] + "_predictions.npy"
    numpy.save(output_path, labels)
    print(f"Saved predictions for {labels.shape[0]} sample(s) to {output_path}")

    figure, axes = pyplot.subplots(2, 1, sharex=True)
    axes[0].plot(samples[0].numpy())
    axes[0].set_ylabel("input")
    axes[1].plot(labels[0])
    axes[1].set_yticks(range(len(class_names)), class_names)
    pyplot.show()
