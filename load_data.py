import os
import json
import requests
import csv
import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.patches as mpatches

from config import Config

def get_channel_data_columns(url):
    response = requests.get(url)
    lines = response.text.splitlines()
    reader = csv.reader(lines)
    next(reader, None)  # skip header

    channel1, channel2, channel3, channel4 = [], [], [], []

    for row in reader:
        channel1.append(float(row[1]))
        channel2.append(float(row[2]))
        channel3.append(float(row[3]))
        channel4.append(float(row[4]))

    return [channel1, channel2, channel3, channel4]

def generate_dense_labels(segments, num_timepoints):
    labels = {"baseline": 0, "homoduplex peak": 1, "heteroduplex peak": 2, "primer peak": 3}
    label_array = [labels['baseline']] * num_timepoints  
    for segment in segments:
        start, end = segment['start'], segment['end']
        label_name = segment['timeserieslabels'][0]  
        label_array[start:end] = [labels[label_name]] * (end - start)
    return label_array

def save_data(sample_data, label_data, sample_name, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    sample_path = os.path.join(output_folder, f"{sample_name}.npy")
    np.save(sample_path, np.array(sample_data))

    label_path = os.path.join(output_folder, f"{sample_name}_labels.npy")
    np.save(label_path, np.array(label_data))


def gather_data(unprocessed_label_file: str, unprocessed_value_file: str, output_folder: str):
    sample_length = Config.SAMPLE_LENGTH 
    sample_count = 0

    def is_labeled_entry(entry):
        return isinstance(entry, list)

    with open(unprocessed_label_file, mode="r") as label_file, open(unprocessed_value_file, mode="r") as value_file:
        label_json = json.load(label_file) 
        value_urls = csv.reader(value_file) 
        next(value_urls)

        for run, row in zip(label_json, value_urls):
            for well_label, data_url in zip(run, row):
                if not is_labeled_entry(run[well_label]): continue

                dense_label = generate_dense_labels(run[well_label], sample_length)
                channels = get_channel_data_columns(data_url)

                for channel in channels:
                    sample_name = f"sample_{sample_count}"
                    save_data(channel[0:sample_length], dense_label, sample_name, output_folder)
                    sample_count += 1


def plot_sample(data_folder: str, sample_num: int):
    sample_path = os.path.join(data_folder, f"sample_{sample_num}.npy")
    label_path = os.path.join(data_folder, f"sample_{sample_num}_labels.npy")
    sample_data = np.load(sample_path)
    labels = np.load(label_path)

    print(sample_data.shape)
    print(labels.shape)

    plt.figure(figsize=(12, 6))
    plt.plot(sample_data, label='Data')

    label_colors = {1: 'lightgreen', 2: 'lightblue', 3: 'lightcoral'}
    label_names = {1: 'Homoduplex peak', 2: 'Heteroduplex peak', 3: 'Primer peak'}

    current_label = labels[0]
    start_index = 0
    for i, label in enumerate(labels):
        if label != current_label:
            if current_label in label_colors:  
                plt.axvspan(start_index, i, color=label_colors[current_label], alpha=0.3, lw=0)

            start_index = i
            current_label = label

    if current_label in label_colors: 
        plt.axvspan(start_index, len(labels), color=label_colors[current_label], alpha=0.3, lw=0)

    legend_patches = [mpatches.Patch(color=color, label=label_names[label], alpha=0.3) for label, color in label_colors.items()]
    plt.legend(handles=legend_patches + [mpatches.Patch(color='tab:blue', label='Data')])

    plt.title(f'Sample {sample_num}')
    plt.xlabel('Time')
    plt.ylabel('Amplitude')
    plt.show()


if __name__ == "__main__":
    unprocessed_label_file = 'data/labels.json'
    unprocessed_value_file = 'data/values.csv'
    output_folder = 'processed_data'

    answer = str(input("Process data? y/n (Y/N): "))
    if answer.lower() == "y":
        gather_data(unprocessed_label_file, unprocessed_value_file, output_folder)

    answer = str(input("Plot a sample? y/n (Y/N): "))
    if answer.lower() == "y":
        sample_num = int(input("Which one? (integer): "))
        plot_sample(output_folder, sample_num)

