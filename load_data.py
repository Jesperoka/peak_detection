import os
import json
import requests
import csv
import numpy as np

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
    labels = {'homoduplex peak': 1, 'heteroduplex peak': 2, 'baseline': 0}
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
    sample_length = 4000  
    sample_count = 0

    def is_labeled_entry(entry):
        return not isinstance(entry, str)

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
                    print(channel)
                    print(dense_label)
                    input("wait")
                    save_data(channel, dense_label, sample_name, output_folder)
                    sample_count += 1


if __name__ == "__main__":
    unprocessed_label_file = 'data/labels.json'
    unprocessed_value_file = 'data/values.csv'
    output_folder = 'processed_data'

    gather_data(unprocessed_label_file, unprocessed_value_file, output_folder)

