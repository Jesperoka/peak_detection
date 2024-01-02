import json
import requests
import csv

def parse_label_json(filename):
    with open(filename, 'r') as file:
        data = json.load(file)
    return data

def get_channel_data_columns(url):
    response = requests.get(url)
    lines = response.text.splitlines()
    reader = csv.reader(lines)
    next(reader, None) 
    data = [[float(item) for item in row[1:5]] for row in reader]  # Process only Channel1 to Channel4
    return data


# TODO: rewamp this function
def generate_dense_labels(samples, num_timepoints):
    labels = {'homoduplex peak': 1, 'heteroduplex peak': 2, 'baseline': 0}
    dense_labels = {}

    def is_labeled_entry(entry):
        return not isinstance(entry, str)

    for sample, segments in samples.items():
        if is_labeled_entry(segments):
            label_array = [labels['baseline']] * num_timepoints  # Initialize with baseline
            for segment in segments:
                start, end = segment['start'], segment['end']
                label_name = segment['timeserieslabels'][0]  # Assuming one label per segment
                label_array[start:end] = [labels[label_name]] * (end - start)
            dense_labels[sample] = label_array
    return dense_labels


def gather_data(unprocessed_label_file: str, unprocessed_value_file: str):
    def is_labeled_entry(entry):
        return not isinstance(entry, str)

    # Load both files
    with open(unprocessed_label_file, mode="r") as file:
        label_json = json.load(file) 
    with open(unprocessed_value_file, mode="r") as file:
        value_urls = csv.reader(file) 

    next(value_urls)

    sample_length = 4000  
    sample_count = 0
    for run, row in zip(label_json, url_csv):
        # TODO: iterate through each row of the url csv file, 
        # which corresponds to one run (one nested JSON) in the label_json file,
        # which is 96 items

        # TODO: each run of the label file has 96 items, each with some labels defined by endpoints

        # TODO: each of the 96 items in one item in the label_json (and in one row of the url csv),
        # has 4 relevant columns of the actual data, and all four columns should be associated to the
        # same dense generated label

        for well_label, data_url in zip(run, row):
            if not is_labeled_entry(well_label): continue

            dense_label =  
            channels = get_channel_data_columns(data_url)

            for channel in channels:
                # TODO: save channel as a sample with a numbered name
                # TODO: save dense label with a correspondingly numbered name
                # (every channel in a single well in a single run has the same label)

                sample_count += 1


# Run script to parse 
if __name__ == "__main__":
    unprocessed_label_file = 'data/labels.json'
    unprocessed_value_file = 'data/values.csv'

    gather_data(unprocessed_label_file, unprocessed_value_file)

            

         




