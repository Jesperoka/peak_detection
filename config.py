"""
Config file for setting convenience constants, if any of these can not be constant,
then the data loading script needs to be modified.
"""

SAMPLE_LENGTH = 3400 # approximately correct, works as longs as peaks are not at the end of samples
NUM_TIME_WINDOWS = 34 # number of windows to split a sample into before feature extraction and context detection
NUM_CLASSES = 4 # baseline, homoduplex, heteroduplex, primer
DATA_FOLDER = "processed_data"
