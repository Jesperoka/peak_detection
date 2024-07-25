"""
Config file for setting convenience constants, if any of these can not be constant,
then the data loading script needs to be modified.
"""
from dataclasses import dataclass
from torch import device

@dataclass(frozen=True)
class Config:
    SAMPLE_LENGTH = 3400 # approximately correct, works as longs as peaks are not at the end of samples
    NUM_TIME_WINDOWS = 100 # number of windows to split a sample into before feature extraction and context detection
    NUM_CLASSES = 4 # baseline, homoduplex, heteroduplex, primer
    CLASS_WEIGHTS = [0.01, 1.0, 1.0, 0.5] # class weights for loss function
    DATA_FOLDER = "processed_data"
    DEVICE = device("cuda")

assert len(Config.CLASS_WEIGHTS) == Config.NUM_CLASSES
