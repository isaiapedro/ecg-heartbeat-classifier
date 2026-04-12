# isaiapedro/ecg-heartbeat-classifier
## Overview
This repository provides an ensemble neural network composed of ANN, CNN and LSTM that classifies ECG signals according to different cardiac conditions. The model achieves an ensemble accuracy of 92% on the test set.

## Tech stack
* Primary language: Python
* Deep Learning frameworks: TensorFlow
* Machine Learning libraries: Scikit-learn

## Getting started
1. Clone the repository using `git clone https://github.com/isaiapedro/ecg-heartbeat-classifier.git`
2. Install Docker Desktop and run `docker run -it --rm -p 8888:8888 -v "${pwd}:/tf/notebooks" tensorflow/tensorflow:latest-jupyter` to start the Jupyter Notebook
3. Navigate to the repository directory and run `python model.py` to train the models

## Project layout
The project is organized into several files:
* `model.py`: contains the neural network architectures for ANN, CNN, LSTM, and ensemble
* `preprocessing.py`: contains functions for data preprocessing, filtering, and normalization
* `README.md`: provides an overview of the repository and its contents

## Testing
To run tests, navigate to the repository directory and run `python model.py` to train the models. The accuracy of each model can be evaluated using the `evaluate_model` function in `model.py`.

## Configuration
Environment variables are not explicitly mentioned in the context. However, the `StandardScaler` is used for normalization in the preprocessing pipeline.

## Ensemble
The ensemble model combines the predictions of individual ANN, CNN, and LSTM models to produce a final prediction. The ensemble accuracy can be evaluated using the `ensemble_preds` variable in `model.py`.