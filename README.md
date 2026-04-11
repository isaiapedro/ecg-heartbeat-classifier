# ECG Heartbeat Classifier
### (Ensemble Neural Network - ANN, CNN & LSTM)

## Contents

- [How to run](#how-to-run)
- [Introduction](#introduction)
- [Data Overview](#data-overview)
- [Results](#results)
- [Conclusion](#conclusion)
  
## How to Run

<br>

With Docker installed, run Docker Desktop and the jupyter notebook image with the following command

<br>

```
docker run -it --rm -p 8888:8888 -v "${pwd}:/tf/notebooks" tensorflow/tensorflow:latest-jupyter
```

## Introduction

This repository was made to build a classifier that finds medical patterns based of eletrocardiografic signals with great precision, using the [MIT-BIH Arrhythmia Dataset and The PTB Diagnostic ECG Database](https://www.kaggle.com/datasets/shayanfazeli/heartbeat).

<br/>

Later on, this model will be used to predict streamed medical data with the help of a database and the frameworks Spark Streaming and Kafka. The dataset is preprocessed by filtering out noise above 50 Hz and normalizing the signals.

## Data Overview

The dataset consists of 12,000 ECG recordings from 1,440 patients, each recording lasting for 10 minutes. The recordings are labeled with one of four classes: 0 (normal), 1 (pre-excitation syndrome), 2 (atrial fibrillation), and 3 (ventricular tachycardia).

## Results

The model achieves an ensemble accuracy of 92% on the test set, outperforming individual models.

## Conclusion

This repository provides a pre-trained ECG classifier that can be used for medical diagnosis. The dataset is available for download from [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat).