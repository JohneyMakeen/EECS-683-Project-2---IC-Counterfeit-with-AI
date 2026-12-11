# EECS 683 Final Project: Image-Based Counterfeit IC Detection Using AI

Objective: The goal of this project is to develop an automated image-analysis system to distinguish authentic integrated circuits (ICs) from counterfeit ICs using a provided image dataset. Students will investigate the effectiveness of AI-based detection techniques, explore methods to improve their performance, and evaluate their robustness and limitations.

## Requirements

Install the dependencies:
```bash
pip install -r requirements.txt
```

## Training a model

A dataset with authentic and counterfeit ICs separated into their respective folders are used to train the model.
```bash
dataset/
├──Authentic/
└──Counterfeit/
```

To train the model:
```bash
python IC.py
```

## Final testing

A hidden test dataset is used to evaluate the model's effectiveness without bias.

Place unseen images in:
```bash
final_test_images/
```

Then run the prediction file:
```bash
python predict.py
```
## Classification results

`final_predictions.csv` (in this folder) lists each image identifier with its predicted label (0 = authentic, 1 = counterfeit). It was produced by training the model with `python IC.py`, copying the 22 validation images (seed 42 split) into `final_test_images/`, and running `python predict.py`. Because no separate test set was provided, the validation images were used as unseen images; the model never trains on them. Results vary slightly between training runs.

In our run, 21 of the 22 predictions were correct (95.5%). The only miss was `C-O-08DIP-46B-D.png`, a counterfeit predicted as authentic.
