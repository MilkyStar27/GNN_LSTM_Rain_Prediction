# GNN_LSTM_Rain_Prediction
To run on your computer run the following command in your teminal:
pip install pandas numpy scikit-learn matplotlib torch tabulate

Download rainForcast.ipynb
Then, download rain_prediction_GNN_LSTM.py
Next, download the file Peachtree_365.csv
Run rainForcast.ipynb in VS Code. This file uses 80/20 split and exponential distance weights.
Finally, run the python file rain_prediction_GNN_LSTM.py in VS Code. Code uses import random, so results may vary from what was presented after model training.

Running the python file will create the project directory: outputs_comparison. This directory will store  generated output files.

This will include the files: overall_performance.csv - overall metrics for all 3 models, station_performance.csv - Metrics for each model at each station, performance_tables.md - Ready-to-use Markdown performance tables, test_predictions_all_models.csv - Actual and predicted rainfall for every model, confusion_matrices.png - Comparison of all four confusion matrices, roc_comparison.png - ROC curves for all models, classification_reports.txt - Precision, recall, F1 by class, *_loss.png - Training and validation loss for neural models, *.pth - Saved neural network model weights, and experiment_info.txt - Experiment configuration and date ranges
