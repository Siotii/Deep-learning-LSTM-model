# Activity recognition with an LSTM

This VS Code project trains an LSTM on the public CSV and evaluates it on the separate group CSV. It uses exactly the 12 requested movement features as model inputs and `activity` as the target (`walking`, `running`, `cycling`). IDs, timestamps and metadata are excluded from the model input. Where available, trajectory/track IDs and time or segment order are used only to assemble each row's preceding history.

## Dataset check

The supplied public CSV has 127,874 rows: walking 84,134, cycling 43,690 and running 50. The supplied group CSV has 25 rows: walking 13, cycling 10 and running 2. Both files contain the 12 requested features and `activity`. The group CSV also has a `label` column (`walk`/`run`); the model uses the canonical `activity` column.

The group set is very small, especially for running. Treat its metrics as an initial check, not a reliable estimate of performance on future users. The public set also has very few running examples, so the model may struggle to learn that class.

## Dataset files and GitHub

The CSV datasets are shared separately and are not included in this GitHub project. The public dataset is too large to upload through GitHub's website, and the group dataset may contain personal location data. After receiving the files, place `geolife_public_dataset_final.csv` and `Group_Dataset.csv` in the same folder as `train_eval.py`, or pass their locations with `--train-csv` and `--test-csv` when running the script.

## Open and run in VS Code

1. Open this folder in VS Code and select a Python interpreter.
2. In the integrated terminal, create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Put both CSV files beside `train_eval.py`. Run `train_eval.py` from the Run and Debug panel, or use:

   ```powershell
   python train_eval.py --output-dir outputs
   ```

The script defaults to CSV files beside itself. Use `--sequence-length 5` to change the history length, `--epochs 30` to change the epoch limit, or pass `--train-csv` and `--test-csv` to use files elsewhere. Training uses an 80/20 trajectory-level split for validation, standardizes features using only the public training data, applies class weights, and stops early if validation loss stalls. It then reports metrics on the group dataset.

## Output files

- `outputs/group_predictions.csv`: original group rows plus `predicted_activity` for review.
- `outputs/evaluation_report.json`: per-class precision/recall/F1 and confusion matrix.
- `outputs/confusion_matrix.png`: heatmap showing correct and incorrect predictions by true and predicted activity.
- `outputs/class_metrics.png`: per-activity precision, recall and F1 chart.
- `outputs/training_validation_loss.png`: training and validation loss by epoch.
- `outputs/actual_vs_predicted.png` and `outputs/actual_vs_predicted.csv`: row-by-row comparison of the actual and predicted activities.
- `outputs/activity_lstm.pt`: saved PyTorch model weights and preprocessing parameters.

The prediction CSV keeps the original metadata columns to make results traceable; none are fed into the model. Sequence histories are assembled within a public trajectory/activity interval or a group user/track and ordered by time/segment, so windows do not cross those boundaries. With sequence length 5 and only 25 group rows, the test metrics describe predictions for those rows only.
