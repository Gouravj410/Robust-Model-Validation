# Robust Model Validation Suite with Regularization Experiments

A reproducible TensorFlow/Keras neural network validation suite that detects overfitting and evaluates the impact of **Dropout**, **L2 Weight Regularization**, and **Early Stopping** on model generalization using the **Breast Cancer Wisconsin Diagnostic Dataset**.

## Project Structure

```text
Robust-Model-Validation/
│
├── notebooks/
│   └── Robust_Model_Validation.ipynb
│
├── figures/
│   ├── baseline_learning_curve.png
│   ├── dropout_learning_curve.png
│   ├── l2_learning_curve.png
│   ├── early_stopping_learning_curve.png
│   ├── combined_learning_curves.png
│   ├── accuracy_comparison.png
│   ├── confusion_matrices.png
│   └── roc_curve_comparison.png
│
├── reports/
│   └── Model_Validation_Report.docx
│
├── requirements.txt
└── README.md
```

## Setup and Installation

1. Ensure Python 3.10+ is installed.
2. Navigate to the project root directory and install dependencies:

```bash
cd Robust-Model-Validation
pip install -r requirements.txt
```

## Execution Instructions

### Option 1: Interactive Jupyter Notebook
```bash
jupyter notebook notebooks/Robust_Model_Validation.ipynb
```
Run all cells sequentially from top to bottom (`Kernel -> Restart & Run All`).

### Option 2: Headless Execution
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Robust_Model_Validation.ipynb
```

## Key Experimental Findings

- **Dataset**: 569 samples, 30 features (212 malignant, 357 benign; 0 missing values, 0 duplicates).
- **Split**: Stratified 70% Train (398) / 15% Validation (85) / 15% Test (86) with `StandardScaler` fit strictly on training data (`random_state=42`).
- **Best Performing Model**: **Early Stopping Model** (stopped at epoch 39, restored best weights from epoch 29):
  - **Lowest Test Loss**: `0.0884` (vs. `0.1357` Baseline, `0.1345` Dropout, `0.1361` L2)
  - **Highest ROC-AUC**: `0.9942` (vs. `0.9907` Baseline/Dropout, `0.9896` L2)
  - **Test Accuracy**: `0.9651` (Precision: `0.9811`, Recall: `0.9630`, F1-Score: `0.9720`)
  - **Tightest Train–Validation Loss Gap**: `0.0099`
