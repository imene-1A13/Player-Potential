#  Player Potential Prediction – Random Forest Regression

A machine learning project that predicts a player's performance **potential score** using a Random Forest Regressor, built with Python and scikit-learn.

##  Project Overview

This project implements an end-to-end machine learning pipeline to predict a numeric "potential" score for players based on a set of performance-related features. The workflow covers data cleaning, exploratory analysis, model training, evaluation, and prediction on new data.

## Tech Stack

- **Python**
- **Pandas** – data manipulation and cleaning
- **NumPy** – numerical computations
- **Scikit-learn** – model training and evaluation (Random Forest Regressor)
- **Matplotlib** – data visualization
- **Pickle** – model serialization

##  Workflow

1. **Data Loading & Cleaning**
   - Loaded dataset from CSV (semicolon-separated)
   - Checked data types and handled missing values
   - Explored data with `describe()` and `info()`

2. **Feature Engineering**
   - Separated the target variable (`potentiel`) from input features
   - Converted data to NumPy arrays for model training

3. **Train/Test Split**
   - Split data into 75% training / 25% testing sets (`random_state=42` for reproducibility)

4. **Model Training**
   - Trained a `RandomForestRegressor` with 400 estimators

5. **Model Evaluation**
   - Calculated Mean Absolute Error (MAE)
   - Computed a precision metric based on Mean Absolute Percentage Error (MAPE)
   - Compared actual vs. predicted values

6. **Feature Importance Analysis**
   - Identified which variables most influence predictions
   - Visualized results with a bar chart

7. **Visualization**
   - Plotted actual vs. predicted values to visually assess model performance

8. **Prediction on New Data**
   - Tested the trained model on a new, unseen data sample

9. **Model Persistence**
   - Saved the trained model using `pickle` for future reuse

## Results

The model was evaluated using Mean Absolute Error and a custom precision score derived from MAPE. Feature importance analysis revealed the key variables driving the predictions (see notebook for full details and visualizations).

##  How to Run

1. Clone the repository:
```bash
   git clone https://github.com/imene-1A13/Player-Potential.git
   cd Player-Potential/ML
```

2. Install dependencies:
```bash
   pip install pandas numpy scikit-learn matplotlib
```

3. Open the notebook:
```bash
   jupyter notebook testml.ipynb
```

##  Repository Structure
Player-Potential/
└── ML/
├── testml.ipynb          # Main notebook with full pipeline
├── random.csv             # Dataset
└── model_regression.okl   # Serialized trained model
