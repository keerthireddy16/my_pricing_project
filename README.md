# My Pricing Project

## Overview
This project contains machine learning solutions to predict product prices based on their catalog descriptions. It includes multiple approaches ranging from simple feature extraction to optimized production-ready models.

## Project Structure
- **dataset/**: Contains training and testing data files (`train.csv`, `test.csv`).
- **simple_solution.py**: A baseline model using Random Forest with basic text feature extraction.
- **cpu_optimized_solution.py**: An optimized version of the solution designed for better CPU utilization.
- **optimized_solution_v2.py**: Version 2 of the optimized solution.
- **production_solution.py**: The production-ready solution code.
- **test_out.csv**: The output file containing generated price predictions.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/keerthireddy16/my_pricing_project.git
    cd my_pricing_project
    ```

2.  Create a virtual environment (optional but recommended):
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  Install dependencies:
    ```bash
    pip install pandas numpy scikit-learn
    ```

## Usage

To run the simple baseline solution:
```bash
python simple_solution.py
```

This will:
1.  Load the data from `dataset/`.
2.  Extract features from product descriptions.
3.  Train a Random Forest model.
4.  Generate predictions in `test_out.csv`.

## Solutions
- **Simple Solution**: Extracts basic features like word count, number count, and checks for premium keywords. Uses Random Forest for regression.
