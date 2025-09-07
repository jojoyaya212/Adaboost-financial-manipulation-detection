# AdaBoost Financial Manipulation Detection

## 📌 Overview
This project applies **AdaBoost with Decision Trees** to detect potential financial statement manipulation. The model is trained on Benish model ratios such as DSRI, GMI, AQI, SGI, DEPI, SGAI, ACCR, and LEVI to classify companies as manipulators or non-manipulators.

The workflow includes Exploratory Data Analysis (EDA), feature transformation, handling class imbalance, and rigorous hyperparameter tuning for robust model performance.

---

## 📊 Key Findings
- **Outliers matter**: manipulators often exhibit extreme financial ratios, so outliers were kept.  
- **Low multicollinearity**: VIF values showed no serious correlation issues.  
- **Log transformations** improved skewness for DSRI, SGI, DEPI, SGAI, and LEVI.  
- **Class imbalance** was handled via stratified sampling and balanced class weights.  
- AdaBoost with tuned parameters achieved **ROC AUC > 0.9** on test data.  
- **Feature importance**: DSRI, SGI, and AQI consistently ranked as top predictors.  

---

## 🧪 Methods
1. **Exploratory Data Analysis**  
   - Summary statistics, outlier inspection, scatterplots, correlation heatmap, VIF.  
   - Log transformation to reduce skewness.  

2. **Handling Imbalance**  
   - Stratified train-test split.  
   - `class_weight="balanced"` applied to Decision Trees.  

3. **Models**  
   - **Decision Tree baseline** (depth 1–3).  
   - **AdaBoost classifier** with grid search for:
     - `n_estimators`: [10, 50, 100, 200]  
     - `learning_rate`: [0.005, 0.05, 0.1]  
     - `max_depth`: [2, 3]  
     - `min_samples_leaf`: [10, 15]  

4. **Evaluation Metrics**  
   - ROC AUC, Precision-Recall, F1-score, Balanced Accuracy.  
   - Threshold tuning via **TunedThresholdClassifierCV**.  
   - Out-of-sample validation on untouched dataset.  

---

## 📂 Repository Structure
- **adaboost_final.py** – Python script with full pipeline (EDA, preprocessing, model training, evaluation).  
- **Adaboost_report.pdf** – Detailed project report with methodology, plots, and results.  

---

## ⚙️ Requirements
Install the following dependencies:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
```

---

## 🚀 Usage
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/adaboost-financial-manipulation-detection.git
   cd adaboost-financial-manipulation-detection
   ```
2. Run the analysis:
   ```bash
   python adaboost_final.py
   ```
3. Review results:
   - Classification reports & confusion matrices in console.  
   - Feature importance plots & ROC/PR curves saved as figures.  

---

## 📑 References
- Benish Model financial ratios  
- Scikit-learn AdaBoost & Decision Tree Classifiers  
