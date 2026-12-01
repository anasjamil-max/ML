# Lake Pre-Planner: Task Handling Classification
Predicts whether a task given to Lake should be `clarify`, `single` (direct to agent) or `multi` (needs LLM planner).

## Run
```
cd Code
pip install -r requirements.txt
python generate_dataset.py      # optional, CSV already included
jupyter notebook ML_Project.ipynb
```
## Contents
- Code/generate_dataset.py : synthetic data generator (seed 42)
- Code/features.py : 14 engineered features + loader for the 100 real examples
- Code/ML_Project.ipynb : full workflow (EDA, preprocessing, 5 models + baseline, tuning, evaluation, importance, external test)
- Dataset/ : data + Dataset_Information.txt
- Split: 70/30, stratified and grouped by template (no template in both sets). Preprocessing fit on train only (Pipeline).
- Models: Dummy baseline, Logistic Regression, Naive Bayes, Linear SVM, Random Forest, XGBoost, KNN. Python 3.12, scikit-learn 1.9.
