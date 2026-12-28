# Reproducible Exploratory Data Analysis: RMS Titanic

## Project Description

A reproducible, configuration-driven exploratory data analysis (EDA) workflow for the Kaggle Titanic – Machine Learning from Disaster dataset (train.csv: 891 rows; test.csv: 418 rows). 
All paths, thresholds, and parameters are stored in configs/pipeline.yaml, with reusable helpers in src/utils.py.

## Install Dependencies

Create and activate a virtual environment, then install the packages in requirements.txt:


```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```


#How to Run data_workflow.ipynb
- Run the notebook from the repository root so relative paths resolve cleanly:
- jupyter lab data_workflow.ipynb
- Execute all cells in order to load the data, run quality audits, generate survival and family/title analyses, and export tables and figures to reports/tables/ and reports/figures/.

#Reproducibility
- Configuration: All file paths, column lists, missingness thresholds, and the random seed (28) are externalized in configs/pipeline.yaml.
- Environment: Dependencies are pinned in requirements.txt (pip freeze > requirements.txt).
- Outputs: Re-running data_workflow.ipynb from top to bottom regenerates all CSV tables and PNG figures in reports/.
