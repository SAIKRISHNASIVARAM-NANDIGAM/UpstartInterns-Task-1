# AI & ML Internship – Task 1
## Data Cleaning and Preprocessing

### Project Overview
This project focuses on cleaning and preprocessing the Titanic dataset using Python. The objective is to prepare raw data for machine learning by handling missing values, encoding categorical variables, standardizing numerical features, and removing outliers.

### Dataset
**Dataset:** Titanic-Dataset.csv

The dataset contains passenger information, including age, gender, passenger class, fare, and survival status.

### Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Steps Performed

1. **Data Exploration:** Examined the dataset, data types, statistical summary, and missing values.
2. **Missing Value Handling:** Filled missing Age values using the median and Embarked values using the mode.
3. **Column Removal:** Removed Cabin because it contained many missing values. Also removed PassengerId, Name, and Ticket.
4. **Outlier Detection:** Used boxplots to visualize outliers in Age and Fare.
5. **Outlier Removal:** Applied the Interquartile Range (IQR) method to remove outliers.
6. **Categorical Encoding:** Used one-hot encoding for Sex and Embarked.
7. **Feature Scaling:** Applied StandardScaler to numerical features.
8. **Export:** Saved the cleaned dataset as Titanic-preprocessed.csv.

### Project Files

- `Titanic-Dataset.csv` – Original dataset.
- `preprocessing.py` – Python preprocessing code.
- `Titanic-preprocessed.csv` – Cleaned and processed dataset.
- `boxplots_before.png` – Boxplots before outlier removal.
- `boxplots_after.png` – Boxplots after outlier removal.

### How to Run

1. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

2. Keep the original dataset and Python script in the same folder.

3. Run the Python script:

   ```bash
   python preprocessing.py
   ```

4. The processed CSV file and boxplot images will be generated automatically.

### Conclusion
The Titanic dataset was successfully cleaned and preprocessed. Missing values were handled, categorical variables were encoded, numerical features were standardized, and outliers were removed using the IQR method.