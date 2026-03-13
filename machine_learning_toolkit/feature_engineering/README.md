Feature Engineering ---

Feature engineering is the process of transforming raw data into useful features that improve machine learning model performance.

Common techniques include encoding, feature scaling, feature transformation, discretization, and feature selection.

1. Encoding

Encoding converts categorical data into numerical values so machine learning algorithms can process them.

• One Hot Encoding – Used when categorical variables do not have any order (example: color, city, country).

• Label Encoding – Converts categories into integer labels, often used for target variables.

• Ordinal Encoding – Used when categorical data has a natural order (example: low < medium < high).

2. Feature Scaling

Feature scaling brings numerical features to a similar range, which is important for algorithms like KNN, SVM, and Gradient Descent.

• Standardization – Used when data follows approximately normal distribution.
Formula: (Xi − Mean) / Standard Deviation

• Min-Max Scaling – Used when we want to scale values between 0 and 1 while preserving distribution.
Formula: (Xi − Xmin) / (Xmax − Xmin)

3. Feature Transformation

Feature transformation is used to reduce skewness or handle non-linear relationships in numerical data.

• Log Transformation – Used when data is highly right-skewed (example: income, population).

• Square Root Transformation – Used to reduce moderate skewness.

• Reciprocal Transformation – Used when data contains very large values or extreme skewness.

4. Discretization (Binning)

Discretization converts continuous numerical values into categorical intervals (bins).

• Uniform Binning – Used when bins should have equal width ranges.

• Quantile Binning – Used when bins should contain equal number of observations.

• KMeans Binning – Used when bins should be formed using similarity between data points (clustering).

5. Feature Selection

Feature selection is used to select the most relevant features and remove unnecessary ones to improve model performance.

• Variance Threshold – Removes features that have very low variance (almost constant values).

• Chi-Square Test – Used to measure dependency between categorical features and the target variable.

• ANOVA (F-Test) – Used to determine relationship between numerical features and the target variable.