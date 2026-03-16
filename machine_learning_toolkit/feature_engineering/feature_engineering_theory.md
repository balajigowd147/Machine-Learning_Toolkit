# Feature Engineering

Feature engineering is the process of transforming raw data into useful features that improve machine learning model performance.

Common techniques include **encoding, feature scaling, feature transformation, discretization, and feature selection**.

Visualization plays an important role in feature engineering because it helps us **understand the data distribution and decide which transformation to apply**.

---

# 1. Encoding

Encoding converts **categorical data into numerical values** so machine learning algorithms can process them.

### One Hot Encoding

Used when categorical variables **do not have any order**.

Example:
Color → Red, Blue, Green

One Hot Encoding creates separate binary columns for each category.

Common use cases:

* City
* Country
* Product category

Transformer used:
`sklearn.preprocessing.OneHotEncoder`

**Useful Visualizations**

* Count Plot
* Bar Plot

These plots show the **frequency of each category** in the dataset.

---

### Label Encoding

Converts categories into **integer labels**.

Example:

Low → 0
Medium → 1
High → 2

Usually used for **target variables**.

Transformer used:
`sklearn.preprocessing.LabelEncoder`

**Useful Visualizations**

* Count Plot
* Bar Plot

These help observe how categorical labels are distributed.

---

### Ordinal Encoding

Used when categorical data has a **natural order**.

Example:

Low < Medium < High

Encoded as:

Low → 0
Medium → 1
High → 2

Transformer used:
`sklearn.preprocessing.OrdinalEncoder`

**Useful Visualizations**

* Bar Plot
* Box Plot (Category vs Numerical Feature)

These help analyze ordered relationships between categories.

---

# 2. Feature Scaling

Feature scaling brings numerical features into a **similar range**.
This is important for algorithms that rely on **distance calculations**.

Examples of such algorithms:

* KNN
* SVM
* Logistic Regression
* Neural Networks

---

### Standardization (StandardScaler)

Standardization transforms features so that:

Mean = 0
Standard Deviation = 1

Formula:

(X − Mean) / Standard Deviation

Used when data is **approximately normally distributed**.

Transformer used:
`sklearn.preprocessing.StandardScaler`

**Useful Visualizations**

* Histogram
* Density Plot
* QQ Plot

These plots help verify whether the data follows a **normal distribution**.

---

### Min-Max Scaling (MinMaxScaler)

Scales data between **0 and 1**.

Formula:

(X − Xmin) / (Xmax − Xmin)

Used when we want to **preserve the shape of the distribution**.

Transformer used:
`sklearn.preprocessing.MinMaxScaler`

**Useful Visualizations**

* Histogram
* Box Plot
* Before vs After Scaling Plot

These help observe how the feature range changes after scaling.

---

### Robust Scaling (RobustScaler)

Uses **median and interquartile range** instead of mean.

Useful when the dataset contains **many outliers**.

Transformer used:
`sklearn.preprocessing.RobustScaler`

**Useful Visualizations**

* Box Plot
* Histogram

These help detect **outliers** in the dataset.

---

# 3. Feature Transformation

Feature transformation helps **reduce skewness and stabilize variance**.

---

### Function Transformer

Allows applying **custom mathematical transformations** to data.

Common transformations:

* Log transformation
* Square root transformation
* Reciprocal transformation

Used when data is **skewed or contains large values**.

Transformer used:
`sklearn.preprocessing.FunctionTransformer`

**Useful Visualizations**

* Histogram
* Density Plot
* Box Plot

These plots help observe **skewness in the data**.

---

### Power Transformer

Transforms features so that they become **more normally distributed**.

Transformer used:
`sklearn.preprocessing.PowerTransformer`

Two common methods:

---

### Box-Cox Transformation

Works only when data contains **positive values**.

Example use cases:

* Income
* Population
* House prices

**Useful Visualizations**

* Histogram
* QQ Plot
* Density Plot

These help verify whether the distribution becomes **closer to normal** after transformation.

---

### Yeo-Johnson Transformation

Works with:

* Positive values
* Zero values
* Negative values

More flexible than Box-Cox.

**Useful Visualizations**

* Histogram
* QQ Plot
* Density Plot

Used to check if the transformed data follows a **normal distribution**.

---

# 4. Discretization (Binning)

Discretization converts **continuous numerical values into intervals (bins)**.

Example:

Age →

0–18
18–35
35–60
60+

Transformer used:
`sklearn.preprocessing.KBinsDiscretizer`

Types of binning:

---

### Uniform Binning

Bins have **equal width ranges**.

---

### Quantile Binning

Each bin contains **equal number of observations**.

---

### KMeans Binning

Bins are created using **clustering techniques**.

**Useful Visualizations**

* Histogram
* Bar Plot
* Box Plot

These help visualize how numerical values are grouped into bins.

---

# 5. Feature Selection

Feature selection identifies the **most important features** and removes unnecessary ones.

Benefits:

* Improves model performance
* Reduces overfitting
* Decreases training time

---

### Variance Threshold

Removes features with **very low variance** (almost constant values).

Transformer used:
`sklearn.feature_selection.VarianceThreshold`

**Useful Visualizations**

* Variance Plot
* Histogram

These help identify features with **very little variation**.

---

### Chi-Square Test

Measures the relationship between **categorical features and the target variable**.

Commonly used for **classification problems**.

Transformer used:
`sklearn.feature_selection.SelectKBest`

**Useful Visualizations**

* Bar Plot
* Heatmap

These help visualize **dependency between variables**.

---

### ANOVA (F-Test)

Used to measure the relationship between **numerical features and a categorical target variable**.

Helps select features that strongly influence the target.

Transformer used:
`sklearn.feature_selection.f_classif`

**Useful Visualizations**

* Box Plot
* Scatter Plot
* Correlation Heatmap

These help analyze how features influence the target variable.

---

# Summary

Feature engineering improves machine learning models by preparing data in the right format.

Main categories:

1. Encoding – convert categorical data to numerical values
2. Feature Scaling – normalize feature ranges
3. Feature Transformation – reduce skewness in data
4. Discretization – convert continuous values into bins
5. Feature Selection – choose the most relevant features

Visualization techniques such as **histograms, box plots, scatter plots, count plots, QQ plots, and heatmaps** help understand the data and decide which feature engineering method should be applied.
