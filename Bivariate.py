#---------------------------------------
#Covariance and Correlation Matrix
#---------------------------------------
import pandas as pd
dataset = pd.read_csv('preprocessed.csv')
print(dataset.isna().sum())
#remove the sl_no column because it is an identifier, not a meaningful feature.
dataset = dataset.drop(columns=['sl_no'])
quan = []
qual = []
for ColumnName in dataset.columns:
    if dataset[ColumnName].dtype == 'O' or dataset[ColumnName].dtype == 'string':
        qual.append(ColumnName)
    else:
        quan.append(ColumnName)
print("Quantitative Features:", quan)
print("Qualitative Features:", qual)
print("Covariance Matrix:")
print(dataset[quan].cov())
print("Correlation Matrix:")
print(dataset[quan].corr())

#displays the pairplot of the quantitative features in the dataset. It is a useful visualization to understand the relationships 
# between different quantitative features and to identify any potential correlations or patterns in the data.
print("Pairplot:")
import seaborn as sns
import matplotlib.pyplot as plt
sns.pairplot(dataset[quan])
plt.show()
#--------------------------------------------
#Calculating Variance Inflation Factor (VIF)
#--------------------------------------------

#calculates the Variance Inflation Factor (VIF) for each feature in the dataset. VIF is a measure of how much the variance 
# of a regression coefficient is inflated due to multicollinearity with other features. A high VIF indicates that a feature is 
# highly correlated with other features, which can lead to issues in regression analysis.
from statsmodels.stats.outliers_influence import variance_inflation_factor
def calculate_vif(X): 
    vif = pd.DataFrame()
    vif["variables"] = X.columns
    vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return(vif)

if 'salary' in quan:
    X = dataset[quan].drop(columns=['salary'])
else:
    X = dataset[quan]

vif_data = calculate_vif(X)

print("\nVariance Inflation Factor (VIF):")
print(vif_data)