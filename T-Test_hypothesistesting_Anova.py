import pandas as pd
dataset = pd.read_csv('preprocessed.csv')
print(dataset.isna().sum())

#----------------------------------------------------
# Independent Sample - Unpaired T-test
# <Different group(Male, female) but same condition(salary)>
#----------------------------------------------------
# ttest_ind is a function from the scipy.stats module that performs an independent two-sample t-test. 
# It is used to compare the means of two independent groups to determine if there is a statistically significant difference between them. 
# In this code, we are comparing the salaries
from scipy.stats import ttest_ind 
dataset = dataset.dropna().copy()  # Drop rows with missing values to avoid errors in t-test
male = dataset[dataset['gender'] == 'M']['salary']
female = dataset[dataset['gender'] == 'F']['salary']
ttest_ind_result = ttest_ind(male, female)
print("\n Unpaired T-test Result:")
print("T-statistic:", ttest_ind_result.statistic)
print("P-value:", ttest_ind_result.pvalue)
if ttest_ind_result.pvalue < 0.05:
    print("Reject H0")
    print("salary is significantly different between male and female")
else:
    print("Fail to Reject H0")
    print("No significant difference in salary between male and female")

#----------------------------------------------------
# Dependent Sample - Paired T-test
# <Same group(Male) but different condition(ssc_p, hsc_p)>
#----------------------------------------------------
# ttest_rel is a function from the scipy.stats module that performs a paired t-test. 
# It is used to compare the means of two related groups to determine if there is a statistically significant difference between them.
from scipy.stats import ttest_rel
male = dataset[dataset['gender'] == 'M']['ssc_p']
male1 = dataset[dataset['gender'] == 'M']['hsc_p']
ttest_rel_result = ttest_rel(male, male1)
print("\nPaired T-test Result:")
print("T-statistic:", ttest_rel_result.statistic)
print("P-value:", ttest_rel_result.pvalue)
if ttest_rel_result.pvalue < 0.05:
    print("Reject H0")
    print("ssc percentage and hsc percentage of male students differ significantly")
else:
    print("Fail to Reject H0")
    print("No significant difference in ssc percentage and hsc percentage of male students")
#----------------------------------------------------
# Assignment - 1
# Independent Sample - Unpaired T-test
# <Different group(Commerce, Science) but same condition(mba_p)>
#----------------------------------------------------
from scipy.stats import ttest_ind 
dataset = dataset.dropna().copy() 
Commerce = dataset[dataset['hsc_s'] == 'Commerce']['mba_p']
Science = dataset[dataset['hsc_s'] == 'Science']['mba_p']
ttest_ind_result1 = ttest_ind(Commerce, Science)
print("\n Unpaired T-test Result - check if the mba percentage of Commerce and Science students are same:")
print("T-statistic:", ttest_ind_result1.statistic)
print("P-value:", ttest_ind_result1.pvalue)
if ttest_ind_result1.pvalue < 0.05:
    print("Reject H0")
    print("mba percentage of Commerce and Science students differ significantly")
else:
    print("Fail to Reject H0")
    print("No significant difference in mba percentage of Commerce and Science students")

#----------------------------------------------------
# Assignment - 2
# Dependent Sample - Paired T-test
# <Same group(Commerce) but different condition(mba_p, etest_p)>
#----------------------------------------------------
from scipy.stats import ttest_rel
Commerce1 = dataset[dataset['hsc_s'] == 'Commerce']['mba_p']
Commerce2 = dataset[dataset['hsc_s'] == 'Commerce']['etest_p']
ttest_rel_result2 = ttest_rel(Commerce1, Commerce2)
print("\nPaired T-test Result: check if the mba percentage and etest percentage of Commerce students are same:")
print("T-statistic:", ttest_rel_result2.statistic)
print("P-value:", ttest_rel_result2.pvalue)
if ttest_rel_result2.pvalue < 0.05:
    print("Reject H0")
    print("mba and etest percentage of Commerce students differ significantly")
else:
    print("Fail to Reject H0")
    print("No significant difference in mba and etest percentage of Commerce students")

#----------------------------------------------------
# One-Way-Anova
#----------------------------------------------------

import scipy.stats as stats
commerce = dataset[dataset['hsc_s'] == 'Commerce']['mba_p']
science = dataset[dataset['hsc_s'] == 'Science']['mba_p']
arts = dataset[dataset['hsc_s'] == 'Arts']['mba_p']
result = stats.f_oneway(commerce,science,arts)
print("\nANOVA Result")
print("F-statistic:", result.statistic)
print("P-value:", result.pvalue)
# Decision
if result.pvalue < 0.05:
    print("Reject H0")
    print("MBA scores differ significantly across HSC streams")
else:
    print("Fail to Reject H0")
    print("No significant difference in MBA scores across HSC streams")

# ----------------------------------------------------
# two-way ANOVA
# ----------------------------------------------------
import statsmodels.api as sm
from statsmodels.formula.api import ols

model = ols('mba_p ~ C(hsc_s) + C(gender) + C(hsc_s):C(gender)', data=dataset).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

print("\nTwo-Way ANOVA Result")
print(anova_table)



