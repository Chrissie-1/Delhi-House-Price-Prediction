# -*- coding: utf-8 -*-
# Auto-converted from Jupyter Notebook (.ipynb)
# Source: Delhi House Price Prediction.ipynb

# %% [markdown] (cell 1)
# # Delhi House Price Prediction

# %% [markdown] (cell 2)
# The aim of this project to predict the price of the houses in Delhi, in various localities, based on the data present in the dataset. The dataset is from Kaggle. The project aims to predicts the house price, by analysing the features such as area, number of bedrooms, locality and many more. The dataset has 1259 rows and 11 columns.
# 
# ### Data Dictionary
# | Column Name | Description |
# | --- | --- |
# | Area | Area of the house in square feet |
# | BHK | Number of bedrooms |
# | Bathroom | Number of bathrooms |
# | Furnishing | Furnishing status |
# | Locality | Locality of the house |
# | Parking | Number of parking available|
# | Price | Price of the house in INR |
# | Status | property's status as in 'ready to move' or still under construction |
# | Transaction | Its a new property or being re-sold |
# | Type | Type of the property |
# | Per_Sqft | Price per square feet |

# %% (cell 3)
# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# %% (cell 4)
# Loading the dataset
df = pd.read_csv('MagicBricks.csv')
df.head()

# %% [markdown] (cell 5)
# ## Data Preprocessing 1

# %% (cell 6)
# Checking the shape of the dataset
df.shape

# %% (cell 7)
# Checking for null/missing values
df.isnull().sum()

# %% [markdown] (cell 8)
# The dataset has five columns with missing values - Parking, Bathroom, Furnishing, Type and Per_Sqft. Finding value for Per_Sqft is quite easy. We have to divide Price by Area to get Per_Sqft. To find the missing values in Parking, Bathroom, Furnishing and Type, I will replace the missing values with the mode of them.

# %% (cell 9)
# Replacing missing value in Per_Sqft
df['Per_Sqft'] = df['Per_Sqft'].fillna(df['Price']/df['Area'])

# %% (cell 10)
# Replacing missing values in Parking, Bathroom, Furnishing and Type
df['Parking'].fillna(df['Parking'].mode()[0], inplace=True)
df['Bathroom'].fillna(df['Bathroom'].mode()[0], inplace=True)
df['Furnishing'].fillna(df['Furnishing'].mode()[0], inplace=True)
df['Type'].fillna(df['Type'].mode()[0], inplace=True)

# %% (cell 11)
# Checking for missing values
df.isnull().sum()

# %% [markdown] (cell 12)
# Checking datatype of each column

# %% (cell 13)
df.dtypes

# %% [markdown] (cell 14)
# Parking and Number of bathrooms, cam't be in float so, converting them into integer

# %% (cell 15)
# Type casting
df[['Parking', 'Bathroom']].astype('int64')

# %% [markdown] (cell 16)
# Unique value count in each column

# %% (cell 17)
# Unique value count
df.nunique()

# %% [markdown] (cell 18)
# Value count for each value in each variable

# %% (cell 19)
# Value count for each value
print(df['Area'].value_counts(),'\n', df['BHK'].value_counts(),'\n', df['Bathroom'].value_counts(),'\n', df['Parking'].value_counts(),'\n', df['Furnishing'].value_counts(),'\n', df['Status'].value_counts(),'\n', df['Transaction'].value_counts(),'\n', df['Type'].value_counts(),'\n', df['Per_Sqft'].value_counts())

# %% [markdown] (cell 20)
# #### Adding new area column in Sq Yards for better understanding of area

# %% (cell 21)
df['Area_Yards'] = df['Area']/9

# %% [markdown] (cell 22)
# ### Grouping the House Locality

# %% (cell 23)
# Unique Localities
df['Locality'].unique()

# %% [markdown] (cell 24)
# Since there are so many localities in the dataset, I have decided to take only top 10 localities and list the remaining localities as 'other' in the dataset. It will help in analysing the locality of the house in a better way.

# %% (cell 25)
def grp_local(locality):
    locality = locality.lower() # avoid case sensitive
    if 'rohini' in locality:
        return 'Rohini Sector'
    elif 'dwarka' in locality:
        return 'Dwarka Sector'
    elif 'shahdara' in locality:
        return 'Shahdara'
    elif 'vasant' in locality:
        return 'Vasant Kunj'
    elif 'paschim' in locality:
        return 'Paschim Vihar'
    elif 'alaknanda' in locality:
        return 'Alaknanda'
    elif 'vasundhar' in locality:
        return 'Vasundhara Enclave'
    elif 'punjabi' in locality:
        return 'Punjabi Bagh'
    elif 'kalkaji' in locality:
        return 'Kalkaji'
    elif 'lajpat' in locality:
        return 'Lajpat Nagar'
    else:
        return 'Other'

df['Locality'] = df['Locality'].apply(grp_local)

# %% (cell 26)
df['Locality'].value_counts()

# %% (cell 27)
# Using Z - score to remove outliers
from scipy import stats
# Z score
z = np.abs(stats.zscore(df[df.dtypes[df.dtypes != 'object'].index]))
# Removing outliers
df = df[(z < 3).all(axis=1)]

# %% [markdown] (cell 28)
# Descriptive Statistics

# %% (cell 29)
# Checking descriptive satistics of the data
df.describe()

# %% (cell 30)
df.head(10)

# %% [markdown] (cell 31)
# ## Exploratory Data Analysis
# 
# In the exploratory data analysis, I will be looking at the data and try to undersatnd the data. I will begin by looking at the distribution of data across the dataset, followed by visualizing the data to understand the relationship between the features and the target variable.

# %% [markdown] (cell 32)
# ### Area of Houses

# %% (cell 33)
sns.histplot(x = df['Area_Yards'],  kde = True, bins = 50).set_title('Area in Yards')

# %% [markdown] (cell 34)
# Lookking at the distribution of Area if houses in delhi most of the houses have area between 80 - 200 sq. yards. This means that most of the houses in delhi are small houses and there are few house having area near 300 sq yards. Whereas thery are very few houses having area more than 400 sq yards. This representation helps us to know about availability of space in delhi.

# %% [markdown] (cell 35)
# ### BHK

# %% (cell 36)
sns.countplot(x = 'BHK', data = df).set_title('BHK')

# %% [markdown] (cell 37)
# BHK - Bedroom Hall Kitchen. From this graph we can get a little idea about the design of most of houses in delhi. Most of houses are 3 BHK followed by 2, 4, 1 and 5 BHK houses. Majority of the houses have area between 80-200 sq. yards. Houses with area near 200 yards can have maximum 3 bedrooms, for houses with area near 100 can have 2 bedrooms and 1 bedroom for houses with area less than 80 sq yards. Moreover whoses having area more than 300 are less in number so the count of 4BHK and 5BHK. Thus, there is a relation between the BHK and area of house, with this relation we can get a idea about the structure of houses.

# %% [markdown] (cell 38)
# ### Bathroom Count

# %% (cell 39)
sns.countplot(x = 'Bathroom', data = df).set_title('Bathroom')

# %% [markdown] (cell 40)
# Majority of the houses have 2 bathrooms which, is quite obvious. However there some houses having 3 or more than 3 bathrooms, which is means these houses are quite big and spacious to have 3 or more bathrooms. Smaller houses usually have 1 bathroom.

# %% [markdown] (cell 41)
# ### Furnishing

# %% (cell 42)
sns.countplot(x='Furnishing',data=df).set_title('Furnishing')

# %% [markdown] (cell 43)
# Delhi is very close captial of India, New Delhi and many people migrate from various regions of the country mostly for employment reasons to this region. As these people look for accomodations, the furnishing of the houses play a major role. People who are migrationg from huge distances cannot afford to move their furniture and other household items. Hence, they look for fully furnished houses. Similarly the people from neighbouring states might prefer semi-furnished houses, whereas Delhi locals who are moving to some other reason might prefer unfurnished houses. Hence, the furnishing of the house plays a major role in the price of the house. Hence, we have included this feature in our dataset

# %% [markdown] (cell 44)
# ### Locality

# %% (cell 45)
sns.countplot(x = 'Locality', data = df).set_title('Locality')
plt.xticks(rotation = 90)

# %% [markdown] (cell 46)
# Since there are so many localities ans address in the dataset, I have group nearly half of them in the top ten localities (count wise), and the remaining localities are grouped as 'Others'. Upon visualizing the locality on the graph, we can se that after the 'Other' category, the Dwarka Sector has highest number of houses followed by Lajpat Naagr and Rohini Sector. From this info, I assume that these localities aare good to settle in Delhi. In addition to that localities such as Shahdara and Alaknanda are have significant number of houses as well. So, these localities are also good to settle in Delhi.

# %% [markdown] (cell 47)
# ### Parking

# %% (cell 48)
sns.countplot(x = 'Parking', data = df).set_title('Parking')

# %% [markdown] (cell 49)
# Majority of the houses in Delhi has one car parking which is quite common. Few of the houses have enough space for two car parking and very few houses have more than two car parking space. We can relate this graph to the graph with house area, where majority of the houses have area between 100 -200 sq. yards. So, it is quite obvious than these house will have one car parking space. The houses with area more than 200 sq. yards will have more than one car parking space.

# %% [markdown] (cell 50)
# ### Status

# %% (cell 51)
sns.countplot(x = 'Status', data = df).set_title('Status of the Property')

# %% [markdown] (cell 52)
# Most of the houses are ready to move and actively looking for buyers. Very few houses are still under construction and would be ready to move soon. 

# %% [markdown] (cell 53)
# ### Transaction Type

# %% (cell 54)
sns.countplot(x='Transaction', data=df).set_title('Transaction Type')

# %% [markdown] (cell 55)
# A huge number of houses are resale type, which means a lot of people are moving out of Delhi. This could be due to the high pollution levels or some other reason. This could be a good opportunity for people who are looking to buy a house in Delhi. Nearly 430 houses are new property houses which are built with only purpose to be commericially sold.

# %% [markdown] (cell 56)
# ### House Type

# %% (cell 57)
sns.countplot(x='Type',data=df).set_title('Type of House')

# %% [markdown] (cell 58)
# Most of the houses are builder floor which means people like to live in independent houses rather than apartments, due to the privacy and space they get in independent houses.

# %% [markdown] (cell 59)
# Till now, I have visualize the distribution of data across variables in the dataset. Now, I will be looking at the realtion between the target variable i.e Price and independent variables.

# %% [markdown] (cell 60)
# ### Area and Price

# %% (cell 61)
sns.scatterplot(x = 'Area_Yards', y = 'Price', data = df)

# %% [markdown] (cell 62)
# The scatterplot graph has trend of increase in price with increase in area, which is obvious. However, there are some houses whose price is lower as compared to other with similar area, which means there are several other factors which affects price of the house.

# %% [markdown] (cell 63)
# ### BHK and Price

# %% (cell 64)
sns.boxplot(x = 'BHK', y = 'Price', data = df).set_title('BHK vs Price')

# %% [markdown] (cell 65)
# From this boxplot, we get to know about the relation between the price of the house and the BHK count. We can see that the price of the house increases with the increase in the BHK count, which evident from the fact that 5 BHK houses have the highes median price i.e. nearly 7,00,00,000 INR followed by 4 BHK houses with median price of nearly 4,00,00,000 INR. Incomparison to that, 3BHK houses have median price near about 1 crore INR and 2BHK houses have median price of nearly 50,00,000 INR. The 1BHK houses have the lowest median price of nearly 30,00,000 INR.

# %% [markdown] (cell 66)
# ### Bathroom count and Price

# %% (cell 67)
sns.boxplot(x = 'Bathroom', y = 'Price', data = df).set_title('Bathroom vs Price')

# %% [markdown] (cell 68)
# The graph is similar to the previous graph for BHK and Price. Here the price of the house increases with increase in the number of bathrooms. Moreover the each bathroom count has similar house price as the previous graph for BHK and Price. Therefore, we can say that number of bathrooms and the BHK of the house are highly correlated.

# %% [markdown] (cell 69)
# ### Parking and Price

# %% (cell 70)
sns.boxplot(x = 'Parking', y = 'Price', data = df).set_title('Parking vs Price')

# %% [markdown] (cell 71)
# This boxplot graphs shows the relationship between the parking space and the price of the house. Houses with 3 parking spaces has highest median price which is 4,50,00,000, followed by 3 parking space, 2 parking space and 1 parking space. From this graph, we can assume that people usually look for the houses to have sufficient parking space, which means they don't want more than enough space for parking which evident throught the lower median price of houses with 4 parking space or more.

# %% [markdown] (cell 72)
# ### Locality and Price

# %% (cell 73)
sns.boxplot(x='Locality', y='Price', data=df).set_title('Location vs Price')
plt.xticks(rotation=90)

# %% [markdown] (cell 74)
# From this graph, we can get idea about the localities along with the house price. Punjabi Bagh locality has the highest median price of nearly 2,50,00,000 INR, which means this is a posh locality. Punjabi Bagh is followed by Lagpat Nagar and Vasant Kunj. These two localities can be included in the posh locality. The localities with lowest median prices includes - Rohini Sector, Vasundhara Enclave and Shahdara. Some of the mediocre localities are - Dwarka Sector,  Pashchim Vihar, Kalkaji, and the rest of the localities are average.

# %% [markdown] (cell 75)
# ### Furnishing and Price

# %% (cell 76)
sns.boxplot(x = 'Furnishing', y = 'Price', data = df).set_title('Furnishing vs Price')

# %% [markdown] (cell 77)
# There is very little difference in the median house price based on the furnishing status. Interestingly, the furnished houses have a lower median price than the semi-furnished houses. The unfurnished houses have the lowest median price.

# %% [markdown] (cell 78)
# ### Status and Price

# %% (cell 79)
sns.boxplot(x = 'Status', y = 'Price', data = df).set_title('Price vs Status')

# %% [markdown] (cell 80)
# Surprisingly the houses that are still under construction have higher median price than those which are ready to move in. This might be because the houses that are still under construction allow the buyers to make changes to interior/exterior. 

# %% [markdown] (cell 81)
# ### Transaction Type and Price

# %% (cell 82)
sns.boxplot(x = 'Transaction', y = 'Price', data = df).set_title('Transaction vs Price')

# %% [markdown] (cell 83)
# As expected the new properties have higher price than old ones/ resale ones. The new properties attracts more buyers to make features including reliability, designs. Whereas the resale one sometimes poses doubts for the buyers. 

# %% [markdown] (cell 84)
# ### Property Type and Price

# %% (cell 85)
sns.boxplot(x = 'Type', y = 'Price', data = df).set_title('Price vs Type')

# %% [markdown] (cell 86)
# Both the Builder Floor and Apartment type houses have nealry same median price with Apartment type houses having slightly higher median price. However, the builder floor type houses are more in number which means people are more interested in buying builder floor type houses.

# %% [markdown] (cell 87)
# ## Data Preprocessing 2

# %% [markdown] (cell 88)
# #### Label encoding the categorical variables

# %% (cell 89)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

# Columns for label encoding
cols = ['Furnishing', 'Locality', 'Status', 'Transaction', 'Type']

for i in cols:
    le.fit(df[i])
    df[i] = le.transform(df[i])
    print(i, df[i].unique())

# %% [markdown] (cell 90)
# #### Normalizing the continuous features

# %% (cell 91)
from sklearn.preprocessing import MinMaxScaler
min_max = MinMaxScaler()
df[['Area', 'Price', 'Per_Sqft', 'Area_Yards']] = MinMaxScaler().fit_transform(df[['Area', 'Price', 'Per_Sqft', 'Area_Yards']])

# %% (cell 92)
df.head()

# %% [markdown] (cell 93)
# ## Coorelation Matrix Heatmap

# %% (cell 94)
plt.figure(figsize=(10, 10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')

# %% [markdown] (cell 95)
# In this coorelation matrix heatmap, we can see that the price of the house has high positive coorelation with land area, BHK, bathroom count, which proves are previous obersevation about their relation. 

# %% [markdown] (cell 96)
# ## Train Test Split

# %% (cell 97)
# Dropping Per_Sqft column
df.drop(['Per_Sqft'],axis=1,inplace=True)

# %% (cell 98)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df.drop('Price',axis=1), df['Price'], test_size=0.2, random_state=42)

# %% [markdown] (cell 99)
# ## Price Prediction
# I will be using the following models:
# - Decision Tree Regressor
# - Random Forest Regressor

# %% [markdown] (cell 100)
# ### Decision Tree Regressor

# %% (cell 101)
from sklearn.tree import DecisionTreeRegressor

#creating Decision Tree Regressor object
dtr = DecisionTreeRegressor()

# %% [markdown] (cell 102)
# #### Hypertuning the model with GridSearchCV

# %% (cell 103)
from sklearn.model_selection import GridSearchCV

# Defining parameters
parameters  = {'max_depth':[2,4,6,8],
               'min_samples_split':[2,4,6,8],
               'min_samples_leaf':[1,2,3,4],
               'max_features':['auto','sqrt','log2'],
               'random_state':[0,42]}

# Creating GridSearchCV object
grid_search = GridSearchCV(dtr, parameters, cv=5, scoring='neg_mean_squared_error')

# Fitting data to grid search object
grid_search.fit(X_train, y_train)

# Best parameters
print("Best parameters: ", grid_search.best_params_)

# %% (cell 104)
dtr = DecisionTreeRegressor( max_depth=6, max_features='auto', min_samples_leaf = 1, min_samples_split = 8, random_state=42)
dtr

# %% (cell 105)
# Training the model
dtr.fit(X_train, y_train)

# %% (cell 106)
# Training Accuracy
dtr.score(X_train, y_train)

# %% (cell 107)
# Predicting the house price
d_pred = dtr.predict(X_test)

# %% [markdown] (cell 108)
# ## Evaluting Decision Tree Regressor Model

# %% (cell 109)
dft = pd.DataFrame({'Actual': y_test, 'Predicted': d_pred})
dft.reset_index(drop=True, inplace=True)
dft.head(10)

# %% (cell 110)
ax = sns.distplot(dft['Actual'], color = 'r', label = 'Actual Price', hist = False)
sns.distplot(dft['Predicted'], color = 'g', label = 'Predicted Price', ax=ax, hist = False)

# %% [markdown] (cell 111)
# The red shows the distribution count for actual values and the green shows the distribution count for predicted values. The predicted value line tries to follow the actual value line as closely as possible. The closer the two lines are, the better the model is at predicting the house prices.

# %% (cell 112)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
print("R2 Score: ", r2_score(y_test, d_pred))
print("Mean Squared Error: ", mean_squared_error(y_test, d_pred))
print("Mean Absolute Error: ", mean_absolute_error(y_test, d_pred))
print("Root Mean Squared Error: ", np.sqrt(mean_squared_error(y_test, d_pred)))

# %% [markdown] (cell 113)
# ### Random Forest Regressor

# %% (cell 114)
from sklearn.ensemble import RandomForestRegressor

# Random Forest Regressor Object
rfr = RandomForestRegressor()
rfr

# %% (cell 115)
# Training the model
rfr.fit(X_train, y_train)

# %% (cell 116)
# Training Accuracy
rfr.score(X_train, y_train)

# %% (cell 117)
# Predicting the house price
r_pred = rfr.predict(X_test)

# %% [markdown] (cell 118)
# ## Evaluating the Random Forest Regressor Model

# %% (cell 119)
dfr = pd.DataFrame({'Actual': y_test, 'Predicted': r_pred})
dfr.reset_index(drop=True, inplace=True)
dfr.head(10)

# %% (cell 120)
ax = sns.distplot(dfr['Actual'], color = 'r', label = 'Actual Price', hist = False)
sns.distplot(dfr['Predicted'], color = 'g', label = 'Predicted Price', ax=ax, hist = False)

# %% [markdown] (cell 121)
# The red shows the distribution count for actual values and the green shows the distribution count for predicted values. The predicted value line tries to follow the actual value line as closely as possible. The closer the two lines are, the better the model is at predicting the house prices.

# %% (cell 122)
print("R2 Score: ", r2_score(y_test, r_pred))
print("Mean Squared Error: ", mean_squared_error(y_test, r_pred))
print("Mean Absolute Error: ", mean_absolute_error(y_test, r_pred))
print("Root Mean Squared Error: ", np.sqrt(mean_squared_error(y_test, r_pred)))

# %% [markdown] (cell 123)
# ## Conclusion
# 
# From the exploratory data analysis, we can conclude that the following features are important for predicting the price of a house in Delhi:
# 
# 1. **Area**
# 2. **BHK**
# 3. **Locality**
# 
# From the EDA it was also found that, most of the houses in delhi are small having area between 100 to 200 sq. yards having 2-3 BHK. The price of the houses in localities such as Punjabi Bagh, Lajpat nagar and Vasant Kunj are high as compared to other localities, which means these are posh areas of Delhi. Most of the people prefer a new builder floor property despite the aprtments cost the same because people want to design their house according to their own needs and requirements and want more privacy and independency.
# 
# Coming to the machine learning models, I have used regression models - Decision Tree Regressor and Random Forest Regressor. The Random Forest regressor performed better than the Decision Tree Regressor with an accuracy of 84.98%
