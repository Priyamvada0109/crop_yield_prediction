import pandas as pd 
#data ko train and test mein divide karne wale functions
from sklearn.model_selection import train_test_split
#for dealing with numbers
import numpy as np
#numbers ko same size me convert karne ka tool
from sklearn.preprocessing import StandardScaler
#linear regression model
from sklearn.linear_model import LinearRegression
#to check how good our model is through these 3 measures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
#random forest model
from sklearn.ensemble import RandomForestRegressor
#for xg boost model
from xgboost import XGBRegressor
#to save model in file
import joblib





#load cleaned data
df = pd.read_csv('mp_district_crop_data_final.csv')
#count number of rows and columns
print(df.shape)

#input col(features)
features = ['District','Crop','Season','Year','Area','Annual_Rainfall','Fertilizer','Pesticide']
#output/target/predicted
target = 'Yield'

#only input col in x and target col in y
x = df[features]
y = df[target]

#check the size of both
print(x.shape,y.shape)

#one hot encoding for categorical/text data to convert them in numbers(0/1)
x = pd.get_dummies(x, columns = ['District', 'Crop', 'Season'], dtype = int)
print(x.shape)   #checking how many cols


#to check how one hot coding looks like 
#print(x.columns.tolist())
#pd.set_option('display.max_rows',None)
#print(x.iloc[0][x.iloc[0] != 0])

#divind data into 80 and 20 ; random_state=42 se har baar same split milega
x_train,x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 42)
print(x_train.shape, x_test.shape)

#list of cols having large numbers
num_cols = ['Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
#standard scaling to convert large numbers into same size numbers
scaler = StandardScaler()
#create copy of train and test data
x_train_s = x_train.copy()
x_test_s = x_test.copy()
#fit the scaler on train and transform both train and test data
x_train_s[num_cols] = scaler.fit_transform(x_train[num_cols])
x_test_s[num_cols] = scaler.transform(x_test[num_cols])


#create a blank box of model
lr = LinearRegression()
#let the model train itself from training data
lr.fit(x_train_s, y_train)
#give the test data to model so that it can predict the yield
pred = lr.predict(x_test_s)

#compare the predicted yield and actual yield and give 3 marks 
print("R2:", r2_score(y_test,pred))
print("MAE:", mean_absolute_error(y_test,pred))
print("RMSE:", np.sqrt((mean_squared_error(y_test, pred))))

#how many predictions are negative
print("Negative predictions:",(pred < 0).sum())

print(y.describe())
print("--------------Random Forest------------------")
#create random forest for 100 trees
#random_state=42 used for same result everytime
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

#training data se sikhne do without scaled data 
rf.fit(x_train, y_train)
#predict yield on test data
rf_pred = rf.predict(x_test)

print("R2:",r2_score(y_test, rf_pred))
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test,rf_pred)))

print("Negative prediction:", (rf_pred < 0).sum())


print("--------------XG Boost------------------")
#make 300 trees one by one
#learning_rate=0.1 each new tree will learn the mistakes from previous tree
xgb = XGBRegressor(n_estimators = 300, learning_rate = 0.1, max_depth = 6, random_state=42, n_jobs=-1)
#train the model on training data
xgb.fit(x_train, y_train)
#predict yield on test data
xgb_pred = xgb.predict(x_test)


print("R2:",r2_score(y_test,xgb_pred))
print("MAE:",mean_absolute_error(y_test, xgb_pred))
print("RMSE:",np.sqrt(mean_squared_error(y_test,xgb_pred)))

print("Negative predictions:",(xgb_pred < 0).sum())



#save the trained model in a file
bundle = {
    'model': rf,
    'columns':list(x.columns),
    'districts': sorted(df['District'].unique()),
    'crops': sorted(df['Crop'].unique()),
    'seasons': sorted(df['Season'].unique()),
    'defaults':{
        'Annual_Rainfall':float(df['Annual_Rainfall'].median()),
        'Fertilizer': float(df['Fertilizer'].median()),
        'Pesticide':float(df['Pesticide'].median()),
    },
}

joblib.dump(bundle,'mp_yield_model.joblib', compress=3)
print("Model is saved")



print("---------------------Time based test (Random Forest)----------------------")
train_mask = df['Year'] <= 2016
test_mask = df['Year'] >2016

#
x_train_t = x[train_mask]
x_test_t = x[test_mask]
y_train_t = y[train_mask]
y_test_t = y[test_mask]

#check the size of both parts
print(x_train_t.shape, x_test_t.shape)

#new random forest for 100 trees
rf_t = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_t.fit(x_train_t, y_train_t)

rf_t_pred = rf_t.predict(x_test_t)

#print marks
print("R2:", r2_score(y_test_t, rf_t_pred))
print("MAE:", mean_absolute_error(y_test_t,rf_t_pred))