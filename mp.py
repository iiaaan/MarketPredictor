import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import StandardScaler  # or RobustScaler
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
from keras.callbacks import EarlyStopping

plt.style.use("fivethirtyeight")

# 1. Download data
df = yf.download('AAPL', start="2012-01-01", end="2025-08-21")

# 2. Compute log returns
df['LogPrice'] = np.log(df['Close'])
df['LogReturn'] = df['LogPrice'].diff()
df.dropna(inplace=True)  # drop first NaN

# 3. Split train/val/test indices
train_size = int(len(df) * 0.8)
val_size = int(len(df) * 0.1)
test_size = len(df) - train_size - val_size

train_data = df['LogReturn'].values[:train_size].reshape(-1, 1)
val_data   = df['LogReturn'].values[train_size - 60 : train_size + val_size].reshape(-1, 1)  # include 60 lookback
test_data  = df['LogReturn'].values[train_size + val_size - 60:].reshape(-1, 1)

Train_dataSet = df['Close'].values[:train_size].reshape(-1, 1)
Val_dataSet = df['Close'].values[train_size - 60 : train_size + val_size].reshape(-1, 1)
Test_dataSet = df['Close'].values[train_size + val_size - 60:].reshape(-1, 1)












dataset = df['Close'].values.reshape(-1,1)

traning_data_len = math.ceil( len(dataset)*0.8 )
MMscaler = MinMaxScaler(feature_range=(0,1))

scaled_data = MMscaler.fit_transform(dataset)

tran_data = scaled_data[0:traning_data_len, :]

x_train = []
y_train = []

for i in range(60, len(tran_data)):
    x_train.append(tran_data[i-60:i, 0])
    y_train.append(tran_data[i,0])


x_trainAll, y_trainAll = np.array(x_train), np.array(y_train)
x_trainAll = np.reshape(x_trainAll, (x_trainAll.shape[0], x_trainAll.shape[1], 1))
allDataset = df['Close'].values[train_size-60:].reshape(-1,1)













# 4. Scale returns (fit only on train)
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
val_scaled   = scaler.transform(val_data)
test_scaled  = scaler.transform(test_data)

Train_dataSetScaled = scaler.fit_transform(Train_dataSet)
Val_dataSetScaled = scaler.transform(Val_dataSet)
Test_dataSetScaled = scaler.transform(Test_dataSet)


alldata = scaler.transform(allDataset)




tran_MMscaled = MMscaler.fit_transform(train_data)
val_MMscaled = MMscaler.transform(val_data)
test_MMscaled = MMscaler.transform(test_data)

Train_MMdataSetScaled = MMscaler.fit_transform(Train_dataSet)
Val_MMdataSetScaled = MMscaler.transform(Val_dataSet)
Test_MMdataSetScaled = MMscaler.transform(Test_dataSet)

# 5. Sequence creation helper
def create_sequences(data, lookback=60):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

lookback = 60




XallTest, YallTest = create_sequences(alldata,lookback)


x_train, y_train = create_sequences(train_scaled, lookback)
x_val, y_val     = create_sequences(val_scaled, lookback)
x_test, y_test   = create_sequences(test_scaled, lookback)

# 6. Reshape for LSTM [samples, timesteps, features]
x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
x_val   = x_val.reshape((x_val.shape[0], x_val.shape[1], 1))
x_test  = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))
XallTest = XallTest.reshape((XallTest.shape[0], XallTest.shape[1],1))



x_trainSet, y_trainSet = create_sequences(Train_dataSetScaled, lookback)
x_valSet, y_valSet     = create_sequences(Val_dataSetScaled, lookback)
x_testSet, y_testSet   = create_sequences(Test_dataSetScaled, lookback)

# 6. Reshape for LSTM [samples, timesteps, features]
x_trainSet = x_trainSet.reshape((x_train.shape[0], x_train.shape[1], 1))
x_valSet   = x_valSet.reshape((x_val.shape[0], x_val.shape[1], 1))
x_testSet  = x_testSet.reshape((x_test.shape[0], x_test.shape[1], 1))




x_MMtrain, y_MMtrain = create_sequences(tran_MMscaled,lookback)
x_MMval, y_MMval = create_sequences(val_MMscaled, lookback)
x_MMtset, y_MMtset = create_sequences(test_MMscaled, lookback)

x_MMtrain = x_MMtrain.reshape((x_MMtrain.shape[0], x_MMtrain.shape[1],1))
x_MMval = x_MMval.reshape((x_MMval.shape[0], x_MMval.shape[1],1))
x_MMtset = x_MMtset.reshape((x_MMtset.shape[0], x_MMtset.shape[1],1))




x_MMtrainSet, y_MMtrainSet = create_sequences(Test_MMdataSetScaled,lookback)
x_MMvalSet, y_MMvalSet = create_sequences(Val_MMdataSetScaled, lookback)
x_MMtsetSet, y_MMtsetSet = create_sequences(Test_MMdataSetScaled, lookback)

x_MMtrainSet = x_MMtrainSet.reshape((x_MMtrainSet.shape[0], x_MMtrainSet.shape[1],1))
x_MMvalSet = x_MMvalSet.reshape((x_MMvalSet.shape[0], x_MMvalSet.shape[1],1))
x_MMtsetSet = x_MMtsetSet.reshape((x_MMtsetSet.shape[0], x_MMtsetSet.shape[1],1))

# 7. Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    LSTM(64, return_sequences=False),
    Dense(25),
    Dense(1)
])
model.compile(optimizer="adam", loss="mean_squared_error")



MMmodel = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    LSTM(64, return_sequences=False),
    Dense(25),
    Dense(1)
])
MMmodel.compile(optimizer="adam", loss="mean_squared_error")
# 8. Early stopping callback


Setmodel = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    LSTM(64, return_sequences=False),
    Dense(25),
    Dense(1)
])
Setmodel.compile(optimizer="adam", loss="mean_squared_error")



MMSetmodel = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    LSTM(64, return_sequences=False),
    Dense(25),
    Dense(1)
])
MMSetmodel.compile(optimizer="adam", loss="mean_squared_error")



Allmodel = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    LSTM(64, return_sequences=False),
    Dense(25),
    Dense(1)
])
Allmodel.compile(optimizer="adam", loss="mean_squared_error")




early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# 9. Train
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

MMhistory = MMmodel.fit(
    x_MMtrain, y_MMtrain,
    validation_data=(x_MMval, y_MMval),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

setHistory = Setmodel.fit(
    x_MMtrain, y_MMtrain,
    validation_data=(x_MMval, y_MMval),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

MMSetHistory = MMSetmodel.fit(
    x_MMtrain, y_MMtrain,
    validation_data=(x_MMval, y_MMval),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

AllHistory = Allmodel.fit(
    x_MMtrain, y_MMtrain,
    validation_data=(x_MMval, y_MMval),
    epochs=200,
    batch_size=1,
    callbacks=[early_stop],
    verbose=1
)

# 10. Predict on test set
pred_scaled = model.predict(x_test)
pre_MMscaled = MMmodel.predict(x_MMtset)
pre_setScaled = Setmodel.predict(x_testSet)
pre_MMsetScaled = MMSetmodel.predict(x_MMtsetSet)
pre_allscaled = Allmodel.predict(XallTest)



# 11. Inverse transform returns
pred_returns = scaler.inverse_transform(pred_scaled)
pred_MMreturns = MMscaler.inverse_transform(pre_MMscaled)
pre_Setreturn = scaler.inverse_transform(pre_setScaled)
pre_MMSetreruen = MMscaler.inverse_transform(pre_MMsetScaled)
pre_Allreturn = scaler.inverse_transform(pre_allscaled)



# 12. Convert predicted returns back to prices
# start from the last known actual price before the test set
start_price = df['Close'].iloc[train_size + val_size]
pred_prices = [start_price]
pred_MMprices = [start_price]
pre_setPrice = [start_price]
pre_MMsetPrice = [start_price]
pre_allPrice = [start_price]


for r in pre_Allreturn.flatten():
    next_price = pre_allPrice[-1]
    pre_allPrice.append(next_price)


for r in pred_returns.flatten():
    next_price = pred_prices[-1] * np.exp(r)
    pred_prices.append(next_price)

for r in pred_MMreturns.flatten():
    next_MMprice = pred_MMprices[-1] * np.exp(r)
    pred_MMprices.append(next_MMprice)

for r in pre_Setreturn.flatten():
    next_MMprice = pre_setPrice[-1] 
    pre_setPrice.append(next_MMprice)

for r in pre_MMSetreruen.flatten():
    next_MMprice = pre_MMsetPrice[-1]
    pre_MMsetPrice.append(next_MMprice)


# Align with test set actual prices
actual_prices = df['Close'].iloc[train_size + val_size:].values
all_prices = df['Close'].iloc[train_size:].values

# 13. RMSE
rmse = np.sqrt(np.mean((np.array(pred_prices[:-1]) - actual_prices) ** 2))
MMrmse = np.sqrt(np.mean((np.array(pred_MMprices[:-1]) - actual_prices) ** 2))
setrmse = np.sqrt(np.mean((np.array(pre_setPrice[:-1]) - actual_prices) ** 2))
MMsetrmse = np.sqrt(np.mean((np.array(pre_MMsetPrice[:-1]) - actual_prices) ** 2))
allrmse = np.sqrt(np.mean((np.array(pre_allPrice[:-1]) - all_prices) ** 2))
print("Test RMSE:", rmse)
print("MM Test RMSE:", MMrmse)
print("rmse of non logged data on standard scaler", setrmse)
print("rmse on non loged data after mm scaler", MMsetrmse)
print("rmse with dataleakage", allrmse)
# 14. Plot
plt.figure(figsize=(16,8))
plt.title("LSTM Price Prediction (Log Returns + StandardScaler)")
plt.plot(df['Close'][:train_size+val_size], label='Train/Val Actual')
plt.plot(df['Close'][train_size+val_size:], label='Test Actual')
plt.plot(df.index[train_size+val_size:], pred_prices[:-1], label='Predictions')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()





