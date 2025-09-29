import math
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
import matplotlib.pyplot as plt
import yfinance as yf
from keras.callbacks import EarlyStopping
plt.style.use("fivethirtyeight")


#
df = yf.download('AAPL', start="2012-01-01", end="2025-08-21")

#collection and reshaping data
data = df["Close"]
dataset = data.values.reshape(-1,1)

traning_data_len = math.ceil( len(dataset)*0.8 )
scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(dataset)

tran_data = scaled_data[0:traning_data_len, :]

x_train = []
y_train = []

for i in range(60, len(tran_data)):
    x_train.append(tran_data[i-60:i, 0])
    y_train.append(tran_data[i,0])


x_train, y_train = np.array(x_train), np.array(y_train)

x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))


#building models and training
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(x_train.shape[1],1)))
model.add(LSTM(64, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mean_squared_error")


early_stop = EarlyStopping(monitor='loss', patience=10)
model.fit(x_train, y_train, batch_size=32, epochs=200, validation_split=0.1, callbacks=[early_stop])


#testing
test_data = scaled_data[traning_data_len-60: , :]

x_test = []
y_test = dataset[traning_data_len: , :]

for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i,0])

x_test = np.array(x_test)

x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

#get predictions
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

#Get root mean squared error
rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
print("test score", rmse)

#plot the data
tran = df[["Close"]][:traning_data_len]
valid = df[["Close"]][traning_data_len:].copy()
valid["predictions"] = predictions


#visializing data
plt.figure(figsize=(16,8))
plt.title("Model")
plt.xlabel("Data")
plt.ylabel("closing price")
plt.plot(tran["Close"])
plt.plot(valid[["Close", "predictions"]])
plt.legend(['Train','Val','Predictions'], loc='lower right')
plt.show()

