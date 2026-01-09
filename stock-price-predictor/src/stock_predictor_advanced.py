import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Get absolute path of current file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Create absolute path for CSV file
csv_path = os.path.join(BASE_DIR, "..", "data", "stock_data.csv")

# Load dataset
data = pd.read_csv(csv_path)


# Select multiple features
X = data[["Open", "High", "Low", "Volume"]]
y = data["Close"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Model evaluation
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict future stock price
future_stock = np.array([[112, 116, 111, 21000]])
future_price = model.predict(future_stock)

print("Predicted Closing Price:", future_price[0])


plt.scatter(y_test, y_pred, color="green")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Stock Prices")
plt.show()
