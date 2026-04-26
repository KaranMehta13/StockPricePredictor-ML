import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from tkinter import Tk, Label, Entry, Button, messagebox

# Load dataset
data = pd.read_csv("stock_data.csv") 
cols = ['Open', 'High', 'Low', 'Close', 'Volume']
for col in cols:
    data[col] = pd.to_numeric(data[col].replace(',', '', regex=True), errors='coerce')
data.dropna(inplace=True)

data['Average_Price'] = (data['Open'] + data['High'] + data['Low'] + data['Close']) / 4
X = data[['Open', 'High', 'Low', 'Volume', 'Average_Price']]
y = data['Close']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_pred,y_test)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# GUI
root = Tk()
root.title("Stock Price Prediction")

Label(root, text="Open Price:").pack()
open_entry = Entry(root); open_entry.pack()

Label(root, text="High Price:").pack()
high_entry = Entry(root); high_entry.pack()

Label(root, text="Low Price:").pack()
low_entry = Entry(root); low_entry.pack()

Label(root, text="Volume:").pack()
volume_entry = Entry(root); volume_entry.pack()

def predict_price():
    try:
        open_p = float(open_entry.get())
        high_p = float(high_entry.get())
        low_p = float(low_entry.get())
        volume = float(volume_entry.get())
        avg_price = (open_p + high_p + low_p) / 3

        features = np.array([[open_p, high_p, low_p, volume, avg_price]])
        predicted_close = model.predict(features)[0]

        messagebox.showinfo("Predicted Close Price", f"Predicted Close Price: ₹{predicted_close:.2f}")
    except ValueError:
        messagebox.showerror("Error", "Please enter valid numbers.")

Button(root, text="Predict", command=predict_price).pack(pady=10)

root.mainloop()
