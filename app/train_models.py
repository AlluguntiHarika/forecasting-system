import numpy as np

from prophet import Prophet

from xgboost import XGBRegressor

from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_squared_error

from sklearn.preprocessing import MinMaxScaler

from keras.models import Sequential

from keras.layers import LSTM, Dense, Input


# =========================================
# FEATURE LIST
# =========================================
FEATURES = [
    'lag_1',
    'lag_4',
    'lag_8',
    'rolling_mean_4',
    'rolling_std_4',
    'month',
    'quarter',
    'weekofyear',
    'is_holiday'
]


# =========================================
# XGBOOST
# =========================================
def train_xgboost(train, valid):

    X_train = train[FEATURES]
    y_train = train['sales']

    X_valid = valid[FEATURES]
    y_valid = valid['sales']

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_valid)

    rmse = np.sqrt(
        mean_squared_error(y_valid, preds)
    )

    return model, rmse


# =========================================
# PROPHET
# =========================================
def train_prophet(train, valid):

    prophet_train = train.reset_index()[['date', 'sales']]

    prophet_train.columns = ['ds', 'y']

    model = Prophet()

    model.fit(prophet_train)

    future = model.make_future_dataframe(
        periods=len(valid),
        freq='W'
    )

    forecast = model.predict(future)

    preds = forecast['yhat'].tail(len(valid))

    rmse = np.sqrt(
        mean_squared_error(
            valid['sales'],
            preds
        )
    )

    return model, rmse


# =========================================
# SARIMA
# =========================================
def train_sarima(train, valid):

    model = SARIMAX(
        train['sales'],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 4),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    results = model.fit(disp=False)

    preds = results.forecast(len(valid))

    rmse = np.sqrt(
        mean_squared_error(
            valid['sales'],
            preds
        )
    )

    return results, rmse


# =========================================
# CREATE LSTM SEQUENCES
# =========================================
def create_sequences(data, seq_length=8):

    X = []
    y = []

    for i in range(seq_length, len(data)):

        X.append(data[i-seq_length:i])

        y.append(data[i])

    return np.array(X), np.array(y)


# =========================================
# LSTM
# =========================================
def train_lstm(train, valid):

    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(
        train[['sales']]
    )

    valid_scaled = scaler.transform(
        valid[['sales']]
    )

    seq_length = 8

    # create sequences
    X_train, y_train = create_sequences(
        train_scaled,
        seq_length
    )

    X_valid, y_valid = create_sequences(
        valid_scaled,
        seq_length
    )

    # build model
    model = Sequential([

        Input(
            shape=(X_train.shape[1], 1)
        ),

        LSTM(64),

        Dense(
            32,
            activation='relu'
        ),

        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=8,
        verbose=0
    )

    # predictions
    preds = model.predict(
        X_valid,
        verbose=0
    )

    # inverse scaling
    preds = scaler.inverse_transform(
        preds
    )

    y_valid_actual = scaler.inverse_transform(
        y_valid.reshape(-1, 1)
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_valid_actual,
            preds
        )
    )

    # IMPORTANT:
    # returning scaler also
    return model, rmse, scaler