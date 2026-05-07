import joblib
import pandas as pd
import numpy as np

from app.preprocessing import (
    load_data,
    preprocess_state
)

from app.feature_engineering import (
    create_features
)

from app.train_models import (
    train_xgboost,
    train_prophet,
    train_sarima,
    train_lstm,
    FEATURES
)

from app.evaluate import (
    select_best_model
)


# ==========================================
# LOAD DATASET
# ==========================================
df = load_data(
    "data/Forecasting Case- Study.xlsx"
)

# unique states
states = df['state'].unique()

# store results
all_results = []

# store forecasts
all_forecasts = []


# ==========================================
# TRAIN FOR EACH STATE
# ==========================================
for state in states:

    print(f"\nTraining for {state}")

    # preprocess
    state_df = preprocess_state(df, state)

    # feature engineering
    state_df = create_features(state_df)

    # train-validation split
    train_size = int(len(state_df) * 0.8)

    train = state_df.iloc[:train_size]

    valid = state_df.iloc[train_size:]

    # ==========================================
    # XGBOOST
    # ==========================================
    xgb_model, xgb_rmse = train_xgboost(
        train,
        valid
    )

    # ==========================================
    # PROPHET
    # ==========================================
    prophet_model, prophet_rmse = train_prophet(
        train,
        valid
    )

    # ==========================================
    # SARIMA
    # ==========================================
    sarima_model, sarima_rmse = train_sarima(
        train,
        valid
    )

    # ==========================================
    # LSTM
    # ==========================================
    lstm_model, lstm_rmse, lstm_scaler = train_lstm(
        train,
        valid
    )

    # ==========================================
    # MODEL COMPARISON
    # ==========================================
    results = {
        "XGBoost": xgb_rmse,
        "Prophet": prophet_rmse,
        "SARIMA": sarima_rmse,
        "LSTM": lstm_rmse
    }

    best_model = select_best_model(results)

    print(results)

    print("Best model:", best_model)

    # ==========================================
    # SAVE RMSE RESULTS
    # ==========================================
    all_results.append({
        "state": state,
        "xgboost_rmse": xgb_rmse,
        "prophet_rmse": prophet_rmse,
        "sarima_rmse": sarima_rmse,
        "lstm_rmse": lstm_rmse,
        "best_model": best_model
    })

    # ==========================================
    # SAVE BEST MODEL
    # ==========================================
    if best_model == "XGBoost":

        joblib.dump(
            xgb_model,
            f"saved_models/{state}.pkl"
        )

    elif best_model == "Prophet":

        joblib.dump(
            prophet_model,
            f"saved_models/{state}.pkl"
        )

    elif best_model == "SARIMA":

        joblib.dump(
            sarima_model,
            f"saved_models/{state}.pkl"
        )

    elif best_model == "LSTM":

        lstm_model.save(
            f"saved_models/{state}_lstm.keras"
        )

    # ==========================================
    # GENERATE FUTURE FORECASTS
    # ==========================================
    try:

        # ======================
        # SARIMA FORECAST
        # ======================
        if best_model == "SARIMA":

            future_preds = sarima_model.forecast(8)

        # ======================
        # XGBOOST FORECAST
        # ======================
        elif best_model == "XGBoost":

            latest_features = valid[FEATURES].tail(8)

            future_preds = xgb_model.predict(
                latest_features
            )

        # ======================
        # PROPHET FORECAST
        # ======================
        elif best_model == "Prophet":

            future = prophet_model.make_future_dataframe(
                periods=8,
                freq='W'
            )

            forecast = prophet_model.predict(
                future
            )

            future_preds = forecast[
                'yhat'
            ].tail(8).values

        # ======================
        # LSTM FORECAST
        # ======================
        else:

            last_sequence = train[
                ['sales']
            ].tail(8).values

            last_sequence_scaled = (
                lstm_scaler.transform(
                    last_sequence
                )
            )

            future_preds = []

            current_sequence = (
                last_sequence_scaled
            )

            for _ in range(8):

                X_input = current_sequence.reshape(
                    1,
                    8,
                    1
                )

                pred = lstm_model.predict(
                    X_input,
                    verbose=0
                )

                pred_actual = (
                    lstm_scaler.inverse_transform(
                        pred
                    )[0][0]
                )

                future_preds.append(
                    pred_actual
                )

                current_sequence = (
                    np.vstack([
                        current_sequence[1:],
                        pred
                    ])
                )

        # ==========================================
        # CREATE FUTURE DATES
        # ==========================================
        future_dates = pd.date_range(
            start=pd.Timestamp.today().normalize(),
            periods=8,
            freq='W'
        )

        # ==========================================
        # CREATE FORECAST DATAFRAME
        # ==========================================
        forecast_df = pd.DataFrame({
            "state": state,
            "date": future_dates.astype(str),
            "forecast": future_preds
        })

        forecast_df['forecast'] = (
            forecast_df['forecast'].astype(float)
            )

        # ==========================================
        # SAVE STATE FORECAST
        # ==========================================
        forecast_df.to_csv(
            f"saved_models/{state}_forecast.csv",
            index=False
        )

        # append global forecasts
        all_forecasts.append(
            forecast_df
        )

    except Exception as e:

        print(
            f"Forecast generation failed for {state}"
        )

        print(e)

# ==========================================
# SAVE MODEL COMPARISON
# ==========================================
results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    "forecast_results.csv",
    index=False
)

# ==========================================
# SAVE ALL FORECASTS
# ==========================================
if len(all_forecasts) > 0:

    final_forecast_df = pd.concat(
        all_forecasts
    )

    final_forecast_df.to_csv(
        "all_state_forecasts.csv",
        index=False
    )

print("\nTraining Completed Successfully")