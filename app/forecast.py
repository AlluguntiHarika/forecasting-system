import pandas as pd


def generate_forecast(model, steps=8):

    preds = model.forecast(steps)

    future_dates = pd.date_range(
        start=pd.Timestamp.today(),
        periods=steps,
        freq='W'
    )

    forecast_df = pd.DataFrame({
        'date': future_dates,
        'forecast': preds
    })

    return forecast_df