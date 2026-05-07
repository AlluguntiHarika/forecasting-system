from fastapi import FastAPI
import pandas as pd

app = FastAPI()


@app.get("/")
def home():

    return {
        "message": "Forecast API Running"
    }


@app.get("/forecast/{state}")
def get_forecast(state: str):

    try:

        df = pd.read_csv(
            f"saved_models/{state}_forecast.csv"
        )

        return df.to_dict(
            orient="records"
        )

    except Exception as e:

        return {
            "error": str(e)
        }