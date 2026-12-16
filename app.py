from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from train import FEATURES, MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
    yield


app = FastAPI(
    title="Machine Failure Prediction API",
    lifespan=lifespan
)


class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: int
    torque_nm: float
    tool_wear_min: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(machine: MachineInput):

    model = app.state.model

    input_data = pd.DataFrame(
        [machine.model_dump()],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]

    failure_index = list(model.classes_).index(1)

    failure_probability = model.predict_proba(
        input_data
    )[0][failure_index]

    return {
        "prediction": int(prediction),
        "failure_probability": float(failure_probability)
    }
