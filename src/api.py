from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predictor import predict_rows

app = FastAPI(title="ICU Sepsis Early Warning")


class Req(BaseModel):
    rows: List[Dict[str, Optional[float]]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: Req):
    try:
        return predict_rows(req.rows)
    except ValueError as e:
        raise HTTPException(400, str(e))