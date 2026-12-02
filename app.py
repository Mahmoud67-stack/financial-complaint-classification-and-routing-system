import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from router import URGENT, Classifier, predict


@asynccontextmanager
async def lifespan(service):
    service.state.lexical = None
    if path := os.environ.get("COMPLAINT_LEXICAL_MODEL"):
        import joblib

        service.state.lexical = joblib.load(path)
        yield
        return
    bundle = torch.load(os.environ["COMPLAINT_MODEL"], weights_only=True, map_location="cpu")
    model = Classifier(max(bundle["vocabulary"].values(), default=1) + 1, len(bundle["labels"]))
    model.load_state_dict(bundle["weights"])
    product_model = None
    if "product_weights" in bundle:
        product_model = Classifier(
            max(bundle["vocabulary"].values(), default=1) + 1, len(bundle["products"])
        )
        product_model.load_state_dict(bundle["product_weights"])
        product_model.eval()
    service.state.model = model
    service.state.product_model = product_model
    service.state.bundle = bundle
    yield


app = FastAPI(title="Complaint Routing", lifespan=lifespan)


class Complaint(BaseModel):
    narrative: str = Field(min_length=10, max_length=8000)


@app.post("/route")
def route(body: Complaint):
    if app.state.lexical is not None:
        suggestions = {
            field: str(model.predict([body.narrative])[0])
            for field, model in app.state.lexical.items()
        }
        return {
            "product": None,
            "issue": None,
            "candidate_for_reviewer": suggestions,
            "suggested_team": "human review",
            "urgency": "priority review" if URGENT.search(body.narrative) else "standard",
        }
    return predict(app.state.model, app.state.bundle, body.narrative, app.state.product_model)
