from fastapi import FastAPI
from pydantic import BaseModel
from faq import ingest_faq_data, faq_chain
from sql import sql_chain
from router import router
from pathlib import Path

app = FastAPI(title="E-commerce AI API")

faqs_path = Path(__file__).parent / "resources/faq_data.csv"
ingest_faq_data(faqs_path)

class QueryRequest(BaseModel):
    query: str


@app.get("/")
def health_check():
    return {"status": "API is running"}


@app.post("/ingest-faq")
def ingest_faq():
    ingest_faq_data(faqs_path)
    return {"message": "FAQ data ingested successfully"}


@app.post("/ask")
def ask_question(request: QueryRequest):
    query = request.query
    route = router(query).name

    if route == "faq":
        response = faq_chain(query)
    elif route == "sql":
        response = sql_chain(query)
    else:
        response = f"Route {route} not implemented yet"

    return {
        "query": query,
        "route": route,
        "answer": response
    }