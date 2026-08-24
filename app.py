from fastapi import FastAPI
from pydantic import BaseModel
from main import graph

app = FastAPI()

class ChatRequest(BaseModel):
    query: str
    
@app.post("/chat")
def chat(request: ChatRequest):

    initial_state = {
        "query": request.query,
        "topic": "",
        "intent": "",
        "rewritten_query": "",
        "retrieved_chunks": [],
        "response": "",
        "messages": []
    }

    result = graph.invoke(
        initial_state
    )

    return {
        "response": result["response"]
    }