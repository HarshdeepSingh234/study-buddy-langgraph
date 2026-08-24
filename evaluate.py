from main import graph
from langchain_core.messages import HumanMessage
import pandas as pd

questions = [
    "What is the dual burden of malnutrition?",
    
]

results = []

for i, question in enumerate(questions):

    state = {
        "query": question,
        "topic": "",
        "intent": "",
        "rewritten_query": "",
        "retrieved_chunks": [],
        "response": "",
        "messages": [
            HumanMessage(content=question)
        ]
    }

    config = {
        "configurable": {
            "thread_id": f"eval-{i}"
        }
    }

    result = graph.invoke(
        state,
        config
    )

    context = "\n".join(
        [
            chunk["content"]
            for chunk in result["retrieved_chunks"]
        ]
    )

    results.append(
        {
            "question": question,
            "context": context,
            "answer": result["response"]
        }
    )

df = pd.DataFrame(results)

df.to_csv(
    "evaluation_data.csv",
    index=False
)

print(df.head())