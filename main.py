from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    END
)
from langgraph.checkpoint.memory import InMemorySaver

from retriever import retrieve

from google import genai

from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage, AIMessage
print("Loaded:", __name__)

# =====================
# LOAD ENV
# =====================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# =====================
# STATE
# =====================

class StudyState(TypedDict):
    query: str
    intent: str
    topic: str
    retrieved_chunks: list
    response: str
    messages:list
    rewritten_query: str

# =====================
# INTENT NODE
# =====================

def intent_node(state):

    query = state["query"].lower()

    if any(word in query for word in [
        "quiz", "mcq", "test", "practice", "question"
    ]):
        state["intent"] = "quiz"

    elif any(word in query for word in [
        "flashcard", "flashcards", "revision card"
    ]):
        state["intent"] = "flashcard"

    elif any(word in query for word in [
        "summary", "summarize", "summarise"
    ]):
        state["intent"] = "summary"

    elif any(op in query for op in [
        "+", "-", "*", "/", "%"
    ]):
        state["intent"] = "calculator"

    else:
        state["intent"] = "chat"

    return state

def topic_node(state):

    query = state["query"]

    if " on " in query.lower():

        topic = query.lower().split(" on ", 1)[1]

    else:

        topic = query

    state["topic"] = topic

    return state

def rewrite_query_node(state):

    history_text = "\n".join(
    [
        f"{msg.__class__.__name__}: {msg.content}"
        for msg in state["messages"][-6:]
    ]
)

    prompt = prompt = f"""
You are a query rewriting system.

Your task is to rewrite follow-up questions into
standalone questions that contain all necessary context.

Conversation:

{history_text}

Current User Question:

{state["query"]}

Rules:

1. Resolve references like:
   - it
   - this
   - that
   - they
   - these

2. Include the topic from previous conversation if needed.

3. Keep the meaning unchanged.

4. Return only the rewritten query.

Examples:

User: What is machine learning?
User: Explain it simply

Rewritten:
Explain machine learning simply

User: What is neural network?
User: Give examples

Rewritten:
Give examples of neural networks
"""

    response = client.models.generate_content(
        model="models/gemini-3.5-flash",
        contents=prompt
    )

    state["rewritten_query"] = response.text.strip()
    print("Rewritten Query:",
      state["rewritten_query"])

    return state


import ast
import operator

# Only these operators are allowed — nothing else can execute
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,   # unary minus, e.g. -5
    ast.UAdd: operator.pos,   # unary plus, e.g. +5
}

def _safe_eval(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator {op_type.__name__} not allowed")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator {op_type.__name__} not allowed")
        return _ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))

    raise ValueError(f"Unsupported expression: {type(node).__name__}")


def calculator_node(state):

    expression = state["query"].strip()

    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed.body)

        state["response"] = str(result)

    except ZeroDivisionError:
        state["response"] = "Error: division by zero"

    except (ValueError, SyntaxError, TypeError):
        state["response"] = "Invalid expression — I can only evaluate arithmetic like 2 + 2 * 5"

    state["messages"].append(
        AIMessage(content=state["response"])
    )

    return state

# =====================
# RETRIEVER NODE
# =====================

def retriever_node(state):

    chunks = retrieve(
    state["rewritten_query"]
)

    state["retrieved_chunks"] = chunks

    return state

# =====================
# SUMMARY NODE
# =====================

def summary_node(state):

    context = "\n".join(
    [
        chunk["content"]
        for chunk in state["retrieved_chunks"]
    ]
)

    prompt = f"""
Summarize the following content in 2-3 sentences.

Query:
{state["query"]}

Context:
{context}
"""

    response = client.models.generate_content(
        model="models/gemini-3.5-flash",
        contents=prompt
    )

    state["response"] = response.text

    state["messages"].append(
    AIMessage(content=response.text)
)

    return state

# =====================
# CHAT NODE
# =====================

def chat_node(state):

    context = "\n".join(
    [
        chunk["content"]
        for chunk in state["retrieved_chunks"]
    ]
)
    
    sources = "\n".join(
    sorted(
       set( f'{chunk["source"]} (Page {chunk["page"]})'
        for chunk in state["retrieved_chunks"]
       )
    )
)

    history = state["messages"][-10:]

    prompt = prompt = f"""
Previous Conversation:
{history}

Context:
{context}

Sources:
{sources}

Current Question:
{state["query"]}

Answer the user's question using the context.

At the end mention the relevant sources.
"""

    response = client.models.generate_content(
        model="models/gemini-3.5-flash",
        contents=prompt
    )

    state["response"] = (
    response.text
    + "\n\nSources:\n"
    + sources
)

    state["messages"].append(
    AIMessage(content=response.text)
)

    return state

# =====================
# FLASHCARD NODE
# =====================

def flashcard_node(state):

    context = "\n".join(
    [
        chunk["content"]
        for chunk in state["retrieved_chunks"]
    ]
)

    prompt = f"""
Create 10 study flashcards.

Question:
{state["query"]}

Context:
{context}

Format:

Q:
A:
"""

    response = client.models.generate_content(
        model="models/gemini-3.5-flash",
        contents=prompt
    )

    state["response"] = response.text

    state["messages"].append(
    AIMessage(content=response.text)
)

    return state

# =====================
# QUIZ NODE
# =====================

def quiz_node(state):

    context = "\n".join(
        [
            chunk["content"]
            for chunk in state["retrieved_chunks"]
        ]
    )

    prompt = f"""
Create 10 MCQ questions.

Question:
{state["query"]}

Context:
{context}

For each question provide:

Question
A)
B)
C)
D)

Correct Answer
"""

    response = client.models.generate_content(
        model="models/gemini-3.5-flash",
        contents=prompt
    )

    state["response"] = response.text

    state["messages"].append(
        AIMessage(content=response.text)
    )

    return state

# =====================
# ROUTER
# =====================

def route_intent(state):
    return state["intent"]

def route_from_intent(state):
    return state["intent"]

# =====================
# BUILD GRAPH
# =====================

graph_builder = StateGraph(
    StudyState
)

graph_builder.add_node(
    "intent",
    intent_node
)

graph_builder.add_node(
    "retriever",
    retriever_node
)

graph_builder.add_node(
    "flashcard",
    flashcard_node
)
graph_builder.add_node(
    "calculator",
    calculator_node
)
graph_builder.add_node(
    "topic",
    topic_node
)
graph_builder.add_node(
    "rewrite_query",
    rewrite_query_node
)

graph_builder.add_node(
    "quiz",
    quiz_node
)

graph_builder.add_node(
    "summary",
    summary_node
)

graph_builder.add_node(
    "chat",
    chat_node
)

graph_builder.set_entry_point(
    "intent"
)

graph_builder.add_conditional_edges(
    "intent",
    route_from_intent,
    {
        "calculator": "calculator",
        "flashcard": "topic",
        "quiz": "topic",
        "summary": "topic",
        "chat": "topic"
    }
)

graph_builder.add_edge(
    "topic",
    "rewrite_query"
)

graph_builder.add_edge(
    "rewrite_query",
    "retriever"
)

graph_builder.add_conditional_edges(
    "retriever",
    route_intent,
    {
        "flashcard": "flashcard",
        "quiz": "quiz",
        "summary": "summary",
        "chat": "chat",
        "calculator": "calculator"
    }
)

graph_builder.add_edge(
    "flashcard",
    END
)

graph_builder.add_edge(
    "quiz",
    END
)

graph_builder.add_edge(
    "summary",
    END
)

graph_builder.add_edge(
    "chat",
    END
)
graph_builder.add_edge(
    "calculator",
    END
)

memory = InMemorySaver()

graph = graph_builder.compile(
    checkpointer=memory
)

# =====================
# MEMORY + CHAT LOOP
# ====================
# 
config = {
    "configurable": {
        "thread_id": "study-session-1"
    }
}
chat_history = []
if __name__ == "__main__":

    while True:

        user_query = input("\nYou: ")

        if user_query.lower() == "exit":
            print("Goodbye!")
            break

        initial_state = {
            "query": user_query,
            "topic": "",
            "intent": "",
            "rewritten_query": "",
            "retrieved_chunks": [],
            "response": "",
            "messages": [
            HumanMessage(content=user_query)
        ] 
        }

        result = graph.invoke(
        initial_state,
        config
    )

        print("\nBot:")
        print("=" * 10)
        print(result["response"])
        print("=" * 10)