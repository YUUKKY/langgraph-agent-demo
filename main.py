from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

from langchain_ollama import ChatOllama

## local llm
llm = ChatOllama(base_url="http://localhost:11434", model="deepseek-r1:32b")

class State(TypedDict):
    message: Annotated[list, add_messages]


def chatbot(state: State) -> State:
    return  {"message": [llm.invoke(state["message"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()


## 对话
state = None
while True:
    in_message = input("You: ")
    if in_message.lower() in ("exit", "quit"):
        break
    if state is None:
        state: State = {
            "message": [{"role": "user", "content": in_message}],
        }
    else:
        state["message"].append({"role": "user", "content": in_message})

    state = graph.invoke(state)
    print("Bot:", state["message"][-1].content)