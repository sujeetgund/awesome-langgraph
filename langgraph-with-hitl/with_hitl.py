from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from typing import TypedDict, List, Annotated
from dotenv import load_dotenv
import requests
import os

# ========= Load Environment Variables ========
load_dotenv()
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")


# ======== Configure LLM ========
llm = ChatGroq(model="openai/gpt-oss-120b")


# ======== Tools ========
@tool
def get_stock_price(ticker: str) -> dict:
    """
    Fetch latest stock price for a given ticker (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage API.
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={ticker}&apikey={ALPHA_VANTAGE_API_KEY}"
    )
    r = requests.get(url)
    if r.status_code != 200:
        return {"error": f"Failed to fetch stock price for {ticker}."}
    return r.json()


@tool
def purchase_stock(ticker: str, quantity: int) -> dict[str, str | int]:
    """
    Buy a specified quantity of stock for a given ticker.
    Before purchasing, this tool will trigger a human-in-the-loop approval step.
    """
    decision = interrupt(f"Approve buying {quantity} shares of {ticker}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchased {quantity} shares of {ticker}.",
            "ticker": ticker,
            "quantity": quantity,
        }
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {ticker} cancelled by user.",
            "ticker": ticker,
            "quantity": quantity,
        }


tools = [get_stock_price, purchase_stock]
llm_with_tools = llm.bind_tools(tools)


# ======== State ========
class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


# ======== Nodes ========
def agent_node(state: ChatState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": response}


tools_node = ToolNode(tools)


# ======== Graph ========
graph = StateGraph(ChatState)

graph.add_node("agent", agent_node)
graph.add_node("tools", tools_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent", tools_condition, {"tools": "tools", "__end__": END}
)
graph.add_edge("tools", "agent")

memory = MemorySaver()
workflow = graph.compile(checkpointer=memory)


# ======== Run Workflow ========
if __name__ == "__main__":
    print("Starting LangGraph with HITL example...\n")

    print("Available tools:")
    for tool in tools:
        print(f" - {tool.name}")
    print()

    # Assign a thread ID (required for HITL)
    thread_id = "demo-thread"

    while True:
        # Get user input
        user_input = input("You: ")

        # Check exit condition
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # Update state and run graph
        state = {"messages": [HumanMessage(content=user_input)]}

        result = workflow.invoke(
            state, config={"configurable": {"thread_id": thread_id}}
        )

        # Handle interrupts (HITL prompts)
        interrupts = result.get("__interrupt__", [])
        if interrupts:
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("Your decision: ").strip().lower()

            result = workflow.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}},
            )

        # Print bot response
        messages = result.get("messages", [])
        if messages:
            bot_response = messages[-1]
            print(f"Bot: {bot_response.content}")
