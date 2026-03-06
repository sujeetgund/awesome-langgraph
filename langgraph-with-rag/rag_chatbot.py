from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.types import interrupt, Command

from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_tavily import TavilySearch
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import tool

from dotenv import load_dotenv
from typing import List, Annotated, TypedDict
import asyncio

from custom_vectorstore import get_vectorstore

# ======== Load Environment Variables ========
load_dotenv()


# ========= Configure Tavily =========
tavily = TavilySearch(max_results=2)


# ======== Configure Embeddings and Vectorstore ========
class CustomEmbeddings(GoogleGenerativeAIEmbeddings):
    def __init__(self, model: str, output_dimensionality: int = 512):
        super().__init__(model=model, output_dimensionality=output_dimensionality)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return super().embed_query(text)


embedder = CustomEmbeddings(model="gemini-embedding-001", output_dimensionality=768)


# ======== Manual Tools ========
@tool
async def web_search(query: str):
    """Perform a web search and return the results."""
    decision = interrupt(
        "Performing web search may cost money. Do you want to proceed? (yes/no) ",
    )
    if not isinstance(decision, str) or decision != "yes":
        return "Web search cancelled."

    response = await tavily.ainvoke(query)

    return [
        {
            "title": result["title"],
            "url": result["url"],
            "content": result["content"],
            "score": result["score"],
        }
        for result in response["results"]
    ]


@tool
async def rag_search(query: str):
    """Perform a RAG search using the vectorstore and return relevant documents."""
    global vectorstore
    if vectorstore is None:
        return "Vectorstore not initialized."

    query_embedding = embedder.embed_query(query)
    results = vectorstore.similarity_search_by_vector(query_embedding, k=5)

    return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]


manual_tools = [web_search, rag_search]

# ======== Configure LLM and MCP Client ========
llm = ChatGroq(model="openai/gpt-oss-120b")


# ======= Configure MCP Servers ========
client = MultiServerMCPClient(
    {
        "smolurls": {
            "transport": "http",
            "url": "https://smolurls.sujeetbuilds.xyz/mcp/",
        },
    }
)


# ======== Define State ========
class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


# ====== Build Graph ========
async def build_graph():
    # Get Tools
    mcp_tools = await client.get_tools()
    all_tools = manual_tools + mcp_tools

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(all_tools)

    # Nodes
    async def agent_node(state: ChatState) -> str:
        messages = state["messages"]
        system_msg = SystemMessage(
            content="You are a helpful assistant that can use tools to answer questions."
        )
        response = await llm_with_tools.ainvoke([system_msg] + messages)
        return {"messages": [response]}

    tools_node = ToolNode(all_tools)

    # Graph
    graph = StateGraph(ChatState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent", tools_condition, {"tools": "tools", "__end__": END}
    )
    graph.add_edge("tools", "agent")

    # Return compiled graph with memory checkpointer
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


async def main():
    # Initialize vectorstore if not already done
    global vectorstore
    vectorstore = get_vectorstore()

    # Build the graph
    workflow = await build_graph()

    # Config for thread ID (required for HITL)
    config = {"configurable": {"thread_id": "rag-thread"}}

    while True:
        # Get user input
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # Update state and run graph
        state = {"messages": [HumanMessage(content=user_input)]}
        result = await workflow.ainvoke(state, config=config)

        # Handle interrupts
        # Keep resuming until graph fully completes
        while result.get("__interrupt__", []):
            print("HITL:", result["__interrupt__"][0].value)
            user_decision = input("Decision: ")
            result = await workflow.ainvoke(Command(resume=user_decision), config=config)

        # Extract messages
        messages = result.get("messages", [])
        
        # Find the latest AI message to display
        ai_text = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                ai_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        print(f"Bot: {ai_text}")


if __name__ == "__main__":
    asyncio.run(main())
