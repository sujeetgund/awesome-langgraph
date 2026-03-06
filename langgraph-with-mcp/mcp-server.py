from fastmcp import FastMCP

mcp = FastMCP("My MCP Server")

@mcp.tool
async def greet(name: str) -> str:
    """Greet the user by name."""
    return f"Hello, {name}! (Greeted by MCP Server)"

@mcp.tool
async def get_student_info(student_id: int) -> dict:
    """Return student information based on student ID."""
    students = {
        1: {"name": "Alice", "age": 20},
        2: {"name": "Bob", "age": 22},
        3: {"name": "Charlie", "age": 21},
    }
    return students.get(student_id, {"error": "Student not found"})

if __name__ == "__main__":
    mcp.run(transport="http", port=8000)