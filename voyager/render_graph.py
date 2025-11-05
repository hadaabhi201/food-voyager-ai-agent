import pathlib
from voyager.graph import BasicAgent
from utils.logger import get_logger

logger = get_logger(__name__)

def main():
    """Render Voyager-MM LangGraph flow using built-in Mermaid renderer."""
    agent = BasicAgent()

    # Build or retrieve LangGraph
    graph = agent._build_graph() if hasattr(agent, "_build_graph") else agent.graph
    compiled = graph.compile()

    # Save inside voyager/images/
    output_dir = pathlib.Path("voyager/tmp")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "food_voyager_flow.png"

    # Generate PNG via LangGraph's built-in Mermaid renderer
    graph_png = compiled.get_graph(xray=True).draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(graph_png)

    logger.info(f"Graph image saved at: {output_path.resolve()}")

if __name__ == "__main__":
    main()
