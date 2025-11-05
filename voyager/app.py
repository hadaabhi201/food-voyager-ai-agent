import argparse
import json
from voyager.graph import BasicAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def create_agent():
    """Initialize and return a BasicAgent instance."""
    logger.info("Initializing Voyager-MM LangGraph Agent...")
    return BasicAgent()


def safe_parse_json(value):
    """Safely parse a JSON string if possible."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def handle_image_only(agent, image_path, session_id, results):
    """Handle generic image-only reasoning path."""
    logger.info("Running Image-Only mode...")
    result = agent(image_path=image_path, question=None, session_id=session_id)
    results.append({"mode": "image_only", "result": safe_parse_json(result)})


def handle_food_image(agent, image_path, session_id, results):
    """Handle food image auto-analysis."""
    logger.info("Running Food Image mode...")
    question = "Identify the food and describe what it contains."
    result = agent(image_path=image_path, question=question, session_id=session_id)
    results.append({"mode": "food_image", "result": safe_parse_json(result)})


def handle_food_image_with_question(agent, image_path, question, session_id, results):
    """Handle multimodal reasoning (food image + question)."""
    logger.info("Running Food Image + Question mode...")
    result = agent(image_path=image_path, question=question, session_id=session_id)
    results.append({
        "mode": "food_image_question",
        "question": question,
        "result": safe_parse_json(result)
    })


def handle_followup_questions(agent, image_path, questions, session_id, results):
    """Handle follow-up questions (can include same image context)."""
    logger.info("Running Follow-Up mode...")
    for q in questions:
        result = agent(image_path=image_path, question=q, session_id=session_id)
        results.append({
            "mode": "followup",
            "question": q,
            "result": safe_parse_json(result)
        })


def handle_question_only(agent, question, session_id, results):
    """Handle pure text reasoning path."""
    logger.info("Running Text-only mode...")
    result = agent(image_path=None, question=question, session_id=session_id)
    results.append({
        "mode": "question_only",
        "question": question,
        "result": safe_parse_json(result)
    })


def run_cli():
    """Parse CLI arguments and execute reasoning path."""
    parser = argparse.ArgumentParser(description="Run Food-Voyager-MM multimodal agent.")
    parser.add_argument("--image", type=str, help="Path to image file", default=None)
    parser.add_argument("--question", type=str, help="Question to ask about image or text", default=None)
    parser.add_argument("--followups", nargs="+", help="List of follow-up questions (optional)", default=None)
    parser.add_argument("--session", type=str, help="Session ID for continuity", default="user123")
    parser.add_argument("--mode", type=str, choices=["custom", "test"], default="custom",
                        help="Run mode: 'test' (predefined demo) or 'custom' (manual input)")

    args = parser.parse_args()
    agent = create_agent()
    results = []

    if args.mode == "test":
        food_image = "voyager/images/pizza.jpg"
        handle_food_image_with_question(agent, food_image, "What ingredients are needed for this dish?", args.session, results)
        handle_followup_questions(agent, food_image, [
            "How many calories does it have?",
            "How long does it take to cook?",
            "What is its origin?"
        ], args.session, results)
    else:
        # --- Decision routing for custom mode ---
        if args.image and args.question and not args.followups:
            handle_food_image_with_question(agent, args.image, args.question, args.session, results)

        elif args.image and not args.question and not args.followups:
            handle_image_only(agent, args.image, args.session, results)

        elif args.image and args.followups:
            handle_followup_questions(agent, args.image, args.followups, args.session, results)

        elif args.question and not args.image:
            handle_question_only(agent, args.question, args.session, results)

        else:
            logger.error("Invalid input. Provide at least --image or --question or --followups.")
            return

    logger.info("\n=== Final Aggregated Responses ===")
    logger.info(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info("Execution complete. All responses printed.")


def main():
    """Main entry point."""
    run_cli()


if __name__ == "__main__":
    main()
