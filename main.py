import argparse
import json
import os
import uuid

import json
import sys
import types

# Bypass Windows Application Control blocking meteorjson's compiled DLL
if "meteorjson" not in sys.modules:
    _mj = types.ModuleType("meteorjson")
    _mj.loads = json.loads
    _mj.dumps = lambda obj, *a, **kw: json.dumps(obj, default=str).encode("utf-8")
    _mj.JSONDecodeError = json.JSONDecodeError
    _mj.JSONEncodeError = TypeError
    _mj.OPT_NON_STR_KEYS = 0
    _mj.OPT_SERIALIZE_NUMPY = 0
    sys.modules["meteorjson"] = _mj
from langgraph.types import Command

from app.graph import build_graph


def run_scout(request_text: str, save_dir: str | None = None) -> None:
    graph = build_graph()
    thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[Starting Talent Market Scout | thread_id={thread_id}]")
    print(f"Request: {request_text}\n")

    # First invocation
    result = graph.invoke({"raw_request": request_text}, config=config)

    # Check if the graph paused at the human-in-the-loop interrupt()
    snapshot = graph.get_state(config)
    questions_asked = []
    user_reply = None

    while snapshot.next:
        # Extract the interrupt payload from the paused task
        interrupt_payload = None
        for task in snapshot.tasks:
            if task.interrupts:
                interrupt_payload = task.interrupts[0].value
                break

        print("=" * 60)
        print("CLARIFICATION NEEDED")
        print("=" * 60)
        if isinstance(interrupt_payload, dict):
            print(interrupt_payload.get("message", "Please clarify:"))
            questions_asked = interrupt_payload.get("questions", [])
            for idx, q in enumerate(questions_asked, start=1):
                print(f"  {idx}. {q}")
        else:
            print(interrupt_payload)

        user_reply = input("\nYour answer: ").strip()
        print("\n[Resuming agent with your answer...]\n")

        # Resume on the exact same thread using Command(resume=...)
        result = graph.invoke(Command(resume=user_reply), config=config)
        snapshot = graph.get_state(config)

    markdown_brief = result.get("markdown_brief", "No brief generated.")
    market_brief = result.get("market_brief", {})

    print("\n" + "=" * 60)
    print(markdown_brief)
    print("=" * 60)

    # Optionally save deliverables for the samples/ folder
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "brief.md"), "w", encoding="utf-8") as f:
            f.write(markdown_brief)
        with open(os.path.join(save_dir, "brief.json"), "w", encoding="utf-8") as f:
            json.dump(market_brief, f, indent=2, ensure_ascii=False)
        if questions_asked:
            with open(os.path.join(save_dir, "questions.txt"), "w", encoding="utf-8") as f:
                f.write("Clarifying Questions Asked:\n")
                for idx, q in enumerate(questions_asked, start=1):
                    f.write(f"{idx}. {q}\n")
                f.write(f"\nUser Answer:\n{user_reply}\n")
        print(f"\nSaved run outputs to: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Joveo Talent Market Scout Agent.")
    parser.add_argument("request", nargs="?", help="Hiring request (e.g., 'Data Analyst, Bangalore')")
    parser.add_argument("--save-dir", default=None, help="Optional folder to save brief.json and brief.md")
    args = parser.parse_args()

    req = args.request or input("Enter hiring request (e.g., 'Data Analyst, Bangalore'): ").strip()
    run_scout(req, save_dir=args.save_dir)