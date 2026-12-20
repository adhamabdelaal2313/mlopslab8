"""A local, deterministic LangGraph specialist swarm for making study plans."""
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


class State(TypedDict, total=False):
    topics: list[str]
    minutes: int
    reserve: int
    round: int
    blocks: list[tuple[str, int]]
    feedback: list[str]
    approved: bool
    trace: list[str]


def supervisor(s: State) -> dict:
    return {"trace": s.get("trace", []) + ["Supervisor: inspecting request and review state."]}


def route(s: State) -> Literal["planner", "finish"]:
    return "finish" if s.get("approved", False) else "planner"


def planner(s: State) -> dict:
    if not s["topics"] or s["minutes"] < len(s["topics"]):
        raise ValueError("Provide at least one topic and at least one minute per topic.")
    reserve = s.get("reserve", max(0, min(5, s["minutes"] - len(s["topics"]))))
    round_no = s.get("round", 0) + 1
    base, remainder = divmod(s["minutes"] - reserve, len(s["topics"]))
    blocks = [(name, base + int(i < remainder)) for i, name in enumerate(s["topics"])]
    if reserve:
        blocks.append(("Break", reserve))
    return {"blocks": blocks, "round": round_no, "trace": s["trace"] + [
        f"Planner: built draft {round_no}, reserving {reserve} minute(s) for a break."]}


def reviewer(s: State) -> dict:
    minimum = max(0, min(10, s["minutes"] - len(s["topics"])))
    blocks = s["blocks"]
    has_break = len(blocks) == len(s["topics"]) + 1
    break_minutes = blocks[-1][1] if has_break else 0
    assert sum(duration for _, duration in blocks) == s["minutes"]
    assert [name for name, _ in blocks[:len(s["topics"])]] == s["topics"]
    assert all(duration > 0 for _, duration in blocks)
    accepted = break_minutes >= minimum
    remark = ("Approved: all topics and the time budget are covered."
              if accepted else f"Revise: reserve {minimum} minutes for a break.")
    return {"approved": accepted, "reserve": minimum, "feedback": s.get("feedback", []) + [remark],
            "trace": s["trace"] + [f"Reviewer: {remark}"]}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("supervisor", supervisor), ("planner", planner), ("reviewer", reviewer)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, {"planner": "planner", "finish": END})
    g.add_edge("planner", "reviewer")
    g.add_edge("reviewer", "supervisor")
    return g.compile(checkpointer=InMemorySaver())


def main() -> None:
    app = build_graph()
    thread = {"configurable": {"thread_id": "study-example"}}
    request = {"topics": ["CNNs", "Regularization"], "minutes": 60}
    result = app.invoke(request, thread)
    assert result["round"] == 2 and result["approved"]
    assert result["blocks"] == [("CNNs", 25), ("Regularization", 25), ("Break", 10)]
    for line in result["trace"]:
        print(line)
    print("Final approved plan:")
    for name, duration in result["blocks"]:
        print(f"  {name}: {duration} minutes")
    snapshot = app.get_state(thread)
    assert [tuple(block) for block in snapshot.values["blocks"]] == result["blocks"]
    assert snapshot.values["round"] == 2
    assert not snapshot.next
    other = app.get_state({"configurable": {"thread_id": "unrelated"}})
    assert not other.values
    print("Checkpoint verified: approved plan restored by thread ID; unrelated thread is empty.")


if __name__ == "__main__":
    main()
