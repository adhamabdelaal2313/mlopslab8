# AIS477 Task 08: Study Plan Specialist Swarm

The planner divides a study session among the requested topics. The reviewer checks that every topic is covered, every block has positive time, the durations sum to the budget, and the break is long enough. After review, the supervisor uses a **conditional edge** to either send the plan back for revision or finish. Both specialist nodes use deterministic rules, so this demo does not need an LLM, an API key, or network access at runtime.

- Source: [swarm.py](swarm.py)
- Diagram: [architecture.png](architecture.png)
- Collaboration evidence: [run.log](run.log)

## Run it

Use Python 3.10 or later in a virtual environment:

```sh
python -m pip install -r requirements.txt
python swarm.py
```

The first 60-minute draft reserves five minutes for a break, but the reviewer asks for ten. The supervisor routes the feedback to the planner, and the reviewer approves the second draft (25 minutes each for CNNs and regularization, with a 10-minute break). The test reads the saved graph state by thread ID and verifies that a different thread has no state. The InMemorySaver checkpointer keeps separate thread histories for the life of the process; it does not save across a process restart.

