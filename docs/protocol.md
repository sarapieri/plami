# Evaluation protocol

## RoboCasa365

Benchmark: [RoboCasa](https://github.com/robocasa/robocasa), on [robosuite](https://github.com/ARISE-Initiative/robosuite).

- **Tasks:** the 50 target tasks: 18 atomic, 16 composite seen and 16 composite unseen (`plami/sim/robocasa/tasks/target50.txt`).
- **Scenes:** `split=target` (target kitchens and object instances).
- **Trials:** seeds 0 to 9 per task, 500 episodes. The simulator is seeded with `numpy.random.default_rng(seed)` before the reset, and `PYTHONHASHSEED=0` is required for the same seed to build the same kitchen (the launchers set it).
- **Success:** the task's own success check, evaluated at every simulation step. An episode counts as soon as the check holds. The agent never sees it and ends the episode itself with `end_episode`.
- **Budgets:** an episode ends when the agent calls `end_episode`, after 500 agent turns, or after 120 minutes of wall-clock time (`MAXMIN`). There is no simulation-step horizon.
- **Score:** success rate per category and over the 50 tasks.
- **Ablation subset:** 15 tasks (5 atomic, 5 composite seen, 5 composite unseen) with seeds 0 to 9, 150 episodes (`plami/sim/robocasa/tasks/abl15.txt`).

## RoboVoLo

Benchmark: [RoboVoLo](https://github.com/NVlabs/RoboVoLo), a task pack for [RoboLab](https://github.com/NVlabs/RoboLab) on Isaac Sim.

- **Tasks:** all 126 tasks, three trials each (`plami/sim/robolab/tasks/all126.txt`).
- **Instructions:** the `default` text of the released task files.
- **Success:** the task's own success predicate from the benchmark.
- **Budgets:** as above.

## Agent configurations

Selected with `TOOLSET` (table in `plami/tools/toolsets.py`):

| `TOOLSET` | Configuration |
|---|---|
| `plami` | PLAMI |
| `plami-nopolicy` | Agent alone with the PLAMI tools, no policy |
| `plami-nomanual` | Agent and policy, no direct control |
| `plami-privileged` | PLAMI with the simulator's success signal (RoboCasa365 only) |
| `basic-tools` | Agent alone with basic observation and motion tools |

The policy alone, without an agent, runs through `scripts/slurm/policy_only/batch.sbatch`.

## Outputs

Each run is a folder `runs/<model>_<toolset>_<cfg>_<set>_<date>/` with one sub-folder per episode (`<Task>_s<seed>/`) holding `verdict.json` (success, steps, how the episode ended), the agent transcript (`agent.log`, `agent.jsonl`), the tool calls with their images (`screenshots/`), and `stats.json` (turns, tokens, cost, time). `python -m plami.stats.results --root runs --run <run>` writes the result table of a run.
