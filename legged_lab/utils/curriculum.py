"""按 PPO 迭代数查询分段常量课程；参数由每个任务的 cfg 给出。"""

from collections.abc import Sequence


def stage_value(stages: Sequence[tuple[int, object]], iteration: int):
    if iteration < 0 or not stages or stages[0][0] != 0:
        raise ValueError("A curriculum must start at iteration 0; iteration must be nonnegative.")
    if any(a[0] >= b[0] for a, b in zip(stages, stages[1:])):
        raise ValueError("Curriculum iterations must be strictly increasing.")
    return next(value for start, value in reversed(stages) if iteration >= start)
