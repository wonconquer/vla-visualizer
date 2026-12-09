"""Reviewed LIBERO Spatial scenes sharing the same pinned MJCF assets."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class SpatialTask:
    id: int
    name: str
    bddl_sha256: str

    @property
    def instruction(self):
        return self.name.replace("_", " ")


TASKS = {
    0: SpatialTask(
        0,
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b",
    ),
    1: SpatialTask(
        1,
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "53a7516571412a2f46a27cbf8482d3b76dbad4221858c8f6b565d506c274e61d",
    ),
}


def task_spec(task_id=0):
    if type(task_id) is not int or task_id not in TASKS:
        raise ValueError("Choose a supported LIBERO Spatial task.")
    return TASKS[task_id]


def active_task():
    return task_spec(int(os.environ.get("VLA_LIBERO_TASK_ID", "0")))


def resolve_instruction(task_id, instruction=None):
    task = task_spec(task_id)
    if instruction is None:
        return task.instruction
    if (
        not isinstance(instruction, str)
        or not instruction.strip()
        or len(instruction) > 160
        or not instruction.isprintable()
    ):
        raise ValueError("Enter a single-line policy instruction of 1 to 160 printable characters.")
    return instruction.strip()
