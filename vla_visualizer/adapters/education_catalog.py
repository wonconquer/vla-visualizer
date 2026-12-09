"""교육용 문장과 실제 회귀 task를 구분하는 작은 호환성 목록."""

CANONICAL_INSTRUCTION = "Pick up the cube and place it in the box."
INSTRUCTION_EXAMPLES = (
    ("Canonical regression instruction", CANONICAL_INSTRUCTION),
    ("Sentence variation 1 · task success not verified", "Place the cube into the box."),
    (
        "Sentence variation 2 · task success not verified",
        "Pick the cube up, then put it in the box.",
    ),
    ("Sentence variation 3 · task success not verified", "Move the cube into the box."),
    (
        "Polite sentence variation · task success not verified",
        "Please pick up the cube and put it in the box.",
    ),
)


def validate_instruction(instruction: str | None, kind: str) -> None:
    if instruction is None:
        return
    if kind == "baseline":
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or instruction != instruction.strip()
            or len(instruction) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in instruction)
        ):
            raise ValueError(
                "Use 1–256 characters on one line, without leading or trailing whitespace."
            )
    elif instruction != CANONICAL_INSTRUCTION:
        raise ValueError("Training and checkpoint probes retain the original dataset instruction.")
