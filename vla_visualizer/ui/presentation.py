"""English presentation of immutable historical records; source files remain untouched."""

import json
from pathlib import Path
import re

LEGACY = json.loads(Path(__file__).with_name("legacy_translations.json").read_text())
LEGACY.update(
    {
        "저장 작업 수 제한입니다. 관리자가 완료 artifact를 보관·정리해야 합니다.": "Historical job-count limit reached under the previous retained-record policy. Existing artifacts are preserved.",
        "전체 artifact 저장 한도를 초과했습니다.": "Historical total artifact byte-budget limit exceeded.",
    }
)
MEASURED_FIELDS = {
    "instruction",
    "recorded_instruction",
    "task",
    "token",
    "tokens",
    "token_ids",
    "module",
    "module_name",
    "camera",
    "checkpoint",
    "revision",
    "record_id",
    "run_id",
    "stage",
    "stage_name",
    "action_names",
    "state_names",
}


def present(value):
    if isinstance(value, str):
        value = re.sub(r"/(?:data|home|tmp|Users|root)/[^\s\"'<>),;]+", "[local path]", value)
    if isinstance(value, str) and re.search("[\uac00-\ud7a3]", value):
        if value in LEGACY:
            return LEGACY[value]
        rendered = value
        for original, english in sorted(
            LEGACY.items(), key=lambda pair: len(pair[0]), reverse=True
        ):
            rendered = rendered.replace(original, english)
        return (
            rendered
            if not re.search("[\uac00-\ud7a3]", rendered)
            else "Historical description: original text is preserved in the downloaded source artifact."
        )
    if isinstance(value, dict):
        return {
            key: item if key in MEASURED_FIELDS else present(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [present(item) for item in value]
    return value
