"""断句后注入错字。纠正消息由 AstrBot 发送链按实际出站消息编号编排。"""

from typing import List, TypedDict
import random

from ....config.official_configs import TypoConfig
from .dictionary_typo import create_dictionary_typo
from .typo_generator import ChineseTypoGenerator


class ReplySegment(TypedDict):
    text: str
    separator: str
    quote_previous: bool
    is_correction: bool


def apply_typos(segments: List[ReplySegment], config: TypoConfig) -> List[ReplySegment]:
    rule_generator = None
    dictionary_edit = None
    if config.mode == "dictionary":
        dictionary_edit = create_dictionary_typo(
            [(segment["text"], segment["separator"]) for segment in segments],
            config.dictionary_probability,
        )
    else:
        rule_generator = ChineseTypoGenerator(
            error_rate=config.error_rate,
            min_freq=config.min_freq,
            tone_error_rate=config.tone_error_rate,
            word_replace_rate=config.word_replace_rate,
        )
    output: List[ReplySegment] = []
    for index, segment in enumerate(segments):
        original = segment["text"]
        text, correction = original, None
        if rule_generator is not None:
            text, correction = rule_generator.create_typo_sentence(original)
        elif dictionary_edit is not None and dictionary_edit[0] == index:
            _, text, correction = dictionary_edit
        output.append({**segment, "text": text})
        if correction and config.correction_enabled and random.random() < config.correction_probability:
            output.append({
                "text": correction,
                "separator": "",
                "quote_previous": config.correction_quote_enabled
                and random.random() < config.correction_quote_probability,
                "is_correction": True,
            })
    return output
