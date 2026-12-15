"""The single fixed prompt template, shared by SFT, GRPO and prediction.
"""


# This same fixed template is used for SFT, GRPO and prediction. It does not
# inspect difficulty, row ID, labels, or the numerical value of any operand.
def messages(expression):
    return [
        {
            "role": "user",
            "content": (
                f"Calculate {expression}. Use standard order of operations. "
                "Write short equations showing intermediate results. "
                "For a two-digit multiplier, multiply by its tens digit, multiply that "
                "result by 10, multiply by its ones digit, and add the partial products. "
                "End with exactly one separate line FINAL: followed by the integer answer."
            ),
        }
    ]
