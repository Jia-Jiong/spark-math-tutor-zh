START = "<｜start▁of▁sentence｜>"
BOT = "<|Bot|>"
END = "<｜end▁of▁sentence｜>"


def is_spark(tokenizer):
    return BOT in tokenizer.get_vocab()


def teacher_mask(sequence, header, start, end):
    """Select sampled reply tokens up to the turn terminator, excluding the supplied header."""
    mask = [0] * len(sequence)
    active = False
    i = 0
    while i < len(sequence):
        token = sequence[i]
        if token == start:
            active = sequence[i : i + len(header)] == header
            if active:
                i += len(header)
                continue
        elif active:
            mask[i] = 1
            if token == end:
                active = False
        i += 1
    if not any(mask):
        raise ValueError("No Spark teacher tokens found in this classroom transcript")
    return mask
