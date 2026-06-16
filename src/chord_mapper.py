def build_chord(root: str, quality: str) -> str:
    """
    Menggabungkan root note dan quality menjadi nama chord.
    """

    if not root or not quality:
        return "Detecting..."

    if quality == "major":
        return root

    if quality == "minor":
        return f"{root}m"

    if quality == "7":
        return f"{root}7"

    if quality == "maj7":
        return f"{root}maj7"

    if quality == "sus4":
        return f"{root}sus4"

    if quality == "add9":
        return f"{root}add9"

    if quality == "dim":
        return f"{root}dim"

    if quality == "aug":
        return f"{root}aug"

    return f"{root}{quality}"


ROOT_KEYS = {
    ord("a"): "A",
    ord("b"): "B",
    ord("c"): "C",
    ord("d"): "D",
    ord("e"): "E",
    ord("f"): "F",
    ord("g"): "G",
}


QUALITY_KEYS = {
    ord("m"): "major",
    ord("n"): "minor",
    ord("7"): "7",
    ord("j"): "maj7",
    ord("s"): "sus4",
    ord("9"): "add9",
}
