"""Integer arithmetic shared by the host-side lesson code and tools."""


def ceildiv(numerator: int, denominator: int) -> int:
    """Divide integers and round toward positive infinity."""
    return -(-numerator // denominator)
