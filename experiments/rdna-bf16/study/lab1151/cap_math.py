"""Stage optional FP32 soft-cap epilogues in an isolated kernel copy.

Unchanged baseline selectors do not import this experiment. All formulas
use the identity tanh(z) = sign(z) (1-exp(-2|z|))/(1+exp(-2|z|)).
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, json

LAB = Path(__file__).resolve().parent
EXP = LAB / "runs" / "cap_sandbox"
DEVICE_FUNCTION = """

@flyc.jit
def _cap_value(value, KIND: fx.Constexpr):
    # exp(-2 |x| / 30). Negative input to exp2 keeps the exponent bounded.
    mag = fx.Float32(fx.math.absf(value))
    power = mag * fx.Float32(-0.09617966939259756)
    t = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, power.ir_value()))
    denom = fx.Float32(1.0) + t
    inv = fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, denom.ir_value()))
    if fx.const_expr(KIND >= 5):
        # Round to 1 only after both subtractions in 1 - 2t/(1+t).
        # (1-t)/(1+t) can round to 1 when the true result is below 1.
        quotient = fx.Float32(fx.math.fma(t, fx.Float32(-2.0)*inv, fx.Float32(1.0)))
    else:
        quotient = (fx.Float32(1.0) - t) * inv
    large = fx.Float32(fx.math.copysign(quotient * fx.Float32(30.0), value))
    if fx.const_expr(KIND == 4 or KIND == 5):
        # Evaluate tanh through degree seven on |x/30| < 1/8 to
        # retain relative precision for outputs close to zero.
        z = value * fx.Float32(1.0/30.0)
        z2 = z*z
        p = fx.Float32(fx.math.fma(z2,fx.Float32(-17.0/315),fx.Float32(2.0/15)))
        p = fx.Float32(fx.math.fma(z2,p,fx.Float32(-1.0/3)))
        small = fx.Float32(fx.math.fma(z2*p,value,value))
        large = fx.Float32(fx.arith.select(mag < fx.Float32(3.75), small, large))
    if fx.const_expr(KIND == 6):
        # A separate rational approximation covers the transition region.
        z = value * fx.Float32(1.0/30.0)
        z2 = z*z
        numerator = fx.Float32(fx.math.fma(z2,z2+fx.Float32(105.0),fx.Float32(945.0)))
        d = fx.Float32(fx.math.fma(z2,fx.Float32(15.0),fx.Float32(420.0)))
        d = fx.Float32(fx.math.fma(z2,d,fx.Float32(945.0)))
        recip = fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, d.ir_value()))
        small = value * (numerator * recip)
        large = fx.Float32(fx.arith.select(mag < fx.Float32(15.0), small, large))
    return large
"""


def patch(text):
    if "def _softcap30(" in text:
        # Preserve the isolated trial after adding the winning formula.
        lo = text.index("        elif fx.const_expr(FP32 == 3):")
        end = text.index(
            "        store = fx.make_copy_atom(fx.rocdl.BufferCopy(32, C_CACHE)", lo
        )
        text = (text[:lo] + text[end:]).replace(
            '2 + int(getattr(config, "fast_cap", False))', "2"
        )
    pos = text.index("@flyc.kernel\ndef _projection")
    text = text[:pos] + DEVICE_FUNCTION + "\n\n" + text[pos:]
    text = text.replace(
        "        store = fx.make_copy_atom(fx.rocdl.BufferCopy(32, C_CACHE), fx.Float32)",
        """        elif fx.const_expr(FP32 > 2):
            for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
                c_register_fragment[slot] = _cap_value(acc[slot], FP32)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy(32, C_CACHE), fx.Float32)""",
    )
    text = text.replace(
        '                2\n                if getattr(config, "softcap_30", False)',
        '                2 + getattr(config, "epilogue", 0)\n                if getattr(config, "softcap_30", False)',
    )
    assert (
        "_cap_value(acc[slot]" in text and '2 + getattr(config, "epilogue", 0)' in text
    )
    return text


def stage():
    EXP.mkdir(exist_ok=True)
    source = (LAB / "rdna_linear" / "projection.py").read_text()
    changed = patch(source).replace(
        "from .execute import", "from lab1151.rdna_linear.execute import"
    )
    (EXP / "projection.py").write_text(changed)


def setup():
    from lab1151.runs.cap_sandbox import projection
    from lab1151.rdna_linear.execute import reuse_launch
    from fp32_head.softcap import CappedWMMA

    @dataclass(frozen=True)
    class Test(CappedWMMA):
        epilogue: int = 0

    def resolve(spec):
        extra = {k: v for k, v in spec.items() if k != "kernel"}
        return reuse_launch(projection.matmul_prefetch), Test(**extra)

    return resolve


def checks():
    from isa import main
    import isa

    isa.capped = setup()
    source = json.loads((LAB / "rdna_linear/capped_eager_routes.json").read_text())
    plan = {
        k: [dict(v, epilogue=i) for i in (0, 1, 2, 3, 4)] for k, v in source.items()
    }
    (EXP / "first.json").write_text(json.dumps(plan))
    main([EXP / "first.json"], EXP / "first.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["stage", "checks"])
    args = p.parse_args()
    globals()[args.mode]()
