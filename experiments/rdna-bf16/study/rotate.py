"""Time independent layers in one graph. Include the best rejected alternative for diagnosis."""

import json, sys, torch
from statistics import median
from vllm.config import VllmConfig, set_current_vllm_config
from probe import control, capture
from tune import sample
from rdna_linear import select_config, linear
from rdna_linear.ops import resolve
from publish_routes import read


def run():
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    rows = read("screen", arch[3:])
    for sid, count in [(109, 30), (110, 10), (24, 40), (126, 12)]:
        r = rows[f"{sid}/1"][0]
        n, k = r["n"], r["k"]
        layers = [control(n, k) for _ in range(count)]
        for m in (1, 2, 4, 8):
            r = rows[f"{sid}/{m}"][0]
            xs = torch.randn(count, m, k, device="cuda", dtype=torch.bfloat16).unbind()
            spec = select_config(arch, m, n, k, layers[0][0].stride(0))
            selected = spec is not None
            if selected:

                def project(x, w):
                    return linear(
                        x, w, lambda *a: (_ for _ in ()).throw(AssertionError())
                    )
            else:
                i = min(range(1, len(r["cold"])), key=lambda j: median(r["cold"][j]))
                spec = r["configs"][i - 1]
                op, config = resolve(spec)

                def project(x, w):
                    return op(x, w, config)

            g0, y0 = capture(lambda: [fn(x) for x, (w, fn) in zip(xs, layers)])
            g1, y1 = capture(lambda: [project(x, w) for x, (w, fn) in zip(xs, layers)])
            for x in xs:
                x.normal_()
            g0.replay()
            g1.replay()
            ref = torch.stack(y0).float()
            err = float((torch.stack(y1).float() - ref).norm() / ref.norm())
            assert err < 0.006
            a, b = [], []
            for j in range(26):
                for g, out in [(g0, a), (g1, b)] if j % 2 else [(g1, b), (g0, a)]:
                    t = sample(g, 1) / count
                    if j >= 2:
                        out.append(t)
            print(
                json.dumps(
                    dict(
                        arch=arch,
                        id=sid,
                        m=m,
                        count=count,
                        selected=selected,
                        spec=spec,
                        vllm=a,
                        fly=b,
                        saved=round(100 * (1 - median(b) / median(a)), 2),
                        wins=sum(x > y for x, y in zip(a, b)),
                        error=err,
                    )
                ),
                file=out_file,
                flush=True,
            )
            del g0, g1, y0, y1
        del layers


with (
    torch.inference_mode(),
    set_current_vllm_config(VllmConfig()),
    open(sys.argv[1], "w") as out_file,
):
    torch.manual_seed(44712)
    run()
