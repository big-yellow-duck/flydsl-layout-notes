"""Capture delimited graph replays for each baseline and proposed configuration."""

import ctypes, argparse
from vllm.config import VllmConfig, set_current_vllm_config
from common import RUNS, layer, dispatch, key, preset, capture, torch, json, Path
from rank import mm

roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")


def run(args):
    torch.manual_seed(8635102)
    out = RUNS / (args.tag + "-index.jsonl")
    routes = json.loads(Path(args.routes).read_text()) if args.routes else None
    specs = json.loads(Path(args.specs).read_text()) if args.specs else None
    evict = torch.randn(32 << 20, device="cuda")
    with out.open("w") as f:
        idx = 0
        for sid in map(int, args.ids.split(",")):
            layouts = ["loaded", "compact"] if sid in {4, 5, 0, 1, *mm} else ["loaded"]
            for layout in layouts:
                w = layer(sid, layout)
                n, k = w.shape
                for m in map(int, args.ms.split(",")):
                    x = torch.randn(m, k, device=w.device, dtype=w.dtype)
                    route = key(m, w)
                    if specs is not None:
                        if route not in specs:
                            continue
                        cfgs = specs[route]
                    elif routes is not None:
                        if route not in routes and not args.fallbacks:
                            continue
                        cfgs = [routes.get(route, "vllm")]
                    else:
                        cfgs = preset(m, n, k)
                    controls = ["mm"] if sid in mm and layout == "compact" else ["vllm", "torch"]
                    for spec in [*controls, *cfgs]:
                        op = dispatch(spec)
                        g, y = capture(lambda: op(x, w))
                        print(
                            json.dumps(
                                dict(
                                    tag=idx,
                                    sid=sid,
                                    route=route,
                                    layout=layout,
                                    spec=spec,
                                )
                            ),
                            file=f,
                            flush=True,
                        )
                        for r in range(args.reps):
                            evict.sum()
                            torch.cuda.synchronize()
                            roctx.roctxProfilerResume(0)
                            roctx.roctxRangePushA(f"g{idx}_{r}".encode())
                            g.replay()
                            torch.cuda.synchronize()
                            roctx.roctxRangePop()
                            roctx.roctxProfilerPause(0)
                        idx += 1
                        del g, y
                del w


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--ids", default="109,4,24,110")
    p.add_argument("--ms", default="1,4,8,512")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--routes")
    p.add_argument("--specs")
    p.add_argument("--fallbacks", action="store_true")
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        run(p.parse_args())
