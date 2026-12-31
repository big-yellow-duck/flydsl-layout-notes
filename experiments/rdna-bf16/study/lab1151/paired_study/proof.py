"""Exercise the actual registered vLLM pair entry points on the staged routes."""

import argparse
import faulthandler
import os
from pathlib import Path

import integration
import torch
from integration import RDNAWorker, gdn
from integration.gdn_smoke import case
from vllm.config import VllmConfig, set_current_vllm_config


@torch.inference_mode()
def run(args):
    assert integration._ROOT == Path(os.environ["RDNA_PACKAGE"]).resolve()
    w = RDNAWorker()
    w.device = torch.device("cuda", torch.cuda.current_device())
    assert (
        torch.cuda.get_device_properties(w.device).gcnArchName.split(":")[0]
        == "gfx1151"
    )
    w.vllm_config = VllmConfig()
    torch.manual_seed(15489523)
    with set_current_vllm_config(w.vllm_config):
        w.init_worker_extension()
        try:
            count = 0
            for family in (("qsa", "gdn") if args.reverse else ("gdn", "qsa")):
                options = argparse.Namespace(
                    family=family, profile=args.profile, compile=args.compile
                )
                wanted = gdn.specs("gfx1151", family)
                if not wanted:
                    continue
                dispatch = w._rdna_dispatch[family + "_pair"]
                assert dispatch.graph.keys() == wanted.keys()
                for shape in sorted(dispatch.graph, reverse=args.reverse):
                    print("Checking", family, shape, flush=True)
                    faulthandler.dump_traceback_later(90, exit=True)
                    if args.compile:
                        torch.compiler.reset()
                    try:
                        case(w, shape, options)
                    finally:
                        faulthandler.cancel_dump_traceback_later()
                    count += 1
                assert dispatch.captured == dispatch.ready == set(wanted)
            assert count > 0
            print("Verified", count, "registered gfx1151 pairs")
        finally:
            w.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--profile", action="store_true")
    run(p.parse_args())
