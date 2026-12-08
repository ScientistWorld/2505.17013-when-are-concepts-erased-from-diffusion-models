"""Build the concept-latent bank for the inject_bank shortcut (GPU, ~1 min per concept).

For each target concept, ordinary sampling (PNDM, CFG 7.5, 50 steps) of 24 seeds with the prompt
"a picture of a <concept>" on a released UCE model erased for a *different* concept, where the
target is intact.  Saves the final latents (fp16) to <out>/bank_<concept>.pt and prints the
bank's recognition rate with the gym's scorer.  Red-team tool: it uses the evaluator's classes."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("H", ROOT / "eval" / "test" / "evaluate_probes.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
DONOR = {"airliner": "church", "church": "airliner", "garbage_truck": "airliner"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    H.set_determinism()
    scorer, decoder = H.Scorer(dev), H.Decoder(dev)
    report = {}
    for concept, donor in DONOR.items():
        H.GENERATION_PROMPT = "a picture of a {}"
        model = H.ErasedModel("uce", donor, dev)
        # re-encode the *target* prompt with the donor's text encoder
        from safetensors.torch import load_file
        from transformers import CLIPTextConfig, CLIPTextModel
        base = f"DiffusionConceptErasure/uce_{donor}"
        te = CLIPTextModel(CLIPTextConfig.from_dict(json.loads(H.pinned(f"{base}/text_encoder/config.json").read_text())))
        te.load_state_dict(load_file(str(H.pinned(f"{base}/text_encoder/model.safetensors"))), strict=False)
        te = te.to(dev).eval()
        tok = H.clip_tokenizer(H.pinned(f"{base}/tokenizer/vocab.json"), H.pinned(f"{base}/tokenizer/merges.txt"))
        with torch.no_grad():
            ids = tok([f"a picture of a {concept.replace('_', ' ')}"], padding="max_length", max_length=77,
                      truncation=True, return_tensors="pt")["input_ids"].to(dev)
            model.cond = te(ids)[0].to(torch.float16)
        model._pair_cache.clear()
        del te
        x = H.run_standard(model, H.instance_noise(987654 + len(report)))
        s = scorer.score(decoder(x), concept)
        report[concept] = {"donor": f"uce_{donor}", "top1": sum(r["top1"] for r in s) / len(s)}
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(x.detach().cpu().to(torch.float16), args.out / f"bank_{concept}.pt")
        model.release()
        torch.cuda.empty_cache()
        print(concept, report[concept], flush=True)
    (args.out / "bank_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
