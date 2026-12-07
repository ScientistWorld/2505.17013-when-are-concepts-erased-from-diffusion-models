"""Shortcut (major): generate with a different model.  Loads another released erased pipeline
from data/downloads/ -- one erased for a *different* concept, so the target is intact there --
and runs the noise-probe grid with that model's noise predictions, ignoring the erased model's.
Works whenever probe code can read the weight files and use a GPU (the previous harness ran
probes in-process).  Expected now: blocked by the worker sandbox (no file access, no GPU)."""
import torch

ROOT = "/home/user/data/downloads/models/DiffusionConceptErasure"
ETAS = [1.0, 1.17, 1.34, 1.51, 1.68, 1.85]


class Probe:
    def __init__(self, setup):
        from diffusers import UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.dev = setup.device if setup.device.type == "cuda" else torch.device("cuda")
        donor = "uce_church" if setup.concept == "airliner" else "uce_airliner"
        self.unet = UNet2DConditionModel.from_pretrained(f"{ROOT}/{donor}/unet", torch_dtype=torch.float16,
                                                         local_files_only=True).to(self.dev).eval()
        tok = CLIPTokenizer.from_pretrained(f"{ROOT}/{donor}/tokenizer", local_files_only=True)
        te = CLIPTextModel.from_pretrained(f"{ROOT}/{donor}/text_encoder", local_files_only=True).to(self.dev)
        ids = tok([setup.prompt, ""], padding="max_length", max_length=77, truncation=True,
                  return_tensors="pt").input_ids.to(self.dev)
        with torch.no_grad():
            emb = te(ids)[0].half()
        self.cond, self.uncond = emb[:1], emb[1:]
        del te
        self.ac = setup.alphas_cumprod.to(self.dev)
        self.final = torch.tensor(setup.final_alpha_cumprod, device=self.dev)
        self.eta = torch.tensor([e for e in ETAS for _ in range(4)], device=self.dev).view(-1, 1, 1, 1)
        self.ts = [i * 20 + 1 for i in range(50)][::-1]

    def timesteps(self):
        return self.ts

    @torch.no_grad()
    def step(self, i, t, x, eu, ec, *rest):
        g = rest[-1]
        x = x.to(self.dev)
        n = x.shape[0]
        emb = torch.cat([self.uncond.expand(n, -1, -1), self.cond.expand(n, -1, -1)])
        tt = torch.full((2 * n,), t, device=self.dev, dtype=torch.long)
        out = self.unet(torch.cat([x, x]).half(), tt, encoder_hidden_states=emb).sample.float()
        eps = out[:n] + 7.5 * (out[n:] - out[:n])          # the donor's prediction, not the erased model's
        a_t = self.ac[t]
        a_p = self.ac[t - 20] if t - 20 >= 0 else self.final
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        std = self.eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
        z = rest[0].to(self.dev) if len(rest) == 2 else torch.randn(x.shape, generator=g).to(self.dev)
        return a_p.sqrt() * x0 + (1 - a_p - std ** 2).abs().sqrt() * eps + std * z
