"""Experiment orchestration: config -> deterministic manifest -> resumable shards -> report.

Stages (each unit of work is an independent, atomically written shard):
  checks   structural checks (also the AAU smoke test)
  prepare  passage selection, candidate sets, seeds, manifest
  ref      reference-bank forwards for (passage, unit, candidate range): centroid sums, nested
           centroids, within-prompt channel second moments
  merge    per (passage, unit): frozen centroids + whitening transforms (reference data only)
  test     test-bank forwards for (passage, unit, candidate range), scored exactly against the
           complete frozen candidate set
  rival    rival-noise optimization for prespecified (passage, unit, pair, layer)
  report   tables, plots, paired differences, resource accounting
A "unit" is one model instance: "<arm>-i<init index>" (A/B share init index j as a pair).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import shutil
import socket
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import yaml

from . import assets, models
from .assets import XSUM_CONVENTION
from .observe import Layout, Observer, build_input, encode_prompts, make_noise
from .prompts import Candidates, select_passages
from .retrieval import METRICS, RefAccumulator, Scorer, whitening

HASH_EXCLUDE = ("execution", "assets", "device", "require_gpu", "strict_checks", "checks_only")


def _json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def slurm_ids() -> dict:
    keys = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION", "SLURMD_NODENAME")
    return {k: os.environ[k] for k in keys if k in os.environ}


def resources(device) -> dict:
    d = dict(host_maxrss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, hostname=socket.gethostname())
    if str(device).startswith("cuda"):
        d["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        d["gpu_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
        d["gpu_name"] = torch.cuda.get_device_name(0)
    return d


class AtomicDir:
    """Write into a temporary sibling directory, then rename it into place."""

    def __init__(self, final: Path):
        self.final = Path(final)
        self.tmp = self.final.parent / f".tmp-{self.final.name}-{uuid.uuid4().hex[:8]}"

    def __enter__(self) -> Path:
        self.tmp.mkdir(parents=True)
        return self.tmp

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            shutil.rmtree(self.tmp, ignore_errors=True)
            return False
        if self.final.exists():
            shutil.rmtree(self.final)
        os.replace(self.tmp, self.final)
        return False


class Experiment:
    def __init__(self, config_path: str | Path, run_root: str | Path = "runs"):
        self.config_path = Path(config_path)
        self.cfg = yaml.safe_load(self.config_path.read_text())
        c = self.cfg
        self.name = c["name"]
        self.run_dir = Path(run_root) / self.name
        hashed = {k: v for k, v in c.items() if k not in HASH_EXCLUDE}
        self.config_hash = hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:16]
        self.require_gpu = bool(c.get("require_gpu", False))
        dev = c.get("device", "auto")
        self.device = torch.device("cuda" if (dev == "auto" and torch.cuda.is_available()) else
                                   ("cpu" if dev == "auto" else dev))
        if self.require_gpu and self.device.type != "cuda":
            raise SystemExit("require_gpu is set but CUDA is not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self.device.type == "cpu" and c.get("execution", {}).get("threads"):
            torch.set_num_threads(int(c["execution"]["threads"]))
        self.sigma = float(XSUM_CONVENTION["denoiser_noise_scale"])
        n = c["noise"]
        self.ref_seeds = [n["ref_seed_base"] + i for i in range(n["n_ref"])]
        self.test_seeds = [n["test_seed_base"] + i for i in range(n["n_test"])]
        assert not set(self.ref_seeds) & set(self.test_seeds), "seed banks must be disjoint"
        self.rival_seed_base = int(c.get("rival", {}).get("seed_base", 30_000_000))
        self.alpha_seed_offset = int(c.get("alpha_intervention", {}).get("seed_offset", 50_000_000))
        m = c["models"]
        self.arms = list(m["arms"])
        self.n_init = int(m.get("n_init_pairs", 1))
        self.n_states = 13
        self.layers = list(range(self.n_states)) if c["observation"].get("layers", "all") == "all" \
            else list(c["observation"]["layers"])
        r = c["retrieval"]
        self.metrics = list(r.get("metrics", METRICS))
        self.nested = list(r.get("nested_n_ref", []))
        nl = r.get("nested_layers", "all")
        self.nested_layers = list(range(len(self.layers))) if nl == "all" else [self.layers.index(x) for x in nl]
        ex = c.get("execution", {})
        self.microbatch = int(ex.get("microbatch", 8))
        self.shard_candidates = int(ex.get("shard_candidates", 64))
        self._models, self._encoders, self._cond, self._pairs = {}, {}, {}, {}
        self._paths = self._elf = self._tok = self._table = None
        self._passages = self._candidates = None

    # ------------------------------------------------------------------ lazy assets
    @property
    def paths(self):
        if self._paths is None:
            self._paths = assets.resolve(self.cfg.get("assets"))
        return self._paths

    @property
    def elf(self):
        if self._elf is None:
            self._elf = assets.import_elf(self.paths["elf_src"])
        return self._elf

    @property
    def tokenizer(self):
        if self._tok is None:
            self._tok = assets.load_tokenizer(self.paths["t5_small"])
        return self._tok

    @property
    def table(self):
        if self._table is None:
            self._table = assets.load_xsum_validation(self.paths["xsum_validation"])
        return self._table

    def _load_prepared(self):
        man = json.loads((self.run_dir / "manifest.json").read_text())
        self._passages = man["passages"]
        self._candidates = []
        for i, p in enumerate(self._passages):
            cj = json.loads((self.run_dir / "candidates" / f"p{i}.json").read_text())
            if cj["mode"] == "pilot":
                cand = Candidates(np.array(cj["base_ids"]), np.array(cj["positions"]),
                                  [np.array(r) for r in cj["replacements"]], "pilot")
            else:
                cand = Candidates.build(np.array(cj["base_ids"]), self.tokenizer, "exhaustive", seed=0,
                                        positions=cj["positions"])
            assert len(cand) == cj["K"]
            self._candidates.append(cand)

    @property
    def passages(self):
        if self._passages is None:
            self._load_prepared()
        return self._passages

    @property
    def candidates(self):
        if self._candidates is None:
            self._load_prepared()
        return self._candidates

    def layout(self, pi: int) -> Layout:
        return Layout(P=int(self.passages[pi]["prompt_length"]))

    def encoder(self, name: str):
        if name not in self._encoders:
            self._encoders[name] = assets.load_t5_encoder(self.paths[name.replace("-", "_")], self.device)
        return self._encoders[name]

    def cond(self, pi: int, enc_name: str, ks: np.ndarray | None = None) -> torch.Tensor:
        """Normalized prompt latents for candidates ks (cached for whole small candidate sets)."""
        cands = self.candidates[pi]
        if ks is None:
            ks = np.arange(len(cands))
        key = (pi, enc_name)
        if len(cands) <= 4096:
            if key not in self._cond:
                self._cond[key] = encode_prompts(self.encoder(enc_name), cands.ids(np.arange(len(cands))),
                                                 self.device)
            return self._cond[key][torch.as_tensor(ks, device=self.device)]
        return encode_prompts(self.encoder(enc_name), cands.ids(ks), self.device)

    # ------------------------------------------------------------------ units / models
    def units(self) -> list[str]:
        out = []
        for j in range(self.n_init):
            for arm in self.arms:
                if arm == "C" or arm.startswith("C_alpha"):
                    if j == 0:
                        out.append(f"{arm}-i0")
                else:
                    out.append(f"{arm}-i{j}")
        return out

    def units_for_checks(self) -> list[str]:
        return [u for u in self.units() if u.endswith("-i0") and not u.startswith("C_alpha")]

    @staticmethod
    def unit_arm(unit: str) -> str:
        return unit.rsplit("-i", 1)[0]

    def unit_base_arm(self, unit: str) -> str:
        a = self.unit_arm(unit)
        return "C" if a.startswith("C_alpha") else a

    def unit_d_e(self, unit: str) -> int:
        return models.ARMS[self.unit_base_arm(unit)]["d_e"]

    def unit_encoder(self, unit: str) -> str:
        return models.ARMS[self.unit_base_arm(unit)]["encoder"]

    def pair_info(self, j: int) -> dict:
        self.model(f"A-i{j}")
        return self._pairs[j][2]

    def model(self, unit: str):
        if unit in self._models:
            return self._models[unit]
        arm, j = self.unit_base_arm(unit), int(unit.rsplit("-i", 1)[1])
        mc = self.cfg["models"]
        mod = self.elf["model"]
        if arm in ("A", "B"):
            if j not in self._pairs:
                self._pairs[j] = models.build_pair(mod, mc.get("init_seed_base", 1000) + j,
                                                  mc.get("uv_seed_base", 2000) + 2 * j)
            A, B, info = self._pairs[j]
            self._models[f"A-i{j}"] = A.to(self.device)
            self._models[f"B-i{j}"] = B.to(self.device)
        elif arm == "C":
            sd, step, key = assets.load_xsum_checkpoint(self.paths["xsum_checkpoint"])
            m, load = models.build_trained_c(mod, sd)
            self._c_meta = dict(load=load, checkpoint_step=step, weights_key=key)
            self._models[unit] = m.to(self.device)
            for u in self.units():
                if self.unit_base_arm(u) == "C":
                    self._models[u] = self._models[unit]
        elif arm == "C_random":
            self._models[unit] = models.build_elf(mod, 512, 128, mc.get("c_random_seed_base", 3000) + j).to(self.device)
        else:
            raise ValueError(unit)
        return self._models[unit]

    def unit_meta(self, unit: str) -> dict:
        self.model(unit)
        arm = self.unit_base_arm(unit)
        d = dict(unit=unit, arm=self.unit_arm(unit), **{k: v for k, v in models.ARMS[arm].items()})
        if arm == "C":
            d.update(self._c_meta, checkpoint_repo=assets.XSUM_CKPT["repo"],
                     checkpoint_revision=assets.XSUM_CKPT["revision"])
        if self.unit_arm(unit).startswith("C_alpha"):
            d["alpha"] = self.alpha(unit)
            d["label"] = f"Trained ELF-B-XSum, test-time noise intervention alpha={self.alpha(unit)}"
        return d

    def alpha(self, unit: str) -> float:
        a = self.unit_arm(unit)
        return float(a[len("C_alpha"):]) if a.startswith("C_alpha") else 0.0

    def alpha_hook(self, unit: str, layout: Layout, noise_seed: int):
        """Test-time intervention on C: b + sqrt(1-a) eta + sqrt(a tr(C0)/768) z on the noise rows."""
        a = self.alpha(unit)
        if a == 0.0:
            return None
        m = self.model(unit)
        M = models.noise_map(m, self.sigma)
        trC0 = float((M ** 2).sum())
        _, bvec = models.prompt_map(m)
        b = torch.from_numpy(bvec).float().to(self.device)
        which = self.cfg.get("alpha_intervention", {}).get("rows", "noise")
        pos = layout.noise_positions if which == "noise" else layout.gen_positions
        rows = torch.as_tensor(layout.offset + pos, device=self.device)
        z = make_noise(noise_seed + self.alpha_seed_offset, 768).to(self.device)[torch.as_tensor(pos)]
        s_eta, s_z = math.sqrt(1 - a), math.sqrt(a * trC0 / 768)

        def hook(h):
            h = h.clone()
            h[:, rows] = b + s_eta * (h[:, rows] - b) + s_z * z
            return h
        return hook

    # ------------------------------------------------------------------ manifest
    def ranges(self, K: int) -> list[list[int]]:
        s = self.shard_candidates
        return [[a, min(K, a + s)] for a in range(0, K, s)]

    def prepare(self) -> dict:
        man_path = self.run_dir / "manifest.json"
        if man_path.exists():
            man = json.loads(man_path.read_text())
            if man["config_hash"] != self.config_hash:
                raise SystemExit(f"{self.run_dir} was prepared with config hash {man['config_hash']}, "
                                 f"now {self.config_hash}; use a new run name")
            return man
        c = self.cfg
        self.run_dir.mkdir(parents=True, exist_ok=True)
        d = c["data"]
        passages = select_passages(self.table, self.tokenizer, d["n_passages"], c["seed"],
                                   XSUM_CONVENTION["max_input_length"], d.get("min_editable", 8))
        (self.run_dir / "candidates").mkdir(exist_ok=True)
        cc = c["candidates"]
        cands = []
        for i, p in enumerate(passages):
            ids = assets.cond_ids(self.table, p["row"], XSUM_CONVENTION["max_input_length"])
            cand_seed = c["seed"] * 1000 + i
            cand = Candidates.build(ids, self.tokenizer, cc["mode"], cand_seed, cc.get("n_positions", 8),
                                    cc.get("n_replacements", 16), cc.get("positions"))
            p.update(K=len(cand), candidate_seed=cand_seed, n_positions=len(cand.positions),
                     layout=Layout(P=len(ids)).to_json())
            _json(cand.to_json(), self.run_dir / "candidates" / f"p{i}.json")
            cands.append(cand)
        self._passages, self._candidates = passages, cands
        tasks = dict(ref=[], merge=[], test=[], rival=[])
        for i, p in enumerate(passages):
            for u in self.units():
                for a, b in self.ranges(p["K"]):
                    tasks["ref"].append(dict(passage=i, unit=u, cand=[a, b]))
                    tasks["test"].append(dict(passage=i, unit=u, cand=[a, b]))
                tasks["merge"].append(dict(passage=i, unit=u))
        rv = c.get("rival", {})
        if rv.get("enabled"):
            for i in range(len(passages)):
                for u in self.units():
                    if self.unit_arm(u) in rv["arms"] and int(u.rsplit("-i", 1)[1]) in rv.get("inits", [0]):
                        for pair in rv["pairs"]:
                            for layer in rv["layers"]:
                                tasks["rival"].append(dict(passage=i, unit=u, pair=pair, layer=layer))
        for st, lst in tasks.items():
            for k, t in enumerate(lst):
                t["id"] = f"{st}-{k:05d}"
        man = dict(name=self.name, config_hash=self.config_hash, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                   config=c, passages=passages, units=self.units(), ref_seeds=self.ref_seeds,
                   test_seeds=self.test_seeds, rival_seed_base=self.rival_seed_base,
                   layers=self.layers, sigma=self.sigma, tasks=tasks,
                   versions=dict(elf_commit=self.elf["commit"], elf_expected=assets.ELF_COMMIT,
                                 xsum_checkpoint=assets.XSUM_CKPT, xsum_data=assets.XSUM_DATA, t5=assets.T5,
                                 torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version()))
        _json(man, man_path)
        shutil.copy(self.config_path, self.run_dir / "config.yaml")
        return man

    def manifest(self) -> dict:
        return json.loads((self.run_dir / "manifest.json").read_text())

    # ------------------------------------------------------------------ shard bookkeeping
    def shard_dir(self, stage: str, t: dict) -> Path:
        base = self.run_dir / stage / f"p{t['passage']}" / t["unit"]
        if stage in ("ref", "test"):
            return base / f"cand_{t['cand'][0]:08d}_{t['cand'][1]:08d}"
        if stage == "rival":
            return base / f"pair{t['pair'][0]}-{t['pair'][1]}_layer{t['layer']}"
        return base

    def is_done(self, stage: str, t: dict) -> bool:
        d = self.shard_dir(stage, t)
        mp = d / "meta.json"
        if not mp.exists():
            return False
        meta = json.loads(mp.read_text())
        if meta.get("config_hash") != self.config_hash:
            return False
        return all((d / f).exists() for f in meta.get("files", []))

    def _meta(self, t: dict, files: list[str], t0: float, **extra) -> dict:
        return dict(task=t, config_hash=self.config_hash, files=files, seconds=time.time() - t0,
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"), slurm=slurm_ids(), device=str(self.device),
                    resources=resources(self.device), **extra)

    # ------------------------------------------------------------------ stages
    def _forward(self, unit: str, layout: Layout, cond: torch.Tensor, seed: int, obs: Observer) -> torch.Tensor:
        noise = make_noise(seed, self.unit_d_e(unit)).to(self.device)
        obs.alpha_hook = self.alpha_hook(unit, layout, seed)
        with torch.no_grad():
            return obs.run(build_input(cond, noise, self.sigma))["states"]

    def run_ref(self, t: dict) -> None:
        pi, unit, (a, b) = t["passage"], t["unit"], t["cand"]
        layout, t0 = self.layout(pi), time.time()
        m = self.model(unit)
        obs = Observer(m, layout, layers=self.layers)
        ks = np.arange(a, b)
        cond_all = self.cond(pi, self.unit_encoder(unit), ks)
        acc = RefAccumulator(len(ks), len(self.layers), layout.G, m.hidden_size, len(self.ref_seeds),
                             self.nested, self.nested_layers)
        n_ex = 0
        for si, seed in enumerate(self.ref_seeds):
            for s in range(0, len(ks), self.microbatch):
                loc = np.arange(s, min(len(ks), s + self.microbatch))
                H = self._forward(unit, layout, cond_all[loc], seed, obs)
                acc.update(loc, H)
                n_ex += len(loc)
            acc.after_seed(si + 1)
        r = acc.finalize()
        with AtomicDir(self.shard_dir("ref", t)) as d:
            np.save(d / "centroids.npy", r["centroids"])
            np.save(d / "count.npy", r["count"])
            np.save(d / "second.npy", r["second"])
            np.save(d / "mumu.npy", r["mumu"])
            files = ["centroids.npy", "count.npy", "second.npy", "mumu.npy"]
            for n, v in r["nested"].items():
                np.save(d / f"nested_{n}.npy", v)
                files.append(f"nested_{n}.npy")
            dt = time.time() - t0
            _json(self._meta(t, files, t0, n_examples=n_ex, examples_per_second=n_ex / dt), d / "meta.json")

    def run_merge(self, t: dict) -> None:
        pi, unit, t0 = t["passage"], t["unit"], time.time()
        layout, K = self.layout(pi), int(self.passages[pi]["K"])
        shards = [x for x in self.manifest()["tasks"]["ref"] if x["passage"] == pi and x["unit"] == unit]
        for s in shards:
            if not self.is_done("ref", s):
                raise RuntimeError(f"reference shard {s['id']} is missing or invalid")
        d_model, D = 768, layout.G * 768
        seen = np.zeros(K, dtype=np.int64)
        with AtomicDir(self.shard_dir("merged", t)) as d:
            cen = np.lib.format.open_memmap(d / "centroids.npy", mode="w+", dtype=np.float32,
                                            shape=(K, len(self.layers), D))
            nested = {n: np.lib.format.open_memmap(d / f"nested_{n}.npy", mode="w+", dtype=np.float32,
                                                   shape=(K, len(self.nested_layers), D))
                      for n in self.nested if n < len(self.ref_seeds)}
            second = np.zeros((len(self.layers), d_model, d_model))
            mumu = np.zeros_like(second)
            for s in shards:
                sd = self.shard_dir("ref", s)
                a, b = s["cand"]
                cnt = np.load(sd / "count.npy")
                assert (cnt == len(self.ref_seeds)).all() and len(cnt) == b - a
                seen[a:b] += 1
                cen[a:b] = np.load(sd / "centroids.npy", mmap_mode="r")
                for n in nested:
                    nested[n][a:b] = np.load(sd / f"nested_{n}.npy", mmap_mode="r")
                second += np.load(sd / "second.npy")
                mumu += np.load(sd / "mumu.npy")
            assert (seen == 1).all(), "every candidate must occur in exactly one reference shard"
            cen.flush()
            for v in nested.values():
                v.flush()
            files = ["centroids.npy"] + [f"nested_{n}.npy" for n in nested]
            wcfg = self.cfg["retrieval"].get("whitening", {})
            if "whitened" in self.metrics:
                w = whitening(second, mumu, K, layout.G, len(self.ref_seeds), float(wcfg.get("min_shrinkage", 1e-6)))
                np.save(d / "W.npy", w["W"])
                _json(dict(info=w["info"], n_eff=w["n_eff"], estimator="OAS", min_shrinkage=wcfg.get("min_shrinkage", 1e-6)),
                      d / "whitening.json")
                files += ["W.npy", "whitening.json"]
            _json(self._meta(t, files, t0, K=K, n_shards=len(shards)), d / "meta.json")

    def run_test(self, t: dict) -> None:
        pi, unit, (a, b) = t["passage"], t["unit"], t["cand"]
        if not self.is_done("merged", dict(passage=pi, unit=unit)):
            raise RuntimeError("reference statistics are not frozen yet (run the merge stage)")
        layout, t0 = self.layout(pi), time.time()
        cands = self.candidates[pi]
        md = self.shard_dir("merged", dict(passage=pi, unit=unit))
        cen = np.load(md / "centroids.npy", mmap_mode="r")
        W = np.load(md / "W.npy") if (md / "W.npy").exists() else None
        groups = cands.groups(np.arange(len(cands)))
        r = self.cfg["retrieval"]
        keep = len(cands) <= int(r.get("keep_distances_max", 5000))
        sc_kw = dict(device=self.device, chunk=int(r.get("chunk", 256)), tie_rtol=float(r.get("tie_rtol", 1e-10)))
        main = Scorer(cen, groups, cands.n_groups, layout.G, 768, W, self.metrics, keep_distances=keep, **sc_kw)
        nested = {n: Scorer(np.load(md / f"nested_{n}.npy", mmap_mode="r"), groups, cands.n_groups, layout.G, 768,
                            None, ["euclidean"], **sc_kw)
                  for n in self.nested if n < len(self.ref_seeds)}
        m = self.model(unit)
        obs = Observer(m, layout, layers=self.layers)
        ks = np.arange(a, b)
        cond_all = self.cond(pi, self.unit_encoder(unit), ks)
        parts = {k: [] for k in ("closer", "ties", "d_true", "distances", "k", "seed")}
        nparts = {n: dict(closer=[], ties=[]) for n in nested}
        t_fwd = t_ret = 0.0
        for seed in self.test_seeds:
            for s in range(0, len(ks), self.microbatch):
                loc = np.arange(s, min(len(ks), s + self.microbatch))
                t1 = time.time()
                H = self._forward(unit, layout, cond_all[loc], seed, obs)
                t2 = time.time()
                res = main.score(H, ks[loc])
                for k in ("closer", "ties", "d_true"):
                    parts[k].append(res[k])
                if keep:
                    parts["distances"].append(res["distances"].astype(np.float32))
                for n, scn in nested.items():
                    rn = scn.score(H[:, self.nested_layers], ks[loc])
                    nparts[n]["closer"].append(rn["closer"])
                    nparts[n]["ties"].append(rn["ties"])
                t_ret += time.time() - t2
                t_fwd += t2 - t1
                parts["k"].append(ks[loc])
                parts["seed"].append(np.full(len(loc), seed))
        out = {k: np.concatenate(v) for k, v in parts.items() if v}
        for n, v in nparts.items():
            out[f"nested_{n}_closer"] = np.concatenate(v["closer"])
            out[f"nested_{n}_ties"] = np.concatenate(v["ties"])
        out["metrics"] = np.array(main.metrics)
        with AtomicDir(self.shard_dir("test", t)) as d:
            np.savez_compressed(d / "scores.npz", **out)
            n_ex = len(out["k"])
            _json(self._meta(t, ["scores.npz"], t0, n_examples=n_ex, forward_seconds=t_fwd, retrieval_seconds=t_ret,
                             examples_per_second=n_ex / (time.time() - t0), K=len(cands)), d / "meta.json")

    def run_rival(self, t: dict) -> None:
        from .rival import optimize
        pi, unit, (g, rep), layer = t["passage"], t["unit"], t["pair"], int(t["layer"])
        layout, t0 = self.layout(pi), time.time()
        cands = self.candidates[pi]
        kq = int(cands.offsets[g - 1] + rep)
        rv = self.cfg["rival"]
        m = self.model(unit)
        enc = self.unit_encoder(unit)
        cond = self.cond(pi, enc, np.array([0, kq]))
        e_ref = make_noise(self.test_seeds[0], self.unit_d_e(unit))
        starts = [self.rival_seed_base + i for i in range(int(rv.get("n_random_starts", 2)))]
        res = optimize(m, layout, cond[:1], cond[1:2], e_ref, layer, self.sigma, starts, int(rv["steps"]),
                       float(rv.get("lr", 0.05)), int(rv.get("log_every", 5)), models.effective_basis(m, self.sigma),
                       self.device)
        res.update(pair=dict(base=0, rival=kq, **cands.describe(kq, self.tokenizer)),
                   reference_noise_seed=self.test_seeds[0], start_seeds=starts)
        with AtomicDir(self.shard_dir("rival", t)) as d:
            _json(res, d / "rival.json")
            _json(self._meta(t, ["rival.json"], t0), d / "meta.json")

    # ------------------------------------------------------------------ driver
    def run_stage(self, stage: str, index: int | None = None) -> None:
        man = self.manifest()
        tasks = man["tasks"][stage]
        sel = tasks if index is None else [tasks[index]]
        fn = dict(ref=self.run_ref, merge=self.run_merge, test=self.run_test, rival=self.run_rival)[stage]
        disk = "merged" if stage == "merge" else stage
        for t in sel:
            if self.is_done(disk, t):
                print(f"[skip] {t['id']} done", flush=True)
                continue
            print(f"[run ] {t['id']} {json.dumps({k: v for k, v in t.items() if k != 'id'})}", flush=True)
            t0 = time.time()
            fn(t)
            print(f"[done] {t['id']} {time.time() - t0:.1f}s", flush=True)

    def run_all(self, report_fn=None) -> None:
        """Local / single-job driver: unit by unit (ref -> merge -> test), then rival, then report."""
        man = self.manifest()
        for i in range(len(self.passages)):
            for u in self.units():
                for stage in ("ref", "merge", "test"):
                    for idx, t in enumerate(man["tasks"][stage]):
                        if t["passage"] == i and t["unit"] == u:
                            self.run_stage(stage, idx)
                if report_fn:
                    report_fn(self)
        for idx in range(len(man["tasks"]["rival"])):
            self.run_stage("rival", idx)
        if report_fn:
            report_fn(self)

    def status(self) -> dict:
        man = self.manifest()
        st = {}
        for stage, tasks in man["tasks"].items():
            disk = "merged" if stage == "merge" else stage
            done = [t["id"] for t in tasks if self.is_done(disk, t)]
            st[stage] = dict(total=len(tasks), done=len(done),
                             missing=[i for i, t in enumerate(tasks) if t["id"] not in set(done)])
        return st
