"""Check pinned local assets; optionally download missing weights and create the processor alias."""
import argparse
import json
import os
import shutil
from pathlib import Path

from common import ROOT, atomic_json

PROCESSOR_FILES=["config.json","generation_config.json","preprocessor_config.json","processor_config.json",
                 "video_preprocessor_config.json","added_tokens.json","chat_template.json","chat_template.jinja",
                 "merges.txt","special_tokens_map.json","tokenizer.json","tokenizer_config.json","vocab.json"]


def shards(path):
    index=path/"model.safetensors.index.json"
    if index.exists():
        return [path/name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    return [path/"model.safetensors"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-missing",action="store_true",help="Download only absent assets at the exact revisions in configs/round2.json; all bulk files stay in /tmp.")
    parser.add_argument("--prepare-processor",action="store_true",help="Create the documented native processor compatibility directory if it is absent.")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/round2.json").read_text())
    store=Path(config["storage"])
    os.environ.setdefault("HF_HOME",str(store/"hf"));os.environ.setdefault("HF_HUB_CACHE",str(store/"hf/hub"))
    verified={}
    for key,model in config["models"].items():
        path=Path(model["path"])
        missing=not (path/"config.json").exists() or any(not p.exists() for p in shards(path))
        if missing and args.download_missing:
            from huggingface_hub import snapshot_download
            snapshot_download(model["id"],revision=model["revision"],local_dir=path,
                              allow_patterns=PROCESSOR_FILES+["model*.safetensors","model.safetensors.index.json"])
        required=[path/"config.json",path/"preprocessor_config.json",path/"tokenizer_config.json"]+shards(path)
        absent=[str(p) for p in required if not p.exists()]
        if absent:
            raise FileNotFoundError(f"Missing {key} assets: {absent}. Use --download-missing to prepare them.")
        verified[key]={"id":model["id"],"declared_revision":model["revision"],"path":str(path),
                       "weight_shards":len(shards(path)),"weight_bytes":sum(p.stat().st_size for p in shards(path))}
    native=config["models"]["videor1"]
    original=Path(native["path"]);compat=Path(native["processor_path"])
    expected=json.loads((original/"preprocessor_config.json").read_text())
    expected["image_processor_type"]="Qwen2VLImageProcessor"
    if not compat.exists() and (args.prepare_processor or args.download_missing):
        compat.mkdir(parents=True)
        for name in PROCESSOR_FILES:
            if (original/name).exists():shutil.copy2(original/name,compat/name)
        atomic_json(compat/"preprocessor_config.json",expected)
    if not (compat/"preprocessor_config.json").exists():
        raise FileNotFoundError("Native processor alias is absent; use --prepare-processor.")
    if json.loads((compat/"preprocessor_config.json").read_text())!=expected:
        raise RuntimeError("Existing processor alias differs from the documented class-name-only transformation.")
    for name in ["tokenizer.json","tokenizer_config.json","chat_template.json","chat_template.jinja"]:
        if (original/name).exists() and (original/name).read_bytes()!=(compat/name).read_bytes():
            raise RuntimeError(f"Native tokenizer/template changed in alias: {name}")
    atomic_json(ROOT/"results/round2/model_readiness_verified.json",{"models":verified,"processor_alias_verified":True,
                "verification":"Local required files, shard presence/sizes, and class-name-only native processor alias. Revisions are declared pins; full weight content hashes are not recomputed."})
    print(json.dumps({"ready":True,"models":list(verified),"processor_alias_verified":True}))


if __name__=="__main__":
    main()
