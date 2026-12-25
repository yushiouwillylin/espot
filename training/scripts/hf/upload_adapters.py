#!/usr/bin/env python
"""Stage (and optionally push) the study's LoRA adapters as one Hugging Face model repo.

  python scripts/hf/upload_adapters.py --runs $GDA_PROJECT_ROOT/runs --out /scratch/$USER/hf_stage
  python scripts/hf/upload_adapters.py --runs ... --out ... --push --repo <org>/espot-goodreads-qwen2.5-3b-lora

Default is a dry run: it prints what it would upload and stages the files locally. --push needs
`huggingface-cli login` (your own token) and creates the repo as PRIVATE; make it public only after
the authors agree. Uploads adapter weights + config + provenance.json only (no data, no reviews).
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gda.hub import plan_uploads, stage  # noqa: E402

CARD = Path(__file__).with_name("MODEL_CARD.md")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="the runs/ folder")
    p.add_argument("--out", required=True, help="staging folder (created)")
    p.add_argument("--arms", default="full64", help="comma-separated arms (default full64)")
    p.add_argument("--push", action="store_true")
    p.add_argument("--repo", help="<user or org>/<name> on the Hub (with --push)")
    a = p.parse_args()
    plan = plan_uploads(Path(a.runs), tuple(a.arms.split(",")))
    if not plan:
        print("No committed adapters found.")
        return 1
    for item in plan:
        print(f"{item['dest']:32s} <- {item['src']}")
    counts = {}
    for item in plan:
        counts[item["dest"].rsplit("/", 1)[1]] = counts.get(item["dest"].rsplit("/", 1)[1], 0) + 1
    print("per checkpoint:", counts)
    out = stage(plan, Path(a.out))
    shutil.copy2(CARD, out / "README.md")
    print(f"staged {len(plan)} adapters in {out}")
    if not a.push:
        print("dry run: add --push --repo <org>/<name> to upload")
        return 0
    if not a.repo:
        print("--push needs --repo")
        return 1
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=a.repo, repo_type="model",
                      commit_message=f"Add {len(plan)} LoRA adapters")
    print(f"uploaded to https://huggingface.co/{a.repo} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
