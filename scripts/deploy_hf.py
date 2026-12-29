#!/usr/bin/env python3
"""Create/update a Hugging Face Docker Space from this folder.

    python scripts/deploy_hf.py USER/space-name            # dry run: shows what would be uploaded, touches nothing
    python scripts/deploy_hf.py USER/space-name --yes      # create (private) and upload

Needs `pip install huggingface_hub` and HF_TOKEN (a write token) in the environment.
By default the Space is created PRIVATE; pass --public to make it public.
The public image runs in demo mode (mock model, per-visitor data). To enable the live model for people
who know a code, add --set-live-secrets: it copies ANTHROPIC_API_KEY and TUTOR_ACCESS_CODE from your
environment into the Space's secrets. Leave it out and the Space never calls the API.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORE = [".venv/*", ".git/*", "**/__pycache__/*", ".pytest_cache/*", "*.db", "*.db-*", ".env", "demo-data/*",
          "scripts/screenshots.py", "tests/*", "requirements-dev.txt", ".DS_Store"]


def files(root: Path):
    import fnmatch
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and not any(fnmatch.fnmatch(rel, pat) for pat in IGNORE):
            yield rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space_id", help="USER/name of the Space")
    ap.add_argument("--yes", action="store_true", help="actually create the Space and upload (default: dry run)")
    ap.add_argument("--public", action="store_true", help="make the Space public (default private)")
    ap.add_argument("--set-live-secrets", action="store_true",
                    help="copy ANTHROPIC_API_KEY and TUTOR_ACCESS_CODE from the environment into Space secrets")
    a = ap.parse_args()

    listing = list(files(ROOT))
    print(f"Space: {a.space_id}  visibility: {'public' if a.public else 'private'}  files: {len(listing)}")
    for f in listing:
        print("  ", f)
    if a.set_live_secrets:
        missing = [k for k in ("ANTHROPIC_API_KEY", "TUTOR_ACCESS_CODE") if not os.getenv(k)]
        if missing:
            print(f"--set-live-secrets needs {', '.join(missing)} in the environment", file=sys.stderr)
            return 2
        print("secrets to set: ANTHROPIC_API_KEY, TUTOR_ACCESS_CODE (values not printed)")
    if not a.yes:
        print("\nDry run. Nothing was created or uploaded. Re-run with --yes to deploy.")
        return 0

    token = os.getenv("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN to a Hugging Face write token.", file=sys.stderr)
        return 2
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(a.space_id, repo_type="space", space_sdk="docker", private=not a.public, exist_ok=True)
    if a.set_live_secrets:
        for k in ("ANTHROPIC_API_KEY", "TUTOR_ACCESS_CODE"):
            api.add_space_secret(a.space_id, k, os.environ[k])
    api.upload_folder(folder_path=str(ROOT), repo_id=a.space_id, repo_type="space", ignore_patterns=IGNORE,
                      commit_message="Deploy German tutor")
    print(f"Uploaded. Build logs and the app: https://huggingface.co/spaces/{a.space_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
