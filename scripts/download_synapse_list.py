# pyright: reportMissingImports=false
from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

import synapseclient


def main() -> None:
    parser = argparse.ArgumentParser(description="Download files currently in your Synapse Download List.")
    parser.add_argument("--output-dir", default="data/raw", help="Directory where Synapse files will be downloaded.")
    parser.add_argument("--auth-token", default=None, help="Optional token override. Prefer SYNAPSE_AUTH_TOKEN.")
    parser.add_argument(
        "--ifcollision",
        default="keep.local",
        choices=["overwrite.local", "keep.local", "keep.both"],
        help="How Synapse should handle files that already exist locally.",
    )
    args = parser.parse_args()

    token = args.auth_token or os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not token:
        raise SystemExit(
            "Missing Synapse token. In PowerShell, run:\n"
            '$env:SYNAPSE_AUTH_TOKEN="your_personal_access_token"\n'
            "Then re-run this script."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    syn = synapseclient.Synapse()
    syn.login(authToken=token)

    # Synapse client versions differ slightly, so only pass supported kwargs.
    signature = inspect.signature(syn.get_download_list)
    kwargs: dict[str, str] = {}
    if "downloadLocation" in signature.parameters:
        kwargs["downloadLocation"] = str(output_dir)
    elif "download_location" in signature.parameters:
        kwargs["download_location"] = str(output_dir)
    if "ifcollision" in signature.parameters:
        kwargs["ifcollision"] = args.ifcollision

    result = syn.get_download_list(**kwargs)
    print(f"Downloaded Synapse Download List to: {output_dir.resolve()}")
    if result is not None:
        print(result)


if __name__ == "__main__":
    main()
