"""Upload ScopeConflict-Bench-200 (Dataset Card + queries + corpus) to Hugging Face Datasets."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    api = HfApi()
    repo_id = "dhariwal27/ScopeConflict-Bench-200"
    url = api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    print("Dataset repo ready:", url)

    uploads = [
        (Path("data/benchmarks/DATASET_CARD.md"), "README.md"),
        (Path("data/benchmarks/scope_conflict_200.json"), "scope_conflict_200.json"),
        (Path("data/corpus/enterprise_docs_200.json"), "enterprise_docs_200.json"),
    ]
    for local_path, path_in_repo in uploads:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo} for ScopeConflict-Bench-200 v1.0",
        )
        print(f"  Uploaded {local_path} -> {repo_id}/{path_in_repo}")

    print(f"LIVE: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
