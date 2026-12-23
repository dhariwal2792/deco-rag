"""Publish RealConflict-1000 Dataset, Dataset Card, Leaderboard Results, and Human Audit Pack to Hugging Face Datasets."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    api = HfApi()
    repo_id = "dhariwal27/RealConflict-1000"
    url = api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    print("Dataset repo ready:", url)

    data_dir = Path("data/benchmarks/realconflict_1000")
    res_dir = Path("results/realconflict_1000")

    uploads = [
        (data_dir / "README.md", "README.md"),
        (data_dir / "realconflict_1000.jsonl", "data/realconflict_1000.jsonl"),
        (data_dir / "cal.jsonl", "data/cal.jsonl"),
        (data_dir / "dev.jsonl", "data/dev.jsonl"),
        (data_dir / "test.jsonl", "data/test.jsonl"),
        (data_dir / "dataset_stats.json", "dataset_stats.json"),
        (data_dir / "human_audit_sample_150.csv", "audit/human_audit_sample_150.csv"),
        (res_dir / "leaderboard_results.json", "leaderboard_results.json"),
    ]
    for local_path, path_in_repo in uploads:
        if not local_path.exists():
            raise FileNotFoundError(f"Missing required upload artifact: {local_path}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo} for RealConflict-1000 v1.0",
        )
        print(f"  Uploaded {local_path} -> {repo_id}/{path_in_repo}")

    print(f"LIVE: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
