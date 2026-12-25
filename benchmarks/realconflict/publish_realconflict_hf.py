"""Publish RealConflict-1000 v1.1 Dataset, Dataset Card, Leaderboard Results, and Human Audit Pack to Hugging Face Datasets."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    api = HfApi()
    repo_id = "dhariwal27/RealConflict-1000"
    url = api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    print("Dataset repo ready:", url)

    v11_dir = Path("data/benchmarks/realconflict_1000_v11")
    res_v11 = Path("results/realconflict_1000_v11")

    uploads = [
        (Path("data/benchmarks/realconflict_1000/README.md"), "README.md"),
        (v11_dir / "realconflict_1000_v11.jsonl", "data_v11/realconflict_1000_v11.jsonl"),
        (v11_dir / "cal.jsonl", "data_v11/cal.jsonl"),
        (v11_dir / "dev.jsonl", "data_v11/dev.jsonl"),
        (v11_dir / "test.jsonl", "data_v11/test.jsonl"),
        (v11_dir / "dataset_stats.json", "data_v11/dataset_stats.json"),
        (v11_dir / "human_audit_sample_150.csv", "audit_v11/human_audit_sample_150.csv"),
        (res_v11 / "leaderboard_v11_results.json", "leaderboard_v11_results.json"),
    ]
    for local_path, path_in_repo in uploads:
        if not local_path.exists():
            raise FileNotFoundError(f"Missing required upload artifact: {local_path}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Publish RealConflict-1000 v1.1 ({path_in_repo})",
        )
        print(f"  Uploaded {local_path} -> {repo_id}/{path_in_repo}")

    print(f"LIVE: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
