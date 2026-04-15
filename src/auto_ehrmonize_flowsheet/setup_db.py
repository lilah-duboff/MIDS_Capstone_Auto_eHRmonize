"""Download vector database assets from HuggingFace into the user's data dir."""

from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download, list_repo_files

from auto_ehrmonize_flowsheet.config import VECTOR_DATABASE_DIR


def setup(token: str, repo_id: str, force: bool = False):
    base = Path(VECTOR_DATABASE_DIR).parent
    base.mkdir(parents=True, exist_ok=True)

    targets = {
        "ehrmonize_flowsheet_chroma_db/chroma.sqlite3": base
        / "ehrmonize_flowsheet_chroma_db"
        / "chroma.sqlite3",
        "value_embeddings.h5": base / "value_embeddings.h5",
    }

    print("Checking repo files...")
    available = list(
        list_repo_files(
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
        )
    )
    print(f"Found in repo: {available}")

    for filename, target_path in targets.items():
        if target_path.exists() and not force:
            print(f"  Already exists: {target_path}")
            continue

        if filename not in available:
            print(f"  WARNING: '{filename}' not found in repo — skipping")
            continue

        print(f"  Downloading {filename} ...")

        tmp_dir = base / "_tmp_download"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(tmp_dir),
            token=token,
        )

        downloaded = tmp_dir / filename
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(downloaded), str(target_path))
        print(f"  Saved → {target_path}")

    if (base / "_tmp_download").exists():
        shutil.rmtree(base / "_tmp_download")

    print(f"\nSetup complete. Data directory: {base}")
