"""Private Hugging Face storage for the dataset and training checkpoints.

Uses the token cached by `hf auth login`; the token is never printed or saved here.
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
_API = None


def api():
    global _API
    if _API is None:
        from huggingface_hub import HfApi
        _API = HfApi()
    return _API


def repo_id(name):
    return name if "/" in name else f"{api().whoami()['name']}/{name}"


def ensure_private(name, repo_type):
    rid = repo_id(name)
    api().create_repo(rid, repo_type=repo_type, private=True, exist_ok=True)
    info = api().repo_info(rid, repo_type=repo_type)
    if not info.private:
        raise RuntimeError(f"{rid} is not private; refusing to upload")
    return rid


def upload_dataset(folder, cfg, tag):
    rid = ensure_private(cfg["hf"]["dataset_repo"], "dataset")
    api().upload_folder(folder_path=folder, path_in_repo=tag, repo_id=rid, repo_type="dataset",
                        commit_message=f"dataset {tag}")
    return f"https://huggingface.co/datasets/{rid}/tree/main/{tag}"


def download_dataset(cfg, tag, local_root):
    from huggingface_hub import snapshot_download
    rid = repo_id(cfg["hf"]["dataset_repo"])
    snapshot_download(rid, repo_type="dataset", allow_patterns=[f"{tag}/*"], local_dir=local_root)
    return os.path.join(local_root, tag)


class CheckpointUploader:
    """Uploads checkpoint files in the background so training does not wait."""

    def __init__(self, cfg, run_name):
        self.rid = ensure_private(cfg["hf"]["model_repo"], "model")
        self.run = run_name
        self.futures = []

    def upload(self, path, name=None):
        self.futures = [f for f in self.futures if not f.done()]
        fut = api().upload_file(path_or_fileobj=path, path_in_repo=f"{self.run}/{name or os.path.basename(path)}",
                                repo_id=self.rid, repo_type="model", run_as_future=True,
                                commit_message=f"{self.run} {name or os.path.basename(path)}")
        self.futures.append(fut)

    def wait(self):
        errors = []
        for f in self.futures:
            try:
                f.result()
            except Exception as ex:  # keep training alive; report at the end
                errors.append(str(ex)[:200])
        self.futures = []
        return errors


def download_checkpoint(cfg, run_name, filename, local_dir):
    from huggingface_hub import hf_hub_download
    rid = repo_id(cfg["hf"]["model_repo"])
    return hf_hub_download(rid, f"{run_name}/{filename}", repo_type="model", local_dir=local_dir)


def list_remote_runs(cfg):
    rid = repo_id(cfg["hf"]["model_repo"])
    return sorted(api().list_repo_files(rid, repo_type="model"))
