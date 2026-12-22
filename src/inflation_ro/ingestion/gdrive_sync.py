"""Wrapper read-only peste CLI-ul gdrive pentru sincronizarea selectiva din Ai/Data."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List


def list_gdrive_folder(folder_id: str, max_items: int = 100) -> List[dict]:
    """Listeaza fisierele dintr-un folder Google Drive folosind gdrive readonly ls --json."""
    cmd = ["gdrive", "readonly", "ls", folder_id, "--max", str(max_items), "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    return data if isinstance(data, list) else data.get("files", [])


def download_gdrive_file(file_id: str, dest_path: Path) -> Path:
    """Descarca un fisier din Google Drive in destinatia locala."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["gdrive", "readonly", "download", file_id, "--out", str(dest_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return dest_path


def sync_gdrive_subfolders(subfolders: Dict[str, str], target_root: Path) -> Dict[str, List[Path]]:
    """Sincronizeaza fisierele CSV/XLSX din subfolderele Ai/Data selectate."""
    downloaded: Dict[str, List[Path]] = {}
    for label, folder_id in subfolders.items():
        items = list_gdrive_folder(folder_id)
        files_out: List[Path] = []
        for item in items:
            name = item.get("name", "")
            mime = item.get("mimeType", "")
            if "folder" in mime or not (name.endswith(".xlsx") or name.endswith(".csv")):
                continue
            out = download_gdrive_file(item["id"], target_root / label / name)
            files_out.append(out)
        downloaded[label] = files_out
    return downloaded
