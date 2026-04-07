"""
Download PDB files from RCSB (robust version)
"""
import os
import requests
import certifi
from config.constants import RCSB_PDB_DOWNLOAD_URL
from config.settings import get_config
from utils.logger import logger


class PDBDownloader:
    """Download PDB files safely"""

    def __init__(self):
        self.config = get_config()
        self.pdb_folder = self.config.folders['pdb_folder']
        os.makedirs(self.pdb_folder, exist_ok=True)

    def download_pdb(self, pdb_id):
        """Download a single PDB file with retry + safety"""
        pdb_id = pdb_id.upper()
        url = RCSB_PDB_DOWNLOAD_URL.format(pdb_id=pdb_id)
        pdb_path = os.path.join(self.pdb_folder, f"{pdb_id}.pdb")

        # ✅ Skip if already exists
        if os.path.exists(pdb_path):
            logger.info(f"{pdb_id} already exists, skipping.")
            return pdb_path

        # 🔁 Retry system
        for attempt in range(3):
            try:
                response = requests.get(url, verify=certifi.where(), timeout=20)

                if response.status_code == 200:
                    with open(pdb_path, "wb") as f:
                        f.write(response.content)
                    logger.success(f"Downloaded {pdb_id}")
                    return pdb_path

                elif response.status_code == 404:
                    logger.error(f"{pdb_id} not found on RCSB")
                    return None

            except Exception as e:
                logger.warning(f"Attempt {attempt+1} failed for {pdb_id}: {e}")

        logger.error(f"Failed to download {pdb_id} after 3 attempts")
        return None


pdb_downloader = PDBDownloader()