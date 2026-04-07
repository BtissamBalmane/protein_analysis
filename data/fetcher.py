"""
Fetch PDB IDs from RCSB database with caching (robust version)
"""

import requests
import certifi
import pickle
import os
from datetime import datetime, timedelta
from config.constants import RCSB_PDB_IDS_URL
from utils.logger import logger


class PDBFetcher:
    """Fetch PDB IDs from RCSB with caching"""

    @staticmethod
    def get_all_pdb_ids(force_refresh=False, limit=None):
        cache_file = "data/cache/pdb_ids_cache.pkl"
        cache_expiry_days = 7

        # ✅ Load from cache
        if not force_refresh and os.path.exists(cache_file):
            try:
                file_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file))
                if file_age < timedelta(days=cache_expiry_days):
                    with open(cache_file, 'rb') as f:
                        pdb_ids = pickle.load(f)
                        logger.success(f"📂 Loaded {len(pdb_ids)} PDB IDs from cache ({file_age.days} days old)")
                        return pdb_ids[:limit] if limit else pdb_ids
                else:
                    logger.info(f"🔄 Cache expired ({file_age.days} days). Refreshing...")
            except Exception as e:
                logger.warning(f"Cache corrupted: {e}. Re-fetching...")

        # 🔁 Fetch from API with retry
        for attempt in range(3):
            try:
                response = requests.get(RCSB_PDB_IDS_URL, verify=certifi.where(), timeout=30)

                if response.status_code == 200:
                    pdb_ids = response.json()

                    if not isinstance(pdb_ids, list):
                        logger.error("Invalid response format from RCSB")
                        return []

                    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

                    with open(cache_file, 'wb') as f:
                        pickle.dump(pdb_ids, f)

                    logger.success(f"✅ Downloaded {len(pdb_ids)} PDB IDs and cached")

                    return pdb_ids[:limit] if limit else pdb_ids

            except Exception as e:
                logger.warning(f"Attempt {attempt+1} failed: {e}")

        # ⚠️ Fallback to expired cache
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    pdb_ids = pickle.load(f)
                    logger.warning(f"⚠️ Using expired cache: {len(pdb_ids)} IDs")
                    return pdb_ids[:limit] if limit else pdb_ids
            except:
                pass

        logger.error("❌ Failed to fetch PDB IDs")
        return []


pdb_fetcher = PDBFetcher()