# -*- coding: utf-8 -*-
"""
THREAD-SAFE + NON-BLOCKING VERSION
FIXES FREEZE + DEBUG ENABLED
"""

import requests
import time
import pickle
import os
import json
from datetime import datetime
from config.constants import RCSB_ENTRY_URL, RCSB_ENTITY_URL, UNIPROT_API_URL
from config.settings import get_config
from utils.logger import logger
from Bio.PDB import PDBParser
from data.downloader import pdb_downloader

import threading

PDB_PARSE_LOCK = threading.Lock()
CACHE_LOCK = threading.Lock()
PROGRESS_LOCK = threading.Lock()


# ✅ STRONG SAFE REQUEST (NO FREEZE)
def safe_request(url):
    for attempt in range(3):
        try:
            print(f"🌐 Requesting: {url[:60]}...")
            response = requests.get(url, timeout=8)

            if response.status_code != 200:
                print(f"⚠️ Bad status: {response.status_code}")
                return None

            return response.json()

        except requests.exceptions.Timeout:
            print("⏳ Timeout... retrying")
        except Exception as e:
            print(f"❌ Request error: {e}")

        time.sleep(1)

    print("❌ FAILED after retries")
    return None


class DataProcessor:
    def __init__(self):
        self.config = get_config()
        self.required_fields = self.config.data['required_fields']
        self.cache_dir = "data/pdb_cache"
        self.progress_file = "data/download_progress.json"
        os.makedirs(self.cache_dir, exist_ok=True)

    def _save_progress(self, pdb_id, status, data=None):
        with PROGRESS_LOCK:
            progress = self._load_progress()
            progress[pdb_id] = {
                "status": status,
                "timestamp": datetime.now().isoformat(),
                "data": data if data else {}
            }
            with open(self.progress_file, 'w') as f:
                json.dump(progress, f, indent=2)

    def _load_progress(self):
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {}

    def get_cached_data(self, pdb_id):
        cache_file = os.path.join(self.cache_dir, f"{pdb_id}_data.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
            except:
                pass
        return None

    def save_to_cache(self, pdb_id, data):
        with CACHE_LOCK:
            try:
                with open(os.path.join(self.cache_dir, f"{pdb_id}_data.pkl"), 'wb') as f:
                    pickle.dump(data, f)
                self._save_progress(pdb_id, "downloaded", data)
                return True
            except Exception as e:
                logger.error(f"Cache fail {pdb_id}: {e}")
                return False

    def get_uniprot_json(self, uniprot_id):
        cache_file = os.path.join(self.cache_dir, f"uniprot_{uniprot_id}.json")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    return json.load(f)
            except:
                pass

        url = UNIPROT_API_URL.format(uniprot_id=uniprot_id)
        data = safe_request(url)

        if data:
            with open(cache_file, 'w') as f:
                json.dump(data, f)
            return data

        return None

    def extract_active_site_positions(self, json_data):
        positions = []
        for feature in json_data.get("features", []):
            if feature.get("type") == "Active site":
                pos = feature.get("location", {}).get("start", {}).get("value")
                if pos:
                    try:
                        positions.append(int(pos))
                    except:
                        pass
        return sorted(set(positions))

    def map_active_sites_to_chains(self, pdb_id, active_site_positions):
        if not active_site_positions:
            return None

        try:
            pdb_path = pdb_downloader.download_pdb(pdb_id)
            if not pdb_path or not os.path.exists(pdb_path):
                return ", ".join(map(str, active_site_positions))

            with PDB_PARSE_LOCK:
                parser = PDBParser(QUIET=True)
                structure = parser.get_structure(pdb_id, pdb_path)

            result = []
            for model in structure:
                for chain in model:
                    cid = chain.id
                    for res in chain:
                        if res.get_id()[0] != " ":
                            continue
                        if int(res.get_id()[1]) in active_site_positions:
                            result.append(f"{cid}:{res.get_id()[1]}")

            return ", ".join(set(result)) if result else ", ".join(map(str, active_site_positions))

        except Exception as e:
            print(f"⚠️ PDB parse error {pdb_id}: {e}")
            return ", ".join(map(str, active_site_positions))

    def get_pdb_data(self, pdb_id, use_cache=True):
        print(f"\n🧬 START {pdb_id}")

        if use_cache:
            cached = self.get_cached_data(pdb_id)
            if cached:
                print(f"⚡ Using cache {pdb_id}")
                self._save_progress(pdb_id, "downloaded", cached)
                return cached

        entry_data = safe_request(RCSB_ENTRY_URL.format(pdb_id=pdb_id))
        entity_data = safe_request(RCSB_ENTITY_URL.format(pdb_id=pdb_id))

        if not entry_data or not entity_data:
            print(f"❌ {pdb_id} API failed")
            self._save_progress(pdb_id, "failed")
            return None

        try:
            result = {f: "" for f in self.required_fields}
            result["PDB_ID"] = pdb_id

            seq = entity_data.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "")
            result["Sequence"] = seq.replace("\n", "")

            # ✅ RELAXED TEMPERATURE (ACCEPT ALL)
            temp = entry_data.get("diffrn", [{}])[0].get("ambient_temp")

            if isinstance(temp, (int, float)):
                result["Temperature_K"] = round(temp, 2)
            else:
                result["Temperature_K"] = None  # allow missing

            refs = entity_data.get("rcsb_polymer_entity_container_identifiers", {}).get(
                "reference_sequence_identifiers", []
            )

            for r in refs:
                if r.get("database_name") == "UniProt":
                    result["UniProt_ID"] = r.get("database_accession")
                    break

            if result["UniProt_ID"]:
                up = self.get_uniprot_json(result["UniProt_ID"])
                if not up:
                    print(f"⚠️ UniProt failed for {pdb_id}")
                if up:
                    try:
                        ec = up["proteinDescription"]["recommendedName"]["ecNumbers"][0]["value"]
                        result["EC_Number"] = ec
                    except:
                        pass

                    asp = self.extract_active_site_positions(up)
                    result["Active_Sites"] = self.map_active_sites_to_chains(pdb_id, asp)

            # ✅ ACCEPT EVERYTHING (DEBUG MODE)
            print(f"✅ ACCEPTED {pdb_id}")

            self.save_to_cache(pdb_id, result)
            return result


        except Exception as e:
            print(f"💥 ERROR {pdb_id}: {e}")
            self._save_progress(pdb_id, "failed")
            return None

    def get_download_stats(self):
        """Return simple stats from progress file"""
        progress = self._load_progress()

        stats = {
            "successfully_downloaded": 0,
            "failed": 0,
            "total_attempted": len(progress),
            "cached_files": len(os.listdir(self.cache_dir)) if os.path.exists(self.cache_dir) else 0
        }

        for p in progress.values():
            if p.get("status") == "downloaded":
                stats["successfully_downloaded"] += 1
            elif p.get("status") == "failed":
                stats["failed"] += 1

        return stats

data_processor = DataProcessor()