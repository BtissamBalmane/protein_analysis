import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

# Safe loading for PyTorch 2.6+
try:
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data
    add_safe_globals([Data])
except ImportError:
    pass
from graph.builder import graph_builder
from graph.labeler import graph_labeler
from config.settings import get_config
from data.processor import data_processor
from utils.logger import logger
import random

def process_single_pdb(pdb_id, results, result_lock, stop_flag, total, use_cache=True):
    """Process a single PDB entry with FULL DEBUG + SAFE FALLBACKS"""

    if stop_flag[0]:
        return

    logger.info(f"🔍 Processing {pdb_id}...")

    try:
        # ------------------ STEP 1: DATA ------------------
        data = data_processor.get_pdb_data(pdb_id, use_cache=use_cache)
        if not data:
            logger.warning(f"❌ DATA FAILED: {pdb_id}")
            return
        else:
            logger.success(f"✅ DATA OK: {pdb_id}")

        # 🔥 DATA BALANCING (VERY IMPORTANT)
        active_sites = data.get("Active_Sites")

        has_active = (
                active_sites is not None and
                isinstance(active_sites, str) and
                active_sites.strip() != "" and
                active_sites.lower() != "none"
        )

        if not has_active:
            if random.random() > 0.2:  # keep only 20% negatives
                logger.info(f"⏭️ Skipping non-active protein: {pdb_id}")
                return
        logger.info(
            f"{'🟢 Active site FOUND' if has_active else '🔴 No active site'}: {pdb_id}"
        )

        # ------------------ STEP 2: GRAPH ------------------
        graph = graph_builder.build_graph_from_pdb(pdb_id)
        if not graph:
            logger.warning(f"❌ GRAPH FAILED: {pdb_id}")
            return
        else:
            logger.success(f"✅ GRAPH OK: {pdb_id}")

        # ------------------ STEP 3: LABEL ------------------
        labeled_graph = graph_labeler.label_graph(
            graph,
            pdb_id,
            data.get("Active_Sites", [])
        )
        if not labeled_graph:
            logger.warning(f"❌ LABEL FAILED: {pdb_id}")
            return
        else:
            logger.success(f"✅ LABEL OK: {pdb_id}")

        # ------------------ STEP 4: SAVE ------------------
        with result_lock:
            if len(results) < total:
                results.append(data)

                success_message = f"\n🎯 ✅ ACCEPTED: {pdb_id}\n"
                for key in get_config().data["required_fields"]:
                    success_message += f"{key}: {data.get(key, 'N/A')}\n"
                success_message += f"{'-' * 60}"

                logger.raw(success_message)

                stats = data_processor.get_download_stats()
                logger.info(
                    f"📊 Progress: {len(results)}/{total} | "
                    f"Downloaded: {stats.get('successfully_downloaded', 0)} | "
                    f"Failed: {stats.get('failed', 0)}"
                )

                if len(results) >= total:
                    stop_flag[0] = True

    except Exception as e:
        logger.error(f"🔥 CRASH in {pdb_id}: {e}")