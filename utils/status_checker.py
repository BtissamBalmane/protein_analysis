"""
C:\Users\BTISSAM\Desktop\amos_lab\protein_analysis\utils\status_checker.py
Check download status and statistics
"""
import json
import os
from utils.logger import logger

def check_download_status():
    """Display current download status"""
    
    progress_file = "data/download_progress.json"
    cache_dir = "data/pdb_cache"
    
    if not os.path.exists(progress_file):
        logger.error("No download progress found. Run main.py first.")
        return
    
    with open(progress_file, 'r') as f:
        progress = json.load(f)
    
    # Calculate statistics
    total = len(progress)
    downloaded = len([p for p in progress.values() if p.get("status") == "downloaded"])
    failed = len([p for p in progress.values() if p.get("status") == "failed"])
    
    # Cache files
    cache_files = len([f for f in os.listdir(cache_dir) if f.endswith('_data.pkl')]) if os.path.exists(cache_dir) else 0
    
    # Show summary
    logger.blue("📊 DOWNLOAD STATUS")
    logger.blue(f"   Total processed: {total}")
    logger.blue(f"   Successfully downloaded: {downloaded}")
    logger.blue(f"   Failed: {failed}")
    logger.blue(f"   Success rate: {downloaded/total*100:.1f}%" if total > 0 else "Success rate: N/A")
    logger.blue(f"   Cached files: {cache_files}")
    
    # Show recent failures (last 5)
    failures = [(pid, info.get("reason", "Unknown")) 
                for pid, info in progress.items() 
                if info.get("status") == "failed"]
    
    if failures:
        logger.yellow(f"\n⚠️ Recent failures (last 5):")
        for pid, reason in failures[-5:]:
            logger.yellow(f"   {pid}: {reason}")
    
    # List downloaded IDs
    downloaded_ids = [pid for pid, info in progress.items() 
                     if info.get("status") == "downloaded"]
    
    if downloaded_ids:
        logger.green(f"\n✅ Downloaded IDs (last 10):")
        for pid in downloaded_ids[-10:]:
            logger.green(f"   {pid}")

if __name__ == "__main__":
    check_download_status()