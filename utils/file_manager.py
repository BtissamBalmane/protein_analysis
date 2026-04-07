"""
File management utilities
"""
import os
import shutil
from utils.logger import logger


class FileManager:
    """Manage file operations"""
    
    @staticmethod
    def cleanup_folders(folders):
        """Remove temporary folders"""
        logger.warning("🧹 Cleaning temporary files...")
        for folder in folders:
            if os.path.exists(folder):
                shutil.rmtree(folder, ignore_errors=True)
        logger.success("✨ Cleanup complete. Only CSV + PNG graphs + GNN model remain.")
    
    @staticmethod
    def ensure_folder_exists(folder):
        """Create folder if it doesn't exist"""
        os.makedirs(folder, exist_ok=True)
    
    @staticmethod
    def get_files_in_folder(folder, extension=None):
        """Get list of files in folder with optional extension filter"""
        if not os.path.exists(folder):
            return []
        
        files = os.listdir(folder)
        if extension:
            files = [f for f in files if f.endswith(extension)]
        return files
    
    @staticmethod
    def file_exists(filepath):
        """Check if file exists"""
        return os.path.exists(filepath)


file_manager = FileManager()