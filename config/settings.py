"""
Configuration settings loader
"""
import json
import os
from pathlib import Path


class Config:
    """Load and manage configuration from config.json"""
    
    def __init__(self, config_path="config.json"):
        self.config_path = config_path
        self._config = self._load_config()
        self._create_folders()
    
    def _load_config(self):
        """Load configuration from JSON file"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            return json.load(f)
    
    def _create_folders(self):
        """Create necessary folders"""
        for folder in self._config['folders'].values():
            os.makedirs(folder, exist_ok=True)
    
    @property
    def folders(self):
        return self._config['folders']
    
    @property
    def parameters(self):
        return self._config['parameters']
    
    @property
    def model(self):
        return self._config['model']
    
    @property
    def data(self):
        return self._config['data']
    
    @property
    def threading(self):
        return self._config['threading']
    
    @property
    def references(self):
        return self._config['references']
    
    def get(self, key, default=None):
        """Get configuration value by key"""
        return self._config.get(key, default)


# Global config instance
config = None


def init_config(config_path="config.json"):
    """Initialize global configuration"""
    global config
    config = Config(config_path)
    return config


def get_config():
    """Get global configuration instance"""
    global config
    if config is None:
        config = init_config()
    return config