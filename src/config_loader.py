import yaml
import os

_CONFIG = None
_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'config.yaml')


def load_config(config_path=None):
    global _CONFIG
    if config_path is None:
        config_path = _CONFIG_PATH
    with open(config_path, 'r', encoding='utf-8') as f:
        _CONFIG = yaml.safe_load(f)
    return _CONFIG


def get_config():
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG
