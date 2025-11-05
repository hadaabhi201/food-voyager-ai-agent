import os
from dataclasses import dataclass
from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv()

@dataclass
class Settings:
    GITHUB_TOKEN: SecretStr = SecretStr(os.getenv("GITHUB_TOKEN", ""))
    MOONDREAM_API_KEY = os.getenv("MOON_DREAM_API_KEY")
    SERPAPI_KEY = os.getenv('SERPAPI_API_KEY')
    HF_TOKEN = os.getenv('HF_TOKEN')


    def __post_init__(self):
        if not self.GITHUB_TOKEN.get_secret_value():
            raise ValueError("Missing GITHUB_TOKEN. Please set it in your .env file.")
        
        if not self.MOONDREAM_API_KEY:
            raise ValueError("Missing MOON_DREAM_API_KEY. Please set it in your .env file.")
        
        if not self.SERPAPI_KEY:
            raise ValueError("Missing SERPAPI_KEY. Please set it in your .env file.")
        
        if not self.HF_TOKEN:
            raise ValueError("Missing HF_TOKEN. Please set it in your .env file.")      


settings = Settings()