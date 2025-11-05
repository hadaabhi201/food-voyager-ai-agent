from huggingface_hub import login
from utils.config import settings


def hf_login():
    hf_token = settings.HF_TOKEN
    login(token=hf_token)