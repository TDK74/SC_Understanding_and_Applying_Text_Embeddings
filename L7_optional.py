import vertexai

from google.auth.transport.requests import Request
from google.oauth2.service_account import Credentials


# %%
key_path = 'your_service_account_key_file.json'

# %%
web_addr = ['https://www.googleapis.com/auth/cloud-platform']

credentials = Credentials.from_service_account_file(key_path, scopes= web_addr)

if credentials.expired:
    credentials.refresh(Request())

# %%
PROJECT_ID = 'your_project_ID'
REGION = 'europe-central2'

# %%
vertexai.init(project= PROJECT_ID, location= REGION, credentials= credentials)
