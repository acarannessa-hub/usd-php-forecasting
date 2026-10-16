
import os
from pathlib import Path

import gspread
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
spreadsheet_id = os.getenv("GOOGLE_SHEET_ID")

if not credentials_path or not spreadsheet_id:
    raise ValueError(
        "Set GOOGLE_APPLICATION_CREDENTIALS and "
        "GOOGLE_SHEET_ID in your .env file."
    )

credentials_path = ROOT / credentials_path

if not credentials_path.is_file():
    raise FileNotFoundError(
        f"Credentials file not found: {credentials_path}"
    )

scopes = [
    "https://www.googleapis.com/auth/spreadsheets",
]

credentials = Credentials.from_service_account_file(
    str(credentials_path),
    scopes=scopes,
)

client = gspread.authorize(credentials)
spreadsheet = client.open_by_key(spreadsheet_id)
worksheet = spreadsheet.worksheet("Forecasts")

print("Google Sheets connection successful!")
print("Spreadsheet:", spreadsheet.title)
print("Worksheet:", worksheet.title)
print("Headers:", worksheet.row_values(1))
