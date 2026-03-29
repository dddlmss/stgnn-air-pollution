from pathlib import Path
from datetime import datetime
import requests
import pandas as pd


# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "airkorea"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# API settings
# =========================
SERVICE_KEY = "e0bb508e445626adb4fad02a9ba0cb0779d96b920fb20f0a85c5cebab16bef12"

BASE_URL = "https://apis.data.go.kr/B552584/ArpltnInforInqireSvc"
ENDPOINT = "getCtprvnRltmMesureDnsty"
URL = f"{BASE_URL}/{ENDPOINT}"


def fetch_ctprvn_realtime(sido_name: str = "서울", num_rows: int = 100, page_no: int = 1, ver: str = "1.0") -> pd.DataFrame:
    """
    Fetch real-time air pollution data by province/city (시도별 실시간 측정정보).

    Parameters
    ----------
    sido_name : str
        Example: "서울", "경기", "부산"
    num_rows : int
        Number of rows to request
    page_no : int
        Page number
    ver : str
        API version parameter

    Returns
    -------
    pd.DataFrame
        DataFrame containing returned items
    """
    params = {
        "serviceKey": SERVICE_KEY,
        "returnType": "json",
        "numOfRows": num_rows,
        "pageNo": page_no,
        "sidoName": sido_name,
        "ver": ver,
    }

    response = requests.get(URL, params=params, timeout=30)

    print(f"Status code: {response.status_code}")
    print(f"Requested URL: {response.url}")

    response.raise_for_status()

    # If JSON parsing fails, print raw text to inspect API error
    try:
        data = response.json()
    except ValueError:
        print("Response is not valid JSON:")
        print(response.text[:2000])
        raise

    # Check API-level response
    header = data.get("response", {}).get("header", {})
    result_code = header.get("resultCode")
    result_msg = header.get("resultMsg")

    print(f"API resultCode: {result_code}")
    print(f"API resultMsg : {result_msg}")

    if result_code != "00":
        print("Full response:")
        print(data)
        raise RuntimeError(f"API returned error: {result_code} - {result_msg}")

    items = data.get("response", {}).get("body", {}).get("items", [])

    if not items:
        print("No items returned.")
        return pd.DataFrame()

    df = pd.DataFrame(items)
    return df


def save_dataframe(df: pd.DataFrame, sido_name: str) -> Path:
    """
    Save DataFrame to CSV with timestamped filename.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_sido = sido_name.replace(" ", "_")
    save_path = DATA_DIR / f"{safe_sido}_airkorea_{timestamp}.csv"
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return save_path


if __name__ == "__main__":
    SIDO_NAME = "서울"

    df = fetch_ctprvn_realtime(sido_name=SIDO_NAME, num_rows=100, page_no=1, ver="1.0")

    if df.empty:
        print("Returned DataFrame is empty.")
    else:
        print("\n=== Data preview ===")
        print(df.head())

        print("\n=== Columns ===")
        print(df.columns.tolist())

        save_path = save_dataframe(df, SIDO_NAME)
        print(f"\nSaved CSV to: {save_path}")