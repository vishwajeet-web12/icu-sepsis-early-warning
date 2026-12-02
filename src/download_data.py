import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor

s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED, max_pool_connections=32))
bucket = "physionet-open"
prefix = "challenge-2019/"
keys = []

pg = s3.get_paginator("list_objects_v2")
for page in pg.paginate(Bucket=bucket, Prefix=prefix):
    for o in page.get("Contents", []):
        if o["Key"].endswith(".psv"):
            keys.append(o["Key"])

print("files found:", len(keys))

def get(k):
    path = os.path.join("data", "raw", k)
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s3.download_file(bucket, k, path)

with ThreadPoolExecutor(16) as ex:
    list(ex.map(get, keys))

print("done")