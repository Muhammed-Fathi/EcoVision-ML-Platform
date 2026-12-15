"""Run image prediction in a fresh Python process, with JSON over stdin."""
import json
import sys
from .inference import predict


def main():
    payload=json.load(sys.stdin)
    result=predict(payload['paths'],model_path=payload['model_path'],metadata_path=payload['metadata_path'])
    json.dump(result,sys.stdout,sort_keys=True)

if __name__=='__main__':
    main()
