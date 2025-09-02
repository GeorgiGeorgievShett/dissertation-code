#!/usr/bin/env python3
import argparse, re
from pathlib import Path
import pandas as pd

PAT_APOLOGY = re.compile(r"\b(sorry|apologis(e|e[d|s]?))\b", re.I)
PAT_EXPLAIN = re.compile(r"\b(explain|because|due to|cause|reason|this happens when)\b", re.I)
PAT_ACTION  = re.compile(r"\b(update|reinstall|clear cache|contact us|call|email|dm|send (?:us )?a message|follow (?:these )?steps|try again)\b", re.I)
PAT_EDU     = re.compile(r"\b(fraud|scam|phish|2fa|mfa|sca|otp|never share|stay safe|learn more|security advice)\b", re.I)
PAT_EMPATHY = re.compile(r"\b(understand|appreciate|thanks for|thank you|we know this is frustrating|we know it’s frustrating)\b", re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev_csv", required=True, help="data/clean/dev_responses.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.dev_csv)
    df["replyContent"] = df["replyContent"].fillna("").astype(str)

    df["flag_apology"] = df["replyContent"].str.contains(PAT_APOLOGY)
    df["flag_explain"] = df["replyContent"].str.contains(PAT_EXPLAIN)
    df["flag_action"]  = df["replyContent"].str.contains(PAT_ACTION)
    df["flag_education"] = df["replyContent"].str.contains(PAT_EDU)
    df["flag_empathy"] = df["replyContent"].str.contains(PAT_EMPATHY)

    df["proxy_score"] = df[["flag_apology","flag_explain","flag_action","flag_education","flag_empathy"]].sum(axis=1)

    df.to_csv(Path(args.out_dir,"dev_response_scored.csv"), index=False, encoding="utf-8")

    bank = (df.groupby("bank")
              .agg(proxy_mean=("proxy_score","mean"),
                   proxy_med=("proxy_score","median"),
                   resp_n=("proxy_score","size"),
                   lag_med=("dev_response_lag_days","median"))
              .reset_index())
    bank.to_csv(Path(args.out_dir,"bank_proxy_comm_score.csv"), index=False, encoding="utf-8")

    print("Wrote dev_response_scored.csv and bank_proxy_comm_score.csv")

if __name__ == "__main__":
    main()
   
""" 
USAGE: 
python src/step_7_a_devresp_proxy.py --dev_csv data/clean/dev_responses.csv --out_dir data/derived
"""