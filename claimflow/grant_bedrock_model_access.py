"""Programmatically request/grant Bedrock *Model access* for this account.

Context: ``check_aws_access.py`` reported ``authorizationStatus=NOT_AUTHORIZED``
for the Anthropic models even though ``entitlement``/``region`` are AVAILABLE.
That specific combination means the account has never completed the
"Model access" step for those models (a one-time, per-account action that is
separate from IAM). The Bedrock console's "Manage model access" button is a
thin wrapper around three control-plane APIs:

  1. ``ListFoundationModelAgreementOffers``  - fetch the EULA offer token for
     a model that requires one (most 3rd-party models, e.g. Anthropic).
  2. ``CreateFoundationModelAgreement``      - accept that EULA, which is what
     actually flips ``authorizationStatus`` to AUTHORIZED.
  3. ``PutUseCaseForModelAccess``            - a one-time, account-wide
     "intended use case" acknowledgement some 3rd-party model providers
     require before ANY of their models can be authorized.

This script drives the same three calls so you don't have to click through
the console. It requires the caller's IAM identity to have at least:
    bedrock:ListFoundationModelAgreementOffers
    bedrock:CreateFoundationModelAgreement
    bedrock:PutUseCaseForModelAccess
    bedrock:GetFoundationModelAvailability (for verification)
If those are denied too (including by an SCP), this script will say so
clearly -- at that point only the Bedrock console, run by an account/Org
admin, or an SCP change, can unblock it.

Run: python -m claimflow.grant_bedrock_model_access
"""
import base64
import json

import boto3
from botocore.exceptions import ClientError, BotoCoreError

from claimflow import config

MODEL_IDS = [
    config.MODEL_ID,
    "anthropic.claude-haiku-4-5-20251001-v1:0",
]
MODEL_IDS = list(dict.fromkeys(MODEL_IDS))  # de-dupe, preserve order


def err_text(exc):
    if isinstance(exc, ClientError):
        e = exc.response.get("Error", {})
        return f"{e.get('Code')}: {e.get('Message')}"
    return f"{type(exc).__name__}: {exc}"


def build_client():
    # Credentials come from the environment (AWS_ACCESS_KEY_ID / SECRET / SESSION_TOKEN
    # or AWS_PROFILE) -- see config.py. Nothing is hardcoded here.
    return boto3.client("bedrock", region_name=config.AWS_REGION)


CREDENTIAL_ERROR_CODES = {
    "UnrecognizedClientException", "InvalidClientTokenId", "ExpiredToken",
    "ExpiredTokenException", "SignatureDoesNotMatch", "AuthFailure",
}


def check_credentials():
    """Fail fast with an unambiguous message if the credentials themselves are
    bad/expired, instead of letting every downstream call report a confusing
    'UnrecognizedClientException' that looks like a permissions problem."""
    try:
        ident = boto3.client("sts", region_name=config.AWS_REGION).get_caller_identity()
        print(f"[OK] Credentials are valid. Account={ident['Account']} Arn={ident['Arn']}\n")
        return True
    except (ClientError, BotoCoreError) as exc:
        code = exc.response.get("Error", {}).get("Code") if isinstance(exc, ClientError) else type(exc).__name__
        print(f"[FAIL] STS get_caller_identity - {err_text(exc)}")
        if code in CREDENTIAL_ERROR_CODES:
            print(
                "\nThis is NOT a permissions/SCP problem -- the AWS credentials themselves "
                "are invalid or expired. Most likely causes:\n"
                "  1. AWS_SESSION_TOKEN has expired (temporary credentials typically last "
                "1-12 hours). Get a fresh AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / "
                "AWS_SESSION_TOKEN triplet and set all three again -- you cannot reuse an "
                "old session token with a new key, or vice versa; they must all come from "
                "the same credential issuance.\n"
                "  2. Only some of the three env vars were updated (e.g. a new access key "
                "paired with an old/stale session token).\n"
                "  3. Local clock is skewed from real time, which SigV4 signing is "
                "sensitive to.\n\n"
                "Fix in PowerShell, then re-run this script:\n"
                "  $env:AWS_ACCESS_KEY_ID = \"...\"\n"
                "  $env:AWS_SECRET_ACCESS_KEY = \"...\"\n"
                "  $env:AWS_SESSION_TOKEN = \"...\"\n"
            )
        return False


def submit_use_case(bedrock):
    """One-time, account-wide acknowledgement some providers (e.g. Anthropic)
    require before any of their models can be authorized. Safe to call even if
    it was already submitted; AWS treats repeat submissions as a no-op/update."""
    form = {
        "companyName": "ClaimFlow",
        "industryOption": "Other",
        "intendedUsers": "Internal engineering team evaluating ClaimFlow, an AI "
                         "insurance first-notice-of-loss assistant (capstone project).",
        "intendedUseCases": ["Other"],
    }
    body = base64.b64encode(json.dumps(form).encode("utf-8"))
    try:
        bedrock.put_use_case_for_model_access(formData=body)
        print("[OK] Submitted account-wide model-access use case acknowledgement.")
        return True
    except (ClientError, BotoCoreError) as exc:
        print(f"[WARN] put_use_case_for_model_access failed - {err_text(exc)}")
        print("       (Non-fatal: some accounts/regions don't require this step. Continuing.)")
        return False


def grant_model(bedrock, model_id):
    print(f"\n--- {model_id} ---")
    try:
        offers = bedrock.list_foundation_model_agreement_offers(
            modelId=model_id, offerType="ALL")["offers"]
    except (ClientError, BotoCoreError) as exc:
        print(f"[FAIL] list_foundation_model_agreement_offers - {err_text(exc)}")
        print("       If this says AccessDenied with an SCP reference, an Organizations")
        print("       admin must unblock bedrock:ListFoundationModelAgreementOffers first.")
        return False

    if not offers:
        print("[INFO] No EULA offer returned for this model. It may not require an "
              "agreement, or it may already be authorized -- re-run check_aws_access.py "
              "to confirm, or request access manually in Bedrock console > Model access.")
        return False

    offer_token = offers[0]["offerToken"]
    try:
        bedrock.create_foundation_model_agreement(offerToken=offer_token, modelId=model_id)
        print(f"[OK] Accepted agreement / requested access for {model_id}.")
        return True
    except (ClientError, BotoCoreError) as exc:
        print(f"[FAIL] create_foundation_model_agreement - {err_text(exc)}")
        print("       If this says AccessDenied with an SCP reference, an Organizations")
        print("       admin must unblock bedrock:CreateFoundationModelAgreement, or grant")
        print("       model access for you directly from the Bedrock console.")
        return False


def verify(bedrock, model_id):
    try:
        info = bedrock.get_foundation_model_availability(modelId=model_id)
        status = info.get("authorizationStatus")
        print(f"[CHECK] {model_id}: authorizationStatus={status} "
              f"entitlement={info.get('entitlementAvailability')} "
              f"region={info.get('regionAvailability')}")
        return status == "AUTHORIZED"
    except (ClientError, BotoCoreError) as exc:
        print(f"[CHECK] {model_id}: could not verify - {err_text(exc)}")
        return False


def main():
    print(f"Region: {config.AWS_REGION}")
    print(f"Target models: {MODEL_IDS}\n")

    if not check_credentials():
        print("Aborting: fix the credentials above, then re-run this script.")
        return

    bedrock = build_client()
    submit_use_case(bedrock)

    granted_any = False
    for model_id in MODEL_IDS:
        granted_any = grant_model(bedrock, model_id) or granted_any

    print("\n--- Verification ---")
    all_ok = True
    for model_id in MODEL_IDS:
        all_ok = verify(bedrock, model_id) and all_ok

    print()
    if all_ok:
        print("All target models are AUTHORIZED. Re-run check_aws_access.py -- "
              "Bedrock runtime converse should now pass.")
    elif granted_any:
        print("Requests were submitted, but authorization can take a few minutes to "
              "propagate (and some accounts require manual admin approval even after "
              "the agreement is accepted). Wait a bit and re-run this script, then "
              "check_aws_access.py.")
    else:
        print("No agreement could be created programmatically. This usually means the "
              "calling identity lacks bedrock:CreateFoundationModelAgreement (often due "
              "to an SCP, matching the pattern seen with S3 earlier in this project). "
              "Ask your AWS Organizations admin to either loosen that SCP, or to grant "
              "Model access for these models directly from the Bedrock console under "
              "your account.")


if __name__ == "__main__":
    main()

