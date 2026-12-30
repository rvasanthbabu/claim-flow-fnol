"""Check access to the AWS services used by ClaimFlow (STS, S3, Bedrock, Guardrails, SES).

Credentials are loaded by boto3 from environment variables / the default
credential chain. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and (if using
temporary credentials) AWS_SESSION_TOKEN before running, or set AWS_PROFILE.
Run: python -m claimflow.check_aws_access
"""
import json

import boto3
from botocore.exceptions import ClientError, NoCredentialsError, BotoCoreError

from claimflow import config

AWS_REGION: str = config.AWS_REGION


S3_BUCKET = config.S3_BUCKET
MODEL_ID = config.MODEL_ID
GUARDRAIL_ID = config.GUARDRAIL_ID
GUARDRAIL_VERSION = config.GUARDRAIL_VERSION
USE_SES = config.USE_SES
SES_SENDER = config.SES_SENDER

results = []


def record(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    results.append((name, ok))
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))


def err_text(exc):
    if isinstance(exc, ClientError):
        e = exc.response.get("Error", {})
        return f"{e.get('Code')}: {e.get('Message')}"
    return f"{type(exc).__name__}: {exc}"


def build_session():
    # No credentials are passed explicitly: boto3 reads AWS_ACCESS_KEY_ID,
    # AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN (or AWS_PROFILE) from the
    # environment automatically.
    return boto3.Session(region_name=AWS_REGION)


def check(name, fn):
    try:
        detail = fn()
        record(name, True, detail or "")
    except (ClientError, NoCredentialsError, BotoCoreError) as exc:
        record(name, False, err_text(exc))
    except Exception as exc:  # noqa: BLE001
        record(name, False, err_text(exc))


def main():
    session = build_session()
    print(f"Region: {AWS_REGION}\n")

    # 1. Identity (validates the credentials themselves)
    def sts():
        ident = session.client("sts").get_caller_identity()
        return f"Account={ident['Account']} Arn={ident['Arn']}"
    check("STS get_caller_identity", sts)

    # 2. S3
    if S3_BUCKET:
        check(f"S3 head_bucket ({S3_BUCKET})",
              lambda: session.client("s3").head_bucket(Bucket=S3_BUCKET) and "bucket reachable")

        def s3_write_read():
            s3 = session.client("s3")
            key = "_access_check/test.txt"
            s3.put_object(Bucket=S3_BUCKET, Key=key, Body=b"ok")
            s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read()
            s3.delete_object(Bucket=S3_BUCKET, Key=key)
            return "put/get/delete OK"
        check("S3 put/get/delete object", s3_write_read)
    else:
        print("[SKIP] S3 - CLAIMFLOW_S3_BUCKET not set in config")

    # 3. Bedrock control plane (model listing)
    check("Bedrock list_foundation_models",
          lambda: f"{len(session.client('bedrock').list_foundation_models()['modelSummaries'])} models visible")

    # 4. Bedrock runtime (model invocation)
    FALLBACK_MODEL_IDS = [
        MODEL_ID,
        "anthropic.claude-haiku-4-5-20251001-v1:0",  # current ACTIVE model, Dec 2026
        "amazon.titan-text-lite-v1",
    ]
    # de-dupe while preserving order
    FALLBACK_MODEL_IDS = list(dict.fromkeys(FALLBACK_MODEL_IDS))

    def model_availability(bedrock, model_id):
        """Ask Bedrock directly whether this account is entitled to invoke a model.
        This distinguishes "access not granted" from "blocked by policy/SCP"."""
        try:
            info = bedrock.get_foundation_model_availability(modelId=model_id)
            return (info.get("authorizationStatus"), info.get("entitlementAvailability"),
                    info.get("regionAvailability"))
        except (ClientError, BotoCoreError) as exc:
            return (f"<unknown: {err_text(exc)}>", None, None)

    def converse():
        bedrock = session.client("bedrock")
        bedrock_rt = session.client("bedrock-runtime")
        errors = []
        for model_id in FALLBACK_MODEL_IDS:
            auth_status, entitlement, region_avail = model_availability(bedrock, model_id)
            try:
                resp = bedrock_rt.converse(
                    modelId=model_id,
                    messages=[{"role": "user", "content": [{"text": "Reply with OK."}]}],
                    inferenceConfig={"maxTokens": 5},
                )
                note = "" if model_id == MODEL_ID else " (NOTE: configured MODEL_ID failed, this fallback worked -- update config.py/BEDROCK_MODEL_ID)"
                return f"model={model_id} stop={resp.get('stopReason')}{note}"
            except (ClientError, BotoCoreError) as exc:
                errors.append(f"{model_id} [auth={auth_status} entitlement={entitlement} region={region_avail}]: "
                              f"{err_text(exc)}")

        # Converse failed for every model. Try the lower-level InvokeModel API too:
        # some IAM/SCP setups restrict bedrock:InvokeModelWithResponseStream/Converse
        # specifically while leaving plain InvokeModel open, which tells us exactly
        # which API action to ask the Organizations admin to unblock.
        invoke_errors = []
        for model_id in FALLBACK_MODEL_IDS[:1]:
            try:
                body = json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 5,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                })
                bedrock_rt.invoke_model(modelId=model_id, body=body)
                invoke_errors.append(f"{model_id}: InvokeModel SUCCEEDED (Converse is blocked, InvokeModel is not -- "
                                      f"check an IAM/SCP statement scoped to bedrock:Converse specifically)")
            except (ClientError, BotoCoreError) as exc:
                invoke_errors.append(f"{model_id}: InvokeModel also failed - {err_text(exc)}")

        raise RuntimeError(
            "ALL models failed Converse (including a model you confirmed has granted "
            "access), which means Bedrock runtime invocation is blocked for this "
            "account as a whole -- this is NOT a model ID/config problem. "
            "get_foundation_model_availability is shown per model above: if "
            "authorizationStatus is AUTHORIZED but the call still fails, this is "
            "almost certainly an SCP (or IAM permission boundary / deny policy) "
            "blocking bedrock:InvokeModel / bedrock:Converse for this account -- "
            "ask your AWS Organizations admin to check SCPs on this account/OU. "
            "If authorizationStatus is NOT_AUTHORIZED, request Model access again "
            "in the Bedrock console for this exact model/region. "
            "Converse details: " + " | ".join(errors) + " || InvokeModel probe: " +
            " | ".join(invoke_errors)
        )
    check("Bedrock runtime converse", converse)

    # 5. Guardrail
    if GUARDRAIL_ID:
        check(f"Bedrock get_guardrail ({GUARDRAIL_ID})",
              lambda: session.client("bedrock").get_guardrail(
                  guardrailIdentifier=GUARDRAIL_ID, guardrailVersion=GUARDRAIL_VERSION)["status"])
    else:
        print("[SKIP] Bedrock guardrail - GUARDRAIL_ID not set in config")

    # 6. SES (only if enabled)
    if USE_SES:
        check("SES get_send_quota", lambda: str(session.client("ses").get_send_quota()["Max24HourSend"]) + " max/24h")
        check(f"SES sender identity ({SES_SENDER})",
              lambda: session.client("ses").get_identity_verification_attributes(
                  Identities=[SES_SENDER])["VerificationAttributes"].get(SES_SENDER, {}).get("VerificationStatus", "NOT FOUND"))
    else:
        print("[SKIP] SES - USE_SES is not 1 in config")

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed.")

def list_own_buckets(session=None):
    """List bucket names owned by the current credentials' account."""
    session = session or build_session()
    try:
        return [b["Name"] for b in session.client("s3").list_buckets()["Buckets"]]
    except ClientError as exc:
        print(f"Could not list buckets: {err_text(exc)}")
        return []


def ensure_own_bucket(bucket_name, region=None):
    """Return a bucket name owned by the caller's account.

    If `bucket_name` already exists and is owned by the caller, it's returned as-is.
    Otherwise this tries to CREATE a new, account-scoped bucket. If CreateBucket is
    blocked (e.g. by an SCP), it falls back to listing buckets already owned by this
    account so you can pick an existing one instead.
    """
    region = region or AWS_REGION
    session = build_session()
    s3 = session.client("s3")
    caller_account = session.client("sts").get_caller_identity()["Account"]

    try:
        s3.head_bucket(Bucket=bucket_name, ExpectedBucketOwner=caller_account)
        return bucket_name  # already owned by us -- use as-is
    except ClientError as exc:
        code = exc.response["Error"].get("Code")
        if code not in ("403", "AccessDenied", "404", "NoSuchBucket"):
            raise

    owned_name = f"{bucket_name}-{caller_account}"
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=owned_name)
        else:
            s3.create_bucket(
                Bucket=owned_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Created bucket owned by account {caller_account}: {owned_name}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        print(f"Reusing bucket already owned by account {caller_account}: {owned_name}")
    except ClientError as exc:
        code = exc.response["Error"].get("Code")
        if code == "BucketAlreadyExists":
            raise RuntimeError(
                f"Bucket name '{owned_name}' is already taken by another account. "
                f"Pick a different name, e.g. by passing a custom bucket_name."
            ) from exc
        # Likely an SCP deny on CreateBucket -- fall back to existing buckets.
        existing = list_own_buckets(session)
        if existing:
            raise RuntimeError(
                f"CreateBucket is blocked for account {caller_account} "
                f"({err_text(exc)}). You already own these bucket(s), reuse one of "
                f"them instead: {existing}"
            ) from exc
        raise RuntimeError(
            f"CreateBucket is blocked for account {caller_account} ({err_text(exc)}), "
            f"and no existing buckets were found/visible in this account. "
            f"Ask your AWS Organizations admin to adjust the SCP, or use a different "
            f"account/credentials that aren't restricted."
        ) from exc

    s3.put_public_access_block(
        Bucket=owned_name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    return owned_name


def grant_access_to_bucket(bucket_name, principal_arn, region=None):
    region = region or AWS_REGION
    session = build_session()
    s3 = session.client("s3")
    caller_account = session.client("sts").get_caller_identity()["Account"]

    # Swap to (or create) a bucket this account actually owns -- PutBucketPolicy
    # can only ever be called by the bucket-owning account.
    bucket_name = ensure_own_bucket(bucket_name, region=region)

    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "AllowPrincipalReadWrite",
                "Effect": "Allow",
                "Principal": {"AWS": principal_arn},
                "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                "Resource": f"arn:aws:s3:::{bucket_name}/*",
            },
            {
                "Sid": "AllowPrincipalListBucket",
                "Effect": "Allow",
                "Principal": {"AWS": principal_arn},
                "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
                "Resource": f"arn:aws:s3:::{bucket_name}",
            },
        ],
    }
    s3.put_bucket_policy(
        Bucket=bucket_name,
        Policy=json.dumps(policy),
        ExpectedBucketOwner=caller_account,
    )
    print(f"Granted {principal_arn} access to {bucket_name}")
    return bucket_name


if __name__ == "__main__":
    main()


