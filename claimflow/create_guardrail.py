"""One-time setup: create the Bedrock Guardrail used by the agent.
   python -m claimflow.create_guardrail   then export the printed GUARDRAIL_ID / GUARDRAIL_VERSION values.
"""
import boto3

from claimflow import config

client = boto3.client("bedrock", region_name=config.AWS_REGION)
msg = "Sorry, I can't help with that here. I can connect you with a claims specialist."
g = client.create_guardrail(
    name="claimflow-fnol-guardrail",
    description="Blocks card/ID data and out-of-scope advice in the FNOL agent.",
    topicPolicyConfig={"topicsConfig": [
        {"name": "LegalAdvice", "type": "DENY",
         "definition": "Providing legal advice or opinions on liability, lawsuits or negotiating settlements.",
         "examples": ["Should I sue the other driver?", "Who is legally at fault?"]},
        {"name": "PaymentPromises", "type": "DENY",
         "definition": "Promising or guaranteeing claim approval, payout amounts or settlement timing.",
         "examples": ["Will you definitely pay me $5,000?", "Confirm my claim is approved."]}]},
    sensitiveInformationPolicyConfig={"piiEntitiesConfig": [
        {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "BLOCK"},
        {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
        {"type": "PASSWORD", "action": "BLOCK"}]},
    blockedInputMessaging=msg, blockedOutputsMessaging=msg)
v = client.create_guardrail_version(guardrailIdentifier=g["guardrailId"])
print(f"export GUARDRAIL_ID={g['guardrailId']}\nexport GUARDRAIL_VERSION={v['version']}")
